# Troubleshooting

Хорошая ошибка экономит час. Плохая — съедает день, потому что сообщение говорит о симптоме, а не о причине: `CUDA out of memory` не различает fp32-веса, KV-кэш и буферы батча; `suite checksum mismatch` не говорит, что вы распаковали JSONL с CRLF; `PermissionError` на приватном зеркале выглядит как «файла нет». Эта глава — карта от симптома к причине и проверке. Она не заменяет чтение кода, но избавляет от самых дорогих кругов.

Все команды ниже запускаются из корня репозитория, если не сказано иное. Для серверных проверок нужен поднятый `kev.serve`; для тестов — либо сервер, либо чекпоинт в `runs/`, как указано в docstring теста.

## 43.1 Быстрая таблица

| Симптом | Вероятная причина | Первая проверка | Лечение |
|---|---|---|---|
| `uv sync` не ставится или долго | конфликт extras/сеть | `uv run python -V` | `uv sync --extra serve`; для книги `--no-project` |
| `CUDA out of memory` при загрузке | fp32-веса + merge | `nvidia-smi`, dtype в `/v1/models` | `KEV_DTYPE=bf16`, меньшая модель |
| OOM во время шага | batch/accum, длина state | размер самого длинного record | `--batch 1`, `--accum`, `--checkpointing 1` |
| `--dtype bf16 requires --device cuda` | bf16 autocast только CUDA | аргументы запуска | `--device cuda` или `--dtype fp32` |
| Тормозит на Mac | torch вместо MLX | `/v1/models` backend | `uv sync --extra serve`, `KEV_BACKEND=auto` |
| `fla` version error | fused-ядра требуют 0.5.2 | `pip show flash-linear-attention` | поставить 0.5.2 или `KEV_FUSED=0` |
| CUDA graph capture failed | форма/память bucket'а | лог сервера | `KEV_CUDA_GRAPHS=0`, bucket остаётся eager |
| `hf auth login` / `PermissionError` | приватное зеркало | `hf auth whoami` | войти аккаунтом с доступом |
| `suite checksum mismatch` | изменённый/битый partition | `sha256sum` файла | перекачать partition, не править вручную |
| Первый запрос 35 с | cold start контейнера | логи Modal | это норма; `KEV_MIN_CONTAINERS=1` |
| ECE хуже отчёта | другая температура/данные | `head.pt["temperature"]` | `KEV_TEMPERATURE` или перекалибровать |
| `non-finite training loss` | LR, bf16, битые данные | `training_metrics.json` | снизить LR, проверить записи |
| `--resume` не продолжает | другие аргументы/мир | `resume_args` | те же аргументы и world size |
| Контекст «не влезает» | 384/1024 при обучении | `ContextOverflow` в `rejected.json` | короче state или `--max_state` |
| Ollama-модель не грузится | файл ≠ резидентная память | `ollama ps`, RAM | меньший квант, `num_ctx` |
| Порт 8009 занят | другой сервер/процесс | `ss -ltnp \| grep 8009` | `--port 8010` или остановить процесс |
| Loss не падает | метки, lr, позиции | `training_metrics.json` | проверить `bool`/ключи, lr, `option_pos` |
| Всегда один класс | дисбаланс/утечка шаблона | confusion matrix | балансировать данные, проверить рендер |

Дальше — подробнее по группам.

## 43.2 Память: OOM при загрузке и при шаге

OOM при загрузке почти всегда означает, что вы просите fp32 там, где хватает bf16, или что LoRA сворачивается в fp32-копию. `LoadOptions.dtype` документирует цену: Kev-9B требовал 36 ГБ GPU-памяти, чтобы загрузиться с fp32-копией для merge. Слияние в bf16 делает то же самое без fp32-копии: дельта считается из fp32-адаптера, складывается в fp32 и округляется один раз в тип загрузки.

```bash
# что реально загружено
curl -s http://127.0.0.1:8009/v1/models | python -m json.tool | grep -E 'backend|dtype|model'

# точный путь намеренно дорогой: 9B в fp32
KEV_DTYPE=fp32 uv run python -m kev.benchmark --run jaredpalmer/kev-9b \
  --suite evals/v4/transfer-v4 --out runs/oom-check
```

OOM во время шага — это уже не веса, а активации, KV-кэш и буферы. Для обучения смотрите на `--batch`, `--accum`, `--max_state` и `--checkpointing`. `--checkpointing 1` включает gradient checkpointing: память экономится, время растёт. Для serving — на `SERVE_MAX_PACKED` и число вопросов: row form ограничивает память одной максимальной строкой, но packed-проход на длинном запросе держит `L × L` маску.

> **Ловушка.** `output_hidden_states=True` на MPS взрывает память. Используйте `last_hidden_state` у bare-бэкбона (`.model`), а не полный вывод с hidden states. Это записано в AGENTS.md и стоит нескольких часов отладки у каждого, кто пишет свой инференс.

Если OOM случился в full-weight обучении 27B, проверьте не GPU, а host memory. Один GPU держит fp32-мастера и моменты AdamW в памяти хоста: около 12 байт на параметр, примерно 310 ГБ для 27B, плюс буферы и загрузчик. Восемь GPU через FSDP2 держат состояние на GPU, но хост всё равно хранит копию для resume-точки (~307 ГБ) и собранный чекпоинт (~51 ГБ). Это не ошибка конфигурации, а арифметика.

## 43.3 dtype и численные пути

`--dtype bf16` в `kev.train` — это autocast forward на CUDA, и он требует `--device cuda`. На MPS или CPU команда завершится `--dtype bf16 requires --device cuda`. На Mac обучение идёт в fp32; это медленнее, но корректно.

`--weights_dtype bf16` — другое: это тип замороженных/обучаемых весов бэкбона, и для full-weight он обязателен. Full-weight чекпоинт всегда грузится bf16 и несвёрнутым; `KEV_DTYPE=fp32` его не «починит», а может не влезть.

В serving bf16 — умолчание на CUDA и MPS. README фиксирует цену: вероятности отличаются от fp32 не более чем на ~0.03 на GPU и ~0.05 на Mac, top-answer меняется примерно на одном вопросе из 300. Если вам нужен точный путь, `KEV_DTYPE=fp32`; если нужна скорость, оставьте bf16 и не сравнивайте цифры с fp32-отчётом без поправки.

| Что вы хотите | Настройка | Где |
|---|---|---|
| Точные числа отчёта | `KEV_DTYPE=fp32`, `LoadOptions()` | benchmark, library |
| Быстрый сервер | bf16 (умолчание) | `kev.serve` на GPU/Mac |
| Обучение на CUDA | `--dtype bf16 --device cuda` | `kev.train` |
| Full-weight | `--full_ft 1 --weights_dtype bf16` | `kev.train` |
| 27B serving | bf16, merged/fused | B200/H200/H100 80 ГБ |

## 43.4 Apple Silicon: MPS и MLX

На Apple Silicon есть два пути. Torch/MPS работает всегда, но гибридные Qwen3.5-базы на нём медленнее. MLX включается через `uv sync --extra serve` (ставит `mlx-lm`) и backend `auto`; сервер выбирает его сам для гибридных чекпоинтов на MPS. `KEV_BACKEND=torch` отключает MLX, `KEV_BACKEND=mlx` форсирует.

MLX отказывается от того, что не умеет, и это правильно:

| Ошибка | Причина | Что делать |
|---|---|---|
| `MLX backend is for the hybrid bases` | attention-only база (например, Qwen3) | `KEV_BACKEND=torch` |
| `MLX backend always merges` | `KEV_MERGE=0` | merge или torch |
| `option_isolation needs the packed mask` | изоляция вариантов | torch |
| `full-weight checkpoints run on backend=torch` | full-weight | torch на CUDA |

MLX всегда сворачивает адаптер и игнорирует `attn` и `dtype`: бэкбон идёт как сохранён, bf16. Это не баг, а ограничение реализации, записанное в `LoadOptions.backend`. Если вы сравниваете MLX и torch на Mac, помните, что это разные численные пути; паритет проверяется `tests/test_mlx.py` (Apple Silicon only, ~2 мин).

## 43.5 fla, triton и fused-ядра

`kev/fused_qwen35.py` требует `flash-linear-attention==0.5.2` и `triton>=3.7.1`. Версия проверяется явно:

```console
RuntimeError: kev's fused kernels need flash-linear-attention==0.5.2, found 0.5.1;
install that version or load with LoadOptions(fused=False) (KEV_FUSED=0 for kev.serve)
```

Три пути: поставить точную версию, выключить fused (`KEV_FUSED=0`) или не использовать CUDA. Fused-ядра покрывают dense Qwen3.5 MLP, но не mixture-of-experts слои; для MoE-базы они поднимут `NotImplementedError`, и это ожидаемо.

Fused-путь — только для serving. Обратного прохода нет, проекции заменяются на месте, merged LoRA уже внутри. Пасс, продолжающий закэшированное DeltaNet-состояние, не продвигает его; это часть контракта, а не ошибка.

## 43.6 CUDA graphs

CUDA graphs ускоряют serving, но у них есть границы. `GRAPH_STATE=1024` — самый длинный state-bucket, который графят; более длинный state идёт eager, потому что padding и явная маска делали граф медленнее (L40S, Kev-4B: 223 против 208 мс). `GRAPH_TOKENS=32768`, `GRAPH_ROWS=32`, `GRAPH_STATES=16`. Если запрос выходит за эти пределы, он обслуживается eager-путём, а не падает.

Если capture упал, сервер оставляет bucket eager и продолжает. Это видно в логах; лечение — `KEV_CUDA_GRAPHS=0`, если вы не хотите разбираться. Capture стоит около 0.4 с на H100 для Kev-4B, поэтому первый пасс нового bucket'а идёт eager, а граф захватывается позже, когда нет ожидающих запросов.

> **Практика.** Не включайте graphs и fused одновременно «на всякий случай» в своём коде, если вы воспроизводите отчёт. Это два независимых источника bf16-расхождения. Для отчёта — `LoadOptions()`; для продакшена — серверные умолчания. Смешивать можно только если вы измеряете именно смешанный путь.

## 43.7 Hub, приватные зеркала и партиции

Партиции больших suite'ов не лежат в git. `load_split` скачивает их из Hub-зеркала и проверяет `sha256`. Отсюда три типовые ошибки.

**`PermissionError: ... is only in <repo>, which is missing or private`** — у вашего аккаунта нет доступа к приватному зеркалу. Проверьте `hf auth whoami` и войдите аккаунтом с доступом (`hf auth login` или `HF_TOKEN`). Это же сообщение бывает, когда репозиторий просто не существует: Hub отвечает «not found» и на приватный репозиторий без прав.

**`suite checksum mismatch`** — файл изменился после заморозки. Причины: ручное редактирование, распаковка с CRLF, неполная загрузка. Лечение — удалить файл и дать `load_split` скачать заново; не «поправить» JSONL. `.gitattributes` фиксирует LF для `*.json`/`*.jsonl` именно поэтому.

**`FileNotFoundError: ... is missing and is not under an evals/ tree`** — вы указали `--suite` на каталог вне `evals/`, и скачивать некуда. Либо положите suite внутрь `evals/`, либо скачайте партиции вручную.

```bash
hf auth whoami
sha256sum evals/v7/decision-v7/development.jsonl
# сравните с manifest.json -> files -> development.jsonl -> sha256

# принудительно перекачать партицию
rm evals/v7/decision-v7/development.jsonl
uv run python -m kev.benchmark --run jaredpalmer/kev-4b \
  --suite evals/v7/decision-v7 --out runs/recheck
```

Приватные suite'ы (`sft-v1`, `documents-v2`, `breadth-v1`) публикуют только манифест. `tests/test_conventions.py` падает, если такой suite тащит партицию в git. Если вы видите партицию в репозитории — это ошибка, а не удобство.

## 43.8 Медленный сервер

Первое, что нужно разделить: cold start, model time и сеть. Cold start контейнера — около 35 секунд после простоя; это не latency модели. Model time возвращается в поле `latency_ms`; сетевое время идёт сверху (~65 мс на round trip через Modal web endpoint в том же регионе).

| Наблюдение | Что проверить | Объяснение |
|---|---|---|
| Первый запрос десятки секунд | логи контейнера | скачивание весов, инициализация, capture графов |
| Каждый новый state медленный, повторный быстрый | `KEV_PREFIX_CACHE` | prefix cache работает |
| Повторный state тоже медленный на гибридной базе | `KEV_PREFIX_MIN_TOKENS` | промах пересчитывает state на каждый вопрос |
| Все запросы медленные на Mac | `/v1/models` backend | torch вместо MLX |
| Высокая latency под нагрузкой | batch, `rows_per_pass` | большой state × много вопросов |
| Один вопрос быстрый, десять — нет | `SERVE_MAX_PACKED` | запрос ушёл в row form |

На гибридных базах промах prefix-кэша стоит дорого: состояние пересчитывается для каждого вопроса. Поэтому `prefix_min_tokens` для них равен нулю — кэшировать выгодно всегда. На attention-only torch-моделях порог 384, потому что короткая ветка без состояния не быстрее одного packed-прохода.

## 43.9 Калибровка: числа не сходятся

Если ECE или Brier хуже, чем в модель-карте, почти всегда одна из трёх причин: другая температура, другие данные, другой численный путь.

1. **Температура.** `PointerHead` применяет `head.pt["temperature"]` только в eval-режиме. `KEV_TEMPERATURE=1.0` даёт сырые логиты; `KEV_TEMPERATURE` с другим числом переопределяет чекпоинт. Сверьте `/v1/models` и `head.pt`.
2. **Данные.** Калибровка на development не переносится на другой домен. Laya в главе 2 — крайний пример: ECE 0.060 in-task и 0.207 на незнакомых семействах. Ваш workload может быть ближе ко второму.
3. **Путь.** bf16 даёт max |Δp| около 0.03 на GPU. Это меняет ECE на десятые доли, но не на порядок.

```bash
# что несёт чекпоинт
uv run python - <<'PY'
import torch
d = torch.load("runs/kev-4b/head.pt", map_location="cpu")
print(d["temperature"])
print(d.get("temperature_fit", {}).get("method"))
print(d.get("temperature_fit", {}).get("cross_validation", {}).get("ece"))
PY

# отчёт о том, что даст одна T на ваших строках
uv run python -m kev.calibrate --rows runs/mine/development/rows.json
```

`kev.calibrate` не меняет чекпоинт; он показывает raw / shipped / workload in-sample / group-disjoint OOF и парный бутстрэп против shipped. Если группа-disjoint OOF заметно хуже in-sample, ваша температура переобучена на группы, и на новых документах она не поможет.

## 43.10 NaN loss и странное обучение

`kev.train` проверяет `math.isfinite(loss)` и падает с `non-finite training loss`. Причины по частоте:

| Причина | Признак | Лечение |
|---|---|---|
| Слишком большой LR | loss растёт, потом NaN | уменьшить `--lr`, особенно для delta (`2e-5`) |
| bf16 + нестабильные слои | NaN в начале | fp32 для отладки, меньший LR |
| Битые данные | NaN на конкретном record | найти по `training_metrics.json`, убрать |
| Пустой батч | `empty training set` | проверить `--data`/`--suite` |
| Слишком длинный record | `exceeds N packed tokens` | `--max_state`, короче state |

Для delta-обучения LR должен быть меньше, чем для обучения с нуля: released recipe использует `5e-5` для 4B/9B и `2e-5` для delta. Если вы стартуете с `--init_from` и LR `2e-4`, вы быстро разрушите то, что пришло из родителя.

Отдельно: `--row_budget` несовместим с `--anchor_w`, а `--perm_kl` несовместим с torchrun. `kev.train` проверяет это до первого шага. Это не баги, а защиты: разбитая запись иначе взвесит якорные вопросы неправильно, а FSDP2-ранги сделают разное число backward-проходов.

## 43.11 Resume и full-weight

Resume-точки есть только у full-weight (`--full_ft 1`). Флаги `--save_every_steps`, `--save_every_minutes`, `--resume`, `--stop_after` с LoRA дадут `resume points are for full-weight runs`.

`--resume 1` продолжает бит в бит, но требует **тех же аргументов и того же world size**. `RESUME_KNOBS` — единственные поля, которые можно менять: `resume`, `save_every_steps`, `save_every_minutes`, `stop_after`. Всё остальное сверяется с `resume_args` в точке. Если вы поменяли `--lr`, `--batch` или число GPU, начните новый прогон, а не «продолжайте».

| Ошибка | Причина | Что делать |
|---|---|---|
| `resume needs a finished checkpoint` | у trial нет checkpoint | дождаться или перезапустить |
| `suite or evaluator code differs` | изменился код оценки | тот же commit или новый trial |
| resume не находит точку | `--out` другой | тот же каталог |
| FSDP2 «state on GPUs» | смена world size | тот же `torchrun --nproc_per_node` |

Для study на Modal `kev.experiment` пишет resume каждые `RESUME_MINUTES` (60) и коммитит volume после каждой точки. Неудачная попытка пишет `failed.json` и **не** ретраится автоматически; `kev.rounds.poll_modal` сообщает о ней. Это защита от бесконечных платных ретраев.

## 43.12 Токенизатор, контекст и делимитеры

Токенизатор всегда берётся из базы, а не из чекпоинта. Если `--base` и `--init_from` расходятся по базе, `warm_start` упадёт с несовпадением тензоров или конфигурации. Проверьте `head.pt["base"]` и `base_revision`.

Три частые ошибки:

- **Добавили special token** — эмбеддинги изменили размер, и старый адаптер перестал соответствовать. Kev намеренно переиспользует существующие Qwen-токены (`<|fim_prefix|>` и др.), чтобы этого не делать.
- **Пользовательский текст содержит `<|name|>`** — `model.user_tokens()` переписывает его в `<¦name¦>`, чтобы нельзя было подделать делимитер опции или ветки. Если вы рендерите текст сами, не обходите эту функцию.
- **Контекст превышен** — `ContextOverflow` с сообщением `state exceeds N tokens` или `branch too long`. В benchmark это попадает в `rejected.json` и `coverage.rejected_records`; в обучении это ошибка. Не путайте `MAX_STATE=384` (обучение) с `SERVE_MAX_STATE=8192` (serving).

## 43.13 Ollama и GGUF

Если Ollama-модель не влезает, сравнивайте не размер файла, а резидентную память. Kev-9B в NVFP4 занимает 11.16 ГиБ при файле 6.7 ГБ; 27B — 25.56 ГиБ при 19 ГБ. На машине 12 ГБ RAM 9B и 27B не поедут, сколько бы вы ни меняли `num_ctx`.

```bash
ollama list
ollama ps          # что реально загружено и сколько памяти
ollama show kev    # num_ctx, capabilities
```

Если `ollama show` не показывает `audio` у `d1-omni`, это версия пакета, а не карточка вендора. `capabilities` — то, что умеет установленная сборка. Если модель не скачалась, проверьте сеть и повторите `ollama pull`; `ollama list` покажет, появился ли тег.

GGUF-экспорт для Kev в репозитории отсутствует: pointer head, раздельные состояния границ и блочно-каузальная маска не входят в стандартный граф LLM. Опубликованный тег `kev` в Ollama — готовый артефакт, а не результат конвертации вашего delta. Не тратьте день на `convert_hf_to_gguf.py`, ожидая, что голова появится сама.

## 43.14 Тесты как диагностика

Когда неясно, что сломано, запустите ближайший тест. Они документируют предусловия в docstring.

```bash
# без весов и сервера (то, что гоняет CI)
uv run --extra serve python -m pytest tests/test_unit.py tests/test_research.py \
  tests/test_generators.py tests/test_conventions.py tests/test_documents_tools.py \
  tests/test_hard_v1.py tests/test_devtools_v1.py tests/test_breadth_v1.py tests/test_rounds.py -q

# нужен запущенный сервер на 8009
KEV_BASE_URL=http://127.0.0.1:8009 uv run --extra serve python -m pytest tests/test_api.py -q

# weight-backed, локально (нужен runs/smoke-hl/00-trial-0/checkpoint)
uv run --extra serve python -m pytest tests/test_model.py -q

# раунды 5-18: строки на архивном теге
KEV_ROUNDS_ROOT=/path/to/kev uv run --extra serve python -m pytest tests/test_rounds.py -q
```

`tests/test_rounds.py` без `KEV_ROUNDS_ROOT` прогоняет только то, что есть на main: read-out раунда 5 и locked verdict раунда 15. Остальное пропускается, а не падает. Если вы ждёте «тест не прошёл», а видите skip, это не регрессия — это отсутствие архивных строк.

## 43.15 Установка, порт и Ollama

Четыре команды отвечают на большинство вопросов «почему ничего не работает» до чтения логов.

```bash
uv run python -V                       # правильный ли Python (3.12/3.13)
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
ss -ltnp | grep 8009                   # кто занял порт
ollama list && curl -s http://127.0.0.1:11434/api/tags | python -m json.tool
```

Если `torch.cuda.is_available()` возвращает `False`, дело не в Kev: проверьте драйвер, CPU-only wheel и проброс GPU в контейнер. Если порт занят, поднимите сервер на `--port 8010`. Если Ollama не отвечает, запустите сервис и проверьте `ollama --version`; для systemd-установки логи лежат в `journalctl -u ollama`.

## Что запомнить

Начинайте с таблицы 43.1: симптом → причина → проверка → лечение. OOM при загрузке — это dtype и merge; OOM при шаге — batch, state и checkpointing. `--dtype bf16` требует CUDA, `--weights_dtype bf16` — это про веса, а full-weight всегда bf16. MLX отказывается от attention-only, full-weight и `option_isolation`; fused требует fla 0.5.2. CUDA graphs деградируют в eager, а не падают. Приватные партиции требуют `hf auth login`, а checksum mismatch лечится перекачкой, не редактированием. Калибровка зависит от температуры, данных и численного пути. Resume — только full-weight, с теми же аргументами и world size. И не конвертируйте Kev в GGUF: голова и маска вне стандартного графа.

## Упражнения

1. Воспроизведите OOM: загрузите `kev-9b` с `KEV_DTYPE=fp32` на GPU, где он не влезает. Затем повторите с bf16. Запишите peak memory в обоих случаях.
2. Получите `suite checksum mismatch`: измените один символ в копии `development.jsonl` внутри `evals/`. Объясните, почему `load_split` не пытается «починить» файл, и восстановите его.
3. Запустите сервер с `KEV_BACKEND=torch` и `auto` на Apple Silicon. Сравните latency на 5 вопросах и объясните разницу через `/v1/models`.
4. Поставьте `flash-linear-attention` версии, отличной от 0.5.2, и запустите fused-путь. Прочитайте ошибку и почините её двумя способами.
5. Сделайте `--resume 1` с изменённым `--lr`. Найдите, где `kev.train` сверяет аргументы, и объясните, почему смена LR запрещена.
6. Возьмите `rejected.json` из любого benchmark на длинном suite. Для каждой записи скажите, какой лимит нарушен — state, branch или packed.
7. Сравните `head.pt["temperature"]` с `KEV_TEMPERATURE=1.0` на одних и тех же строках. Насколько меняется ECE? Изменился ли argmax?
8. Запустите `ollama ps` под нагрузкой на двух моделях. Сопоставьте резидентную память с размером файла и объясните разницу.
