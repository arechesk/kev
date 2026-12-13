# Переменные окружения и конфигурация

Есть два способа получить разные ответы от одного и того же чекпоинта: передать другие данные и передать другие настройки загрузки. Первое ожидаемо, второе — источник тихих расхождений. Один и тот же `kev-4b` в fp32 на CPU, в bf16 на CUDA с CUDA graphs и в MLX на Apple Silicon — это три разных численных пути с немного разными вероятностями. Если вы сравниваете модель с отчётом из репозитория, вы обязаны знать, на каком пути стоит каждая сторона.

Конфигурация в Kev устроена просто: `LoadOptions` — один dataclass с восемью полями, а `KEV_*` переменные окружения — его CLI-проекция (`LoadOptions.from_env`). Поверх этого есть переменные сервера, Modal и клиентов. В этой главе — таблица всех переменных, которые реально читаются кодом, порядок приоритета, лимиты контекста и места, где настройка меняет не только скорость, но и ответ.

## 42.1 Один dataclass на все бэкенды

`kev/checkpoint.py` определяет `LoadOptions`. Это frozen dataclass, то есть после создания его нельзя изменить; сервер делает `replace(opts, ...)`, а не мутирует. Поля и значения по умолчанию:

```python
@dataclass(frozen=True)
class LoadOptions:
    dtype: torch.dtype | None = None      # None = fp32, точный путь отчётов
    merge: bool = True                    # свернуть LoRA в веса базы
    attn: str | None = None               # None = дефолт модели (SDPA на CUDA, eager иначе)
    lora_scale: float = 1.0               # интерполяция база(0) <-> fine-tune(1)
    temperature: float | None = None      # None = температура чекпоинта; 1.0 = сырые логиты
    backend: str | None = None            # None = torch; "mlx", "auto"
    cuda_graphs: bool | None = None       # None = выключено
    fused: bool | None = None             # None = выключено
```

Ключевая идея: **умолчания `LoadOptions` — это точный путь всех опубликованных чисел**. Если вы вызываете библиотеку и не передаёте `LoadOptions`, вы получаете fp32, merged LoRA, torch, без fused и без CUDA graphs. Именно так считались отчёты. Сервер (`kev.serve`) намеренно отступает от этих умолчаний: на CUDA и MPS он включает bf16, а на CUDA ещё и CUDA graphs с fused-ядрами. Это различие записано в docstring `LoadOptions.dtype` и в `serve.py`:

```python
if dev != "cpu" and opts.dtype is None: opts = replace(opts, dtype=torch.bfloat16)
if dev == "cuda" and opts.cuda_graphs is None: opts = replace(opts, cuda_graphs=True)
if dev == "cuda" and opts.fused is None: opts = replace(opts, fused=True)
if opts.backend is None: opts = replace(opts, backend="auto")
```

Отсюда практическое правило: **библиотечный вызов и сервер — не одно и то же**. Если вам нужен паритет с отчётом, передайте `LoadOptions()` явно или выставьте `KEV_DTYPE=fp32` серверу.

## 42.2 `KEV_*` для загрузки чекпоинта

`LoadOptions.from_env` читает ровно восемь переменных. Таблица ниже — единственный источник истины; всё остальное в окружении на загрузку не влияет.

| Переменная | Значения | Действие | По умолчанию |
|---|---|---|---|
| `KEV_DTYPE` | `bf16`, `fp16`, `fp32` | Тип весов и активаций при загрузке. `fp32` — точный путь. | не задана → `None` (fp32) |
| `KEV_MERGE` | `0` / `1` | `0` оставляет LoRA несвёрнутой (только torch). | `1` (merge) |
| `KEV_ATTN` | `sdpa`, `eager` | Attention backend. `None` — дефолт модели. | не задана → дефолт |
| `KEV_LORA_SCALE` | число | WiSE-FT-интерполяция: 0 — база, 1 — дообученные веса. | `1.0` |
| `KEV_TEMPERATURE` | число | `1.0` — сырые логиты; иначе переопределяет температуру чекпоинта. | не задана → T из `head.pt` |
| `KEV_BACKEND` | `torch`, `mlx`, `auto` | Бэкенд исполнения. `auto` — MLX на MPS для гибридных баз при установленном mlx-lm. | `None` (torch) |
| `KEV_CUDA_GRAPHS` | `0` / `1` | Включает/выключает CUDA-graph replay. | не задана → выключено |
| `KEV_FUSED` | `0` / `1` | Включает/выключает fused Triton-ядра Qwen3.5. | не задана → выключено |

Важно, что `from_env` различает «не задано» и «задано значение, равное умолчанию». Для `KEV_DTYPE=fp32` он вернёт именно `torch.float32`, а не `None`, чтобы сервер мог отличить явный запрос точного пути от собственного умолчания bf16. Для `KEV_BACKEND=torch` — строку `"torch"`, а не `None`. Это тонкость, от которой зависит, включит ли `kev.serve` свои ускорения.

```bash
# точный путь: как в опубликованных отчётах
KEV_DTYPE=fp32 uv run python -m kev.benchmark --run jaredpalmer/kev-4b \
  --suite evals/v4/transfer-v4 --out runs/exact-fp32

# быстрый сервер: bf16 + graphs + fused (это и есть дефолт на CUDA)
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

> **Ловушка.** Окружение — процесс-глобальное. `KEV_TEMPERATURE=1.0`, выставленная в shell, изменит каждый последующий `kev.benchmark` и `kev.serve` в этом процессе, включая температуры, которые вы считали «shipped». Для воспроизводимого эксперимента задавайте переменные одной командой, а не `export` в общем shell. И помните: `KEV_TEMPERATURE=1.0` — это не «честные вероятности», а именно сырые логиты без калибровки.

## 42.3 `KEV_*` сервера

`kev/serve.py` читает четыре переменные на уровне модуля и ещё несколько через `LoadOptions`. Сетевые и кэшевые настройки не входят в `LoadOptions`, потому что относятся к обслуживанию, а не к модели.

| Переменная | Значения | Действие | По умолчанию |
|---|---|---|---|
| `KEV_API_KEY` | строка | Bearer-аутентификация. Не задана — сервер открыт. | не задана |
| `KEV_PREFIX_CACHE` | целое ≥ 0 | Сколько состояний (KV + hidden) держать в prefix-кэше; `0` отключает. | `4` |
| `KEV_PREFIX_MIN_TOKENS` | целое | Состояния короче этого не кэшируются. | `prefix_min_tokens` модели: `0` для гибридных/MLX, `384` для attention-only torch |
| `KEV_DATE_FACTS` | `0` / `1` | Включает предобработку дат (`api.with_date_facts`). | `0` |

`KEV_PREFIX_MIN_TOKENS` — самая неочевидная. У гибридной базы (Qwen3.5) промах кэша означает, что состояние пересчитывается заново для каждого вопроса, поэтому кэшировать выгодно всегда, и порог равен нулю. У attention-only модели на MPS короткая ветка без состояния не быстрее одного packed-прохода, поэтому порог 384 токена. Если выставить его вручную меньше, сервер начнёт кэшировать состояния, на которых экономии нет; если больше — потеряете попадания.

```bash
# 8 состояний в кэше, не кэшировать состояния короче 128 токенов
KEV_PREFIX_CACHE=8 KEV_PREFIX_MIN_TOKENS=128 \
  uv run --extra serve python -m kev.serve --run runs/kev-4b --port 8009

# закрытый сервер: без ключа каждый запрос получит 401
KEV_API_KEY=$(openssl rand -hex 24) \
  uv run --extra serve python -m kev.serve --run runs/kev-4b --port 8009
```

Маршруты и их поведение описаны в главе 13; здесь важно только, что `KEV_API_KEY` проверяется единообразно для `/v1/systemone`, `/permute`, `/separate` и `/v1/models`, а заголовок `x-typesafe-request-id` возвращается всегда.

## 42.4 Лимиты контекста

Лимиты — это не переменные окружения, а константы `kev/model.py`, которые попадают в манифест suite и в admission. Их полезно держать перед глазами, потому что они объясняют большинство ошибок «запись не влезает».

| Константа | Значение | Где действует |
|---|---:|---|
| `MAX_STATE` | 384 | Обучение: state-токены по умолчанию |
| `MAX_BRANCH` | 1024 | Обучение: state + одна вопросная ветка |
| `MAX_PACKED` | 2048 | Обучение: packed-запись (state + все ветки) |
| `MAX_TRAIN_STATE` | 7 552 | Максимальный `--max_state` при обучении |
| `SERVE_MAX_STATE` | 8 192 | Serving: state-токены |
| `SERVE_MAX_BRANCH` | 8 192 | Serving: одна строка (state + ветка) |
| `SERVE_MAX_PACKED` | 16 384 | Serving: один packed-проход; длиннее — row form |

`MAX_TRAIN_STATE` получается арифметикой: `SERVE_MAX_BRANCH - (MAX_BRANCH - MAX_STATE) = 8192 - 640 = 7552`. Смысл в том, что при обучении на более длинном state каждая ветка сохраняет свой бюджет: `training_context(max_state)` увеличивает `max_branch` и `max_packed` ровно на столько же, на сколько подняли state. Это защищает от ситуации «state вырос, а вопрос перестал влезать».

Serving допускает 8 192 state-токена и 8 192 токена на строку, но обучение покрывало максимум 384 и 1 024. Это записано в Limitations README: длинный контекст не проверен обучением. Если ваши документы длиннее, вы можете их подать, но качество не гарантировано; для длинных state нужен отдельный этап обучения (глава 35).

## 42.5 Переменные Modal и деплоя

`modal_app.py` и `skills/kev-deploy/scripts/kev_serve.py` читают своё окружение в момент запуска или деплоя. Это не `LoadOptions` и не серверные переменные: они выбирают GPU, приложение и образ.

| Переменная | Где | Действие | По умолчанию |
|---|---|---|---|
| `KEV_GPU` | `modal_app.py` | Тип GPU для study/smoke; `H200:8` — восемь GPU. | `H100` |
| `KEV_APP_NAME` | `modal_app.py` | Изоляция research-деплоя (свои функции и volume-скоуп). | `kev-research` |
| `KEV_HF_SECRET` | `modal_app.py` | Имя Modal Secret с `HF_TOKEN`. Без него — public-модели. | не задана |
| `KEV_MODEL` | `kev_serve.py` | Hub id модели, опционально `@revision`. | `jaredpalmer/kev-4b` |
| `KEV_MIN_CONTAINERS` | `kev_serve.py` | `1` держит контейнер тёплым; `0` — scale-to-zero. | `0` |
| `KEV_REGION` | `kev_serve.py` | Регион для flash-эндпоинта. | не задана |
| `KEV_FLASH` | `kev_serve.py` | `1` — экспериментальный direct HTTP server Modal. | `0` |
| `KEV_REF` | `kev_serve.py` | Commit Kev, чей пакет ставится в образ. | пин в файле |
| `KEV_REMOTE_API_KEY` | клиенты | Ключ для `RemotePredictor`, если сервер закрыт. | не задана |
| `HF_TOKEN` | загрузчик HF | Доступ к gated/private моделям и датасетам. | не задана |
| `AI_GATEWAY_API_KEY` | `kev.jev` | Ключ Vercel AI Gateway для judge/eval путей. | не задана |

У `kev_serve.py` есть важное правило: `KEV_FLASH=1` требует `KEV_REGION` и принудительно поднимает `KEV_MIN_CONTAINERS` до 1. Flash-прокси не умеет быстро будить приложение из нуля и несколько минут отвечает 503. Это не прихоть, а следствие того, как устроен direct-сервер Modal.

```bash
# закрытый деплой 9B на H100 с тёплым контейнером
KEV_MODEL=jaredpalmer/kev-9b KEV_GPU=H100 KEV_MIN_CONTAINERS=1 \
KEV_API_KEY=$(openssl rand -hex 24) \
  uv run modal deploy skills/kev-deploy/scripts/kev_serve.py
```

> **Практика.** Держите конфигурацию в одном месте. Для локальной работы это `.env`-файл или `direnv`, для CI — явные `KEV_*` в шаге, для Modal — `SETTINGS` в `kev_serve.py`. Не смешивайте: если `KEV_DTYPE=fp32` стоит в вашем shell, а сервер в контейнере считает bf16, вы будете сравнивать два разных численных пути и называть это регрессией.

## 42.6 Приоритет и источники значений

Порядок простой и его стоит запомнить:

1. **Явный аргумент CLI** (`--dtype`, `--device`, `--port`, `--run`) — высший приоритет.
2. **`LoadOptions`, переданный в код** — если библиотека вызывает `Checkpoint.load(device, opts)`.
3. **`KEV_*` окружение** — только там, где entrypoint вызывает `LoadOptions.from_env()`.
4. **Умолчания `LoadOptions`** — fp32, merged, torch, без graphs/fused.
5. **Серверные умолчания** — bf16, auto-backend, graphs и fused на CUDA, prefix cache 4.

Это значит, что `KEV_TEMPERATURE` не подействует на `Checkpoint.load(device)` без `opts`: библиотека не читает окружение сама. И наоборот, `--device cuda` в `kev.train` не включает bf16 автоматически — для этого нужен `--dtype bf16`. Автоматика живёт только в `kev.serve`, и только когда поле `None`.

| Вопрос | Ответ |
|---|---|
| Кто читает `KEV_*`? | CLI-entrypoint'ы через `LoadOptions.from_env`, `serve.py`, `modal_app.py`, `kev_serve.py` |
| Читает ли `Checkpoint.load` окружение? | Нет; передайте `LoadOptions.from_env()` или явный `LoadOptions` |
| Меняет ли `KEV_DTYPE` ответ? | Да, на границах bf16; argmax меняется примерно на одном вопросе из 300 (README) |
| Что даёт `KEV_MERGE=0`? | Несвёрнутую LoRA на torch; медленнее, ближе к обучению для fp32-базы |
| Что делает `KEV_BACKEND=auto`? | MLX на MPS для гибридных баз при mlx-lm, иначе torch |
| Где температура? | `head.pt["temperature"]`; `PointerHead` применяет её только в eval |

> **Ловушка.** Не запускайте `uvicorn --workers > 1` с одной GPU и одной моделью. Каждый worker загрузит свою копию весов, и вместо ускорения вы получите OOM или кратное падение throughput. `kev.serve` сам батчит запросы на одном модельном потоке; масштабирование делается контейнерами, а не процессами внутри одного контейнера.

## 42.7 Размеры моделей и память

Конфигурация тесно связана с тем, влезает ли модель. Ниже — грубая арифметика по весам, без KV-кэша и буферов. Она нужна, чтобы выбрать `KEV_DTYPE` и GPU, а не как точное измерение.

| Модель | База | BF16-веса | fp32-веса | Когда serving влезает |
|---|---|---:|---:|---|
| Kev-0.8B | Qwen3.5-0.8B | ~1.5 ГБ | ~3 ГБ | L4, любой Apple Silicon |
| Kev-4B | Qwen3.5-4B | ~8.4 ГБ | ~17 ГБ | L40S, H100, 32 ГБ Mac |
| Kev-9B | Qwen3.5-9B | ~18 ГБ | ~36 ГБ | L40S/H100; fp32 merge требует ~36 ГБ |
| Kev-27B | Qwen3.8-27B | ~51 ГБ (66 резидентных) | не грузится на 80 ГБ вместе с буферами | B200, H200, H100 80 ГБ |

У 27B есть отдельная причина всегда оставаться в bf16: чекпоинт обучен с `--weights_dtype bf16`, поэтому грузится bf16 и несвёрнутым. `LoadOptions` это учитывает: full/bf16-чекпоинты не сворачиваются, если не попросить `fused`. А `KEV_DTYPE=fp32` для 27B на 80 ГБ не поместится вместе с serving-буферами.

## 42.8 Конфигурация в коде, а не в голове

Три профиля для воспроизводимой точки отсчёта.

```bash
# локальная отладка: fp32
KEV_BACKEND=auto KEV_DTYPE=fp32 uv run --extra serve python -m kev.serve --run runs/smoke --port 8009

# GPU: bf16, graphs и fused-ядра
KEV_BACKEND=torch KEV_DTYPE=bf16 KEV_CUDA_GRAPHS=1 KEV_FUSED=1 \
  uv run --extra serve python -m kev.serve --run jaredpalmer/kev-9b --port 8009

KEV_API_KEY=secret KEV_PREFIX_CACHE=256 \
  uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

Финальный совет: не полагайтесь на память. Три команды отвечают на большинство вопросов о конфигурации.

```bash
# что сервер реально загрузил
curl -s http://127.0.0.1:8009/v1/models | python -m json.tool

# какие умолчания у CLI
uv run python -m kev.train --help | sed -n '1,40p'

# что записано в чекпоинте
uv run python - <<'PY'
from kev.checkpoint import Checkpoint
ck = Checkpoint("jaredpalmer/kev-4b")
m = ck.meta
print(m.base, m.base_revision, m.weights, m.weights_dtype, m.temperature)
print(m.extra.get("temperature_fit", {}).get("cross_validation", {}).get("ece"))
PY
```

`/v1/models` возвращает backend и precision, которые сервер использует на самом деле, а не те, что вы просили. `head.pt` хранит температуру и OOF-отчёт калибровки. Вместе это даёт провенанс: вы знаете, на каком численном пути стоит модель и какой температурой она служит.

## Что запомнить

`LoadOptions` — единственный dataclass, описывающий загрузку; его умолчания (fp32, merged, torch, без graphs/fused) — точный путь опубликованных чисел. Восемь `KEV_*` переменных проецируют его поля; сервер дополнительно читает `KEV_API_KEY`, `KEV_PREFIX_CACHE`, `KEV_PREFIX_MIN_TOKENS` и `KEV_DATE_FACTS`. `kev.serve` намеренно отступает от умолчаний: bf16 на GPU/Mac, CUDA graphs и fused на CUDA, auto-backend на MPS. Окружение процесс-глобальное, поэтому задавайте его одной командой, а не `export`. `KEV_TEMPERATURE=1.0` — сырые логиты, не «честные вероятности». Лимиты контекста — константы `kev/model.py`: 384/1024/2048 при обучении и 8192/8192/16384 при serving.

## Упражнения

1. Запустите один и тот же benchmark дважды: с `KEV_DTYPE=fp32` и `KEV_DTYPE=bf16`. Сравните accuracy и max |Δp| на development. Сколько ответов изменилось?
2. Прочитайте `LoadOptions.from_env` в `kev/checkpoint.py`. Почему `KEV_DTYPE=fp32` возвращает `torch.float32`, а не `None`? Что сломается, если вернуть `None`?
3. Поднимите сервер с `KEV_PREFIX_CACHE=0` и с `4`. Измерьте latency запроса с повторяющимся state и без. На какой модели разница больше — attention-only или гибридной?
4. Выставьте `KEV_TEMPERATURE=1.0` и прогоните `kev.calibrate --rows runs/.../development/rows.json`. Сравните ECE с shipped температурой. Объясните, почему argmax не меняется.
5. Составьте таблицу «переменная → кто читает → на что влияет» для `KEV_BACKEND`, `KEV_FUSED`, `KEV_ATTN`. Какие из них не влияют на CPU?
6. Проверьте, влезет ли `kev-9b` в fp32 на вашей GPU. Посчитайте веса, KV-кэш на 8 192 токена и буферы. Что выгоднее: `KEV_DTYPE=bf16` или `KEV_MERGE=0`?
7. Откройте `/v1/models` на своём сервере. Совпадают ли backend и precision с тем, что вы просили? Если нет, найдите в `serve.py` строку, которая меняет `opts`.
8. Напишите `.env`-файл для локального воспроизведения отчёта: точный dtype, backend, температура. Проверьте, что `kev.benchmark` с ним даёт числа из `docs/claims.json`.
