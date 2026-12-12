# Карта репозитория и поток данных

Вот одна строка из файла, на котором дообучают Kev:

```json
{"state": {"subject": "Charged twice", "body": "I see two charges for order #4411."},
 "questions": {"team": {"type": "choice", "instructions": "Which team?",
                        "criteria": {"billing": "Payments", "shipping": "Delivery"}, "label": "billing"}}}
```

Модель не увидит ни `subject`, ни `label`, ни фигурные скобки в том виде, в каком они здесь написаны. Сначала запись
превратится в плоский текст с делимитерами, затем в список целых чисел, затем в тензоры, затем в скрытые состояния и,
наконец, в распределение вероятностей. Обратный путь тоже нетривиален: вероятности нужно разложить по именам вариантов,
посчитать `confidence` и собрать JSON, который ждёт клиент.

У этого конвейера восемь шагов и шесть владельцев. Почти все ошибки интеграции — не «модель плохо обучена», а
рассинхронизация на стыке: обучение отрендерило текст одним способом, serving другим; чекпоинт прочитал `head.pt` не
через `kev.checkpoint`; порог сравнивается с вероятностью, посчитанной не по тем ключам. Поэтому карта репозитория — не
формальность, а способ отладки. Если вы знаете, какой модуль отвечает за шаг, вы знаете, где смотреть.

## 9.1 Один запрос, восемь шагов

<div class="figure"><img src="assets/kev-pipeline.png" alt="Kev pipeline"/><div class="figure-caption">Рисунок 9.1. Общий путь данных в Kev: record → encode/mask → backbone → pointer head → вероятности и ответ.</div></div>


Контракт System One задаёт вход и выход. Внутри Kev путь выглядит так:

```diagram
JSONL / HTTP
   │
   ├─ 1. load_records / SystemOneRequest     kev.data, kev.api
   ├─ 2. to_record: render + option_text     kev.api
   ├─ 3. materialize: label -> index         kev.data
   ├─ 4. encode: tokens, seg, pos, opt       kev.model
   ├─ 5. forward: hidden states              kev.model.DecisionModel
   ├─ 6. pointer head: logits per option     kev.model.PointerHead
   ├─ 7. softmax + to_answers                kev.model, kev.api
   └─ 8. HTTP body / benchmark row           kev.serve, kev.benchmark
```

На уровне обучения шаги 1–4 те же, но запись приходит не из HTTP, а из `kev.suite` или `kev.data.build`; шаг 7 заменён
лоссом, а шаг 8 — записью `training_metrics.json`. Именно поэтому в `data.py` есть `materialize`: она вызывает
`api.to_record`, а не повторяет рендеринг. Одна функция владеет текстом, и обучение с serving смотрят на один и тот же
байтовый результат.

Разберём шаги по одному.

**Шаг 1. Запись.** В обучении `kev.data.load_records` читает JSONL и проверяет, что у каждого вопроса есть `label`.
В serving FastAPI разбирает тело в `SystemOneRequest` из `kev.api`; Pydantic проверяет типы, число вариантов
(`MAX_OPTIONS = 255`) и то, что вопросов хотя бы один. На этом шаге ещё нет ни одного токена.

**Шаг 2. Рендеринг.** `api.to_record` превращает `state` в текст: строки остаются строками, объекты — парами
`поле: значение`, массивы — строками с дефисами. `render` сохраняет имена полей, потому что для модели это подсказки.
Инструкции рендерятся той же функцией. Варианты `choice` собираются как `имя` или `имя: описание`; `noul` — как два
варианта `no` и `yes`; `score` — как список описаний уровней. Заодно строится `meta`: `id`, `type`, `keys` и `legend`
для `score`. `keys` — это то, под какими именами вернутся вероятности; их выдаёт `api.question_keys`, и ни один другой
модуль не должен выводить их самостоятельно.

**Шаг 3. Метка.** `data.materialize` берёт результат `to_record`, добавляет к каждому вопросу `label` — индекс
правильного варианта для `choice`, `int(bool)` для `noul`, номер уровня для `score`. Здесь же появляются `src`,
`qtype`, `qid` и `keys`. Если у вопроса есть мягкая цель `target`, она нормируется по тем же ключам. После этого запись
готова к токенизации: это обычный словарь `{"state": str, "questions": [...]}`.

**Шаг 4. Токенизация.** `model.encode` — единственное место, где текст становится id. Он добавляет пять служебных
токенов, режет state и ветки по лимитам, строит `seg` (номер вопроса, 0 — state), `pos` (позиции, которые
перезапускаются после state) и `opt` (номер варианта внутри вопроса). Подробности — в главе 10.

**Шаг 5. Forward.** `DecisionModel.forward_batch` выбирает упакованную форму или построчную. На attention-only базе с
коротким packed-входом это один вызов backbone под блочно-каузальной маской. На гибридной Qwen3.5/3.8 — по одной
каузальной строке на вопрос. В обоих случаях возвращаются скрытые состояния, а не логиты.

**Шаг 6. Pointer head.** `PointerHead` берёт вектор на `<decide>` и векторы на `</opt>` каждого варианта, считает
скалярные произведения и превращает их в логиты. Это маленькая линейная голова; у неё нет словаря и нет генерации.

**Шаг 7. Вероятности.** `softmax` по логитам даёт распределение. `api.to_answers` переводит его в форму контракта:
для `noul` — вероятность `true`, для `choice` — argmax, словарь вероятностей и `confidence`, для `score` — ожидаемый
уровень, `legend` и `confidence`.

**Шаг 8. Транспорт.** `kev.serve` добавляет `usage`, `latency_ms`, заголовок запроса и отдаёт JSON. `kev.benchmark`
вместо этого сравнивает распределение с меткой и пишет строку в `rows.json`. Оба — потребители одного и того же
внутреннего результата.

> **Под капотом.** В `data.materialize` и `serve.answer` вызывается один и тот же `api.to_record`. Разница только в
> том, что serving может сначала применить `with_date_facts`, а обучение — нет. Это осознанная асимметрия: препроцессор
> дат включается флагом (`KEV_DATE_FACTS=1`), а не по умолчанию, и его эффект измеряется отдельно.

## 9.2 Карта каталогов

Репозиторий большой, но у каждого файла есть одна зона ответственности. Таблица ниже — сжатая карта; её стоит держать
рядом, когда вы ищете, «где же это происходит».

| Путь | Что здесь живёт |
|---|---|
| `kev/api.py` | Контракт System One: Pydantic-модели, `render`, `to_record`, `to_answers`, `question_keys`, формулы `confidence`, `with_date_facts`. |
| `kev/data.py` | Публичные датасеты и JSONL в обучающие запросы: `Source`, `build`, `load_records`, `materialize`, аугментации `augment`/`none_pair`, политика trainable/eval-only. |
| `kev/suite.py` | Замороженные suite: манифест, `load_split`, `validate_training`, `CONTEXT`, хэши, UTF-8-хелперы. |
| `kev/model.py` | Токенизация и модель: `encode`, `branch_mask`, `fits`, лимиты `MAX_*`/`SERVE_*`, `PointerHead`, `DecisionModel`, построчная форма. |
| `kev/train.py` | Цикл обучения LoRA/full-weight: `training_requests`, `encode_batch`, лоссы, оптимизатор, сохранение рана. |
| `kev/full_ft.py` | Полновесное обучение: `MasterAdamW`, FSDP2, resume points, `save_backbone`. |
| `kev/shared_prefix.py` | Учебный проход «state один раз, ветки от него» для гибридных баз. |
| `kev/checkpoint.py` | Единственный читатель `head.pt`: `Checkpoint`, `Meta`, правило LoRA-vs-full, `LoadOptions`, `warm_start`. |
| `kev/serve.py` | FastAPI, очередь, один модельный поток, prefix cache, маршруты `/v1/*`. |
| `kev/predictors.py` | `LocalPredictor`, `RemotePredictor`, `JevPredictor` — общий интерфейс для benchmark и сравнений. |
| `kev/benchmark.py` | Прогон suite, `rows.json`, `report.json`, CLI оценки. |
| `kev/metrics.py` | Чистые метрики: ECE/Brier/NLL, coverage/AURC, температура, OOF, paired bootstrap. |
| `kev/calibrate.py`, `kev/compare.py` | Отчёт по температуре на ваших строках и парное сравнение двух прогонов. |
| `kev/experiment.py`, `kev/rounds.py`, `kev/autoresearch.py` | Исследовательский контур: конфигурационные trials, зарегистрированные раунды, сессии под бюджетом. |
| `kev/mlx_model.py` | Apple Silicon: mlx-lm backbone, тот же encoder и `PointerHead`, слияние LoRA в fp32. |
| `kev/fused_qwen35.py`, `kev/cuda_graphs.py` | CUDA-ускорение serving: fused-ядра и повтор проходов графами. |
| `kev/publish.py`, `scripts/` | Публикация рана на Hub и скрипты сборки/чтения/калибровки. |
| `tests/` | Исполняемые факты о поведении; `test_conventions.py` — таблица канонических домов. |
| `book/` | Эта книга: `src/`, `code/`, `data/`; сборка в PDF. |

Карта отвечает не только «где код», но и «кто не должен делать чужую работу». `serve.py` не рендерит текст сам,
`train.py` не пишет `head.pt` вручную, `benchmark.py` не считает ECE своими формулами. Каждое такое дублирование
ловит `tests/test_conventions.py`.

## 9.3 Путь записи: от JSONL до тензора

Проследим одну запись по функциям. В обучении всё начинается с `load_records`; в serving — с `SystemOneRequest`.
Ниже — учебный путь, соответствующий обоим.

```diagram
load_records("train.jsonl")                     kev.data
  -> {"state": {...}, "questions": {...}, "_meta": {...}}
materialize(record)                             kev.data
  -> api_request(record)                        kev.data
     -> {"state": ..., "questions": {id: {type, instructions, criteria}}}
  -> SystemOneRequest.model_validate(...)       kev.api
  -> to_record(req)                             kev.api
     -> render(state), render(instructions), option_text(...)
     -> rec = {"state": str, "questions": [{instr, options, label: 0}]}
     -> meta = [{"id", "type", "keys", "legend"?}]
  -> labels/keys/target attached                kev.data
     -> {"state": str, "questions": [{instr, options, label: int, keys, qid, qtype}]}
model.encode(tok, rec, strict=True)             kev.model
  -> {"ids", "seg", "pos", "opt", "decide_idx", "opt_idx", "labels", ...}
model.forward_batch([enc])                      kev.model
  -> [[logits_q1, logits_q2, ...]]
model.probs(enc)                                kev.model
  -> [[p_q1, p_q2, ...]]                        (softmax, CPU)
to_answers(probs, meta)                         kev.api
  -> {"team": {"type": "choice", "choice": "billing", "probabilities": {...}, "confidence": ...}}
```

Разберём промежуточные структуры, потому что именно в них чаще всего смотрят при отладке.

`load_records` возвращает «размеченный запрос»: state, questions и `_meta`. В `_meta` лежат `source`, `id`, `row`,
`split`, `text_sha256`, `group_id`. Для файла пользователя `source` равен `custom`, а `id` — номер строки. Эти поля не
уходят в модель; они нужны, чтобы дедуплицировать данные, группировать split и печатать провенанс.

`to_record` возвращает пару `(rec, meta)`. В `rec["state"]` уже плоский текст. В `rec["questions"]` — список, а не
словарь: порядок вопросов фиксирован порядком ключей во входном JSON. У каждого вопроса есть `instr`, `options` и
заглушка `label: 0`; настоящую метку ставит `materialize`. `meta` хранит `keys` — имена, под которыми будут отданы
вероятности. Для `choice` это ключи `criteria`, для `noul` — `["false", "true"]`, для `score` — строки `"0"`, `"1"`,
… Именно `meta`, а не порядок вариантов, связывает логиты с ответом.

`model.encode` возвращает словарь с шестью важными полями. `ids` — токены; `seg` — сегмент каждого токена (0 для
state, `k` для вопроса `k`); `pos` — позиции; `opt` — номер варианта внутри вопроса или служебные `OPT_NONE`,
`OPT_DECIDE`; `decide_idx` — индексы токена `<decide>`; `opt_idx` — индексы `</opt>` для каждого варианта. Плюс
`labels` и флаг `state_truncated`. Этого достаточно, чтобы посчитать forward и прочитать голову, не заглядывая обратно
в текст.

`forward_batch` возвращает вложенный список: по одному списку логитов на запись, внутри — по одному тензору на вопрос.
`probs` применяет `softmax` и переносит результат на CPU. Всё, что дальше, работает уже с числами.

## 9.4 Forward: от токенов до логитов

`DecisionModel.forward_batch` — развилка. Сначала `rows_form(encs)` отвечает, можно ли упаковать все вопросы в одну
последовательность. На гибридной базе ответ всегда «нет»: рекуррентные слои DeltaNet не умеют блочно-каузальную маску.
На attention-only базе ответ «нет» только если packed-последовательность длиннее `SERVE_MAX_PACKED` (16 384 токена):
маска `L × L` растёт квадратично, и её дешевле заменить строками.

В упакованной ветке `hidden_batch` собирает `[B, L]` id и позиции, строит аддитивную маску `[B, 1, L, L]` через
`branch_mask_batch` и вызывает backbone. Результат — `[B, L, d]` в fp32. Затем `_readout` для каждого вопроса берёт
строку `<decide>` и строки `</opt>` и передаёт их в `head`.

В построчной ветке `forward_rows_batch` вызывает `rows_of`, который режет encoding на state и ветки. Каждая ветка
становится отдельной каузальной строкой `state + branch`; `_rows_hidden` прогоняет их через backbone порциями
`rows_per_pass`, а `head` читает те же смещения. По построению вопросы изолированы: строка вопроса `k` не содержит
токенов вопроса `j`. На attention-only модели это математически эквивалентно packed-форме; тест
`test_rows_match_packed` проверяет совпадение с точностью fp32.

У построчной формы есть цена: state пересчитывается для каждого вопроса. В обучении это принимают; в serving state
считается один раз и кладётся в prefix cache (`DecisionModel.prefix`, `probs_with_prefix`). Поэтому serving и обучение
дают одинаковые вероятности, но разные профили памяти и времени.

## 9.5 Обратный путь: от вероятностей к ответу

`api.to_answers` — вторая половина контракта. Она получает список распределений и `meta` и собирает ответ по типу.

Для `noul` берётся `p[1]`, вероятность `true`. Для `choice` — argmax по `p`, словарь `keys[i] -> p[i]` и `confidence`
по формуле `(p_max - 1/K) / (1 - 1/K)`. Для `score` — математическое ожидание номера уровня, `legend` из `meta` и
`score_confidence`, которая измеряет близость распределения к модальному уровню. Все числа округляются до четырёх
знаков: при 255 вариантах сумма округлённых вероятностей всё ещё укладывается в допуск контракта.

Здесь важно, что `to_answers` не знает, откуда взялись вероятности. Ей всё равно, посчитал ли их torch на CUDA,
MLX на Metal или удалённый сервер. Это свойство и позволяет `kev.benchmark` оценивать Jev через `--remote`: тот же
`to_answers`, другой источник распределений.

## 9.6 Канонические дома

В репозитории есть правило: у каждого факта один дом. Если факт нужен в двух местах, вызывается хелпер, а не
копируется формула. `tests/test_conventions.py` — исполняемая таблица этих правил. Она сканирует `kev/`, `scripts/`,
`space/`, `tests/` и `modal_app.py` и падает, если находит вторую копию.

| Факт | Канонический дом |
|---|---|
| Чтение и запись `head.pt` | `kev.checkpoint` (`Meta`, `read_meta`, `write_meta`) |
| Переменные `KEV_DTYPE`, `KEV_MERGE`, `KEV_ATTN`, `KEV_LORA_SCALE`, `KEV_TEMPERATURE`, `KEV_BACKEND`, `KEV_CUDA_GRAPHS`, `KEV_FUSED` | `LoadOptions.from_env` |
| LoRA это или полные веса, где шарды | `Checkpoint.full`, `Checkpoint.shards` |
| Превращение чекпоинта в модель | `kev.checkpoint` (`Checkpoint.load`) |
| Ключи вариантов | `api.question_keys` |
| Учебный контекст | `model.MAX_STATE`/`MAX_BRANCH`/`MAX_PACKED`, `model.training_context`, `model.fits` |
| UTF-8 JSON/JSONL | `kev.suite.read_json`/`write_json`/`read_jsonl`/`write_jsonl` |
| Манифест suite | `kev.suite.read_manifest` |
| Хэш нормализованного текста | `kev.suite.text_digest` |
| Выбор устройства | `kev.device` |

Почему это важно для чтения кода? Потому что «очевидное» место часто не является домом. Например, `serve.py` не
читает `KEV_DTYPE` сам: он вызывает `LoadOptions.from_env` и потом меняет дефолты для serving. `benchmark.py` не
сравнивает `head.pt` с файлами адаптера: это делает `Checkpoint.full`. Если вы добавляете новую настройку, сначала
найдите её дом, и только потом пишите код.

> **Практика.** Когда поведение кажется странным, начните с `tests/test_conventions.py`. Если правило уже есть, тест
> покажет, какой хелпер надо звать. Если правила нет, добавьте строку в таблицу — это дешевле, чем искать вторую копию
> формулы через полгода.

## 9.7 Где расходятся обучение и serving

На уровне текста обучение и serving идентичны: обе стороны идут через `to_record`. Дальше начинаются различия,
которые полезно держать в голове.

| Аспект | Обучение | Serving |
|---|---|---|
| Источник записи | suite, `build`, `load_records` | HTTP-запрос |
| Аугментация | `augment`, `none_pair`, permutation | нет |
| Контекст | 384 state / 1024 branch / 2048 packed | 8192 / 8192 / 16384 |
| Строгость | `strict=True`, длинное — ошибка | state обрезается, ветка — 422 |
| Форма | packed или rows; `shared_prefix` для full-weight | packed или rows; prefix cache |
| Выход | лосс, градиенты | `to_answers`, JSON |
| Температура | всегда 1.0 | из `head.pt` или `KEV_TEMPERATURE` |

Два следствия. Первое: запись, которую модель видела в обучении, не должна быть длиннее учебного контекста; иначе
`fits` отбросит её ещё до тренировки. Второе: serving принимает более длинный вход, но качество на нём не обещано.
Это не баг, а граница обученного распределения; глава 10 разбирает лимиты, глава 13 — поведение сервера.

Есть и третье, менее очевидное: `option_isolation` меняет форму и маску, но не текст. Если чекпоинт обучен с
изоляцией вариантов, serving должен включить её из `head.pt`; `Checkpoint.load` так и делает. Ручная сборка
`DecisionModel` без чтения `Meta` легко забудет этот флаг и получит другие вероятности при том же тексте.

## 9.8 Что читать дальше

Дальше книга идёт вглубь по тому же пути. Глава 10 разбирает шаг 4: токенизатор, пять делимитеров, маски и лимиты.
Глава 11 — шаги 5–6: гибридный backbone, LoRA, pointer head и две формы forward. Глава 12 — шаг 0, который остался за
кадром: как чекпоинт превращается в модель, какие у него поля и какие переменные окружения меняют загрузку. Глава 13
возвращается к шагу 8 и показывает, как всё это живёт в одном серверном потоке.

Если вы хотите не читать, а потрогать, начните с `runs/smoke`: учебный прогон на минуту создаёт настоящий run
directory с `head.pt`, адаптером и токенизатором. Дальше `Checkpoint.load` и `model.probs` дадут те же структуры,
которые разобраны выше.

## Упражнения

1. Возьмите любую строку из `evals/smoke-v1` (development), вызовите `api.to_record` и `data.materialize`. Выпишите
   `state`, `options`, `keys` и `label`. Совпадает ли `label` с индексом правильного варианта?
2. Проследите `model.encode` на записи с двумя вопросами и тремя вариантами в каждом. Нарисуйте `seg`, `pos` и `opt`
   по индексам. Где заканчивается state и начинается каждая ветка?
3. Запустите `DecisionModel.forward_batch` на attention-only базе и на гибридной. Какая ветка `rows_form` сработала?
   Сравните вероятности с `forward_rows_batch` и объясните, почему они должны совпасть.
4. Найдите в `tests/test_conventions.py` три правила, которые вы могли бы нарушить, если бы писали новый модуль
   загрузки. Какой хелпер вызывает каждое из них?
5. Добавьте в `to_record` гипотетический четвёртый тип вопроса. Какие поля `meta` и `to_answers` пришлось бы изменить?
   Почему `question_keys` — правильное место для ключей, а не сам `to_answers`?
6. Сравните `serve.answer` и `benchmark` на одной записи. Где именно они расходятся: в рендеринге, в контексте или в
   сериализации? Найдите место в коде.
