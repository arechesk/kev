# Схема `head.pt`

`head.pt` — маленький файл, который делает каталог чекпоинтом. В нём нет весов бэкбона (они в отдельном адаптере или шардах), но есть всё, без чего загрузчик не соберёт модель: поля `Meta`, состояние pointer head и температура калибровки. Если `head.pt` потерян или поля расходятся с файлами, чекпоинт не загрузится или загрузится неправильно.

Это приложение — референс формата. Источник истины — `kev/checkpoint.py` (`Meta`, `read_meta`, `write_meta`, `Checkpoint`). Всё, что описано ниже, проверено по коду; примеры значений иллюстративны, а не взяты из конкретного релиза.

## C.1 Минимальный состав run

Чекпоинт — не весь run, а его загружаемая часть. Отчёт и строки лежат рядом, потому что без них нельзя воспроизвести числа.

```tree
runs/<name>/
  checkpoint/
    head.pt
    adapter_config.json          # LoRA run
    adapter_model.safetensors    # LoRA run
    config.json                  # full-weight run
    model*.safetensors           # full-weight run
    tokenizer.json ...           # всегда
  report.json                    # после benchmark
  rows.json                      # построчные логиты
  predictions.jsonl              # сырые ответы
```

`head.pt` есть в обоих типах. Различаются только веса бэкбона: адаптер для LoRA, шарды для full-weight. Токенизатор всегда берётся из базы, но копия в каталоге нужна, чтобы чекпоинт был самодостаточным.

## C.2 Что лежит в файле

`head.pt` — это `torch.save` словаря. При чтении `Meta.from_dict` отделяет известные поля от остального: известные получают типы по умолчанию, остальное складывается в `extra` без потерь.

```python
{
  "base": "Qwen/Qwen3.5-4B-Base",   # HF id базовой модели
  "base_revision": "<sha>",         # commit базы; null допустим для старых
  "lora": 16,                       # ранг LoRA; 0 у full-weight
  "head_dim": 256,                  # размерность pointer head
  "option_isolation": False,        # изоляция вариантов
  "special_embeddings": False,      # обучаемые спец-эмбеддинги
  "weights_dtype": "bf16",          # тип весов бэкбона при обучении
  "temperature": 1.38,              # температура калибровки
  "holdout": [],                    # исключённые источники
  "weights": "lora",                # "lora" | "full"
  "head": { ... },                  # state_dict pointer head
  "temperature_fit": { ... },       # OOF-отчёт (в extra)
  "args": { ... },                  # аргументы обучения (в extra)
  "suite_sha256": "<sha>"           # хеш manifest suite (в extra)
}
```

`Meta.KNOWN` перечисляет девять полей плюс `base`: `base`, `head`, `base_revision`, `lora`, `head_dim`, `option_isolation`, `special_embeddings`, `weights_dtype`, `temperature`, `holdout`, `weights`. Всё, чего нет в этом списке, не теряется: `from_dict` кладёт это в `extra`, а `to_dict` возвращает обратно. Поэтому `scripts/calibrate_checkpoint.py` может прочитать файл, обновить `temperature` и `temperature_fit`, записать обратно, не разрушив `args` и `init_source`.

```python
from kev.checkpoint import read_meta, write_meta

meta = read_meta("runs/kev-4b/checkpoint")
print(meta.base, meta.weights, meta.temperature)
print(meta.extra["args"]["lr"])
meta.temperature = 1.42
write_meta("runs/kev-4b/checkpoint", meta)   # extra сохраняется
```

## C.3 Поля `Meta`

| Поле | Тип | По умолчанию | Что означает |
|---|---|---|---|
| `base` | `str` | обязательно | Hub id базовой модели. Токенизатор всегда берётся отсюда. |
| `head` | `dict \| None` | `None` | `state_dict` pointer head; грузится в `m.head`. |
| `base_revision` | `str \| None` | `None` | Commit базы. Проверяется при `warm_start`. |
| `lora` | `int` | `0` | Ранг LoRA; `0` у full-weight. |
| `head_dim` | `int` | `256` | Размерность головы; должна совпадать у `--init_from`. |
| `option_isolation` | `bool` | `False` | Изоляция вариантов; требует packed mask. |
| `special_embeddings` | `bool` | `False` | Обучаемые спец-эмбеддинги; влияет на совместимость. |
| `weights_dtype` | `str` | `"fp32"` | `fp32` или `bf16`; bf16-чекпоинты грузятся bf16. |
| `temperature` | `float` | `1.0` | Температура, применяемая `PointerHead` в eval. |
| `holdout` | `list` | `[]` | Источники, исключённые из обучения; используется в отчётах. |
| `weights` | `str` | `"lora"` | `"lora"` или `"full"`; должен совпадать с файлами. |

Два поля чаще всего вызывают ошибки. `weights` — потому что загрузчик сверяет его с содержимым каталога: если `head.pt` говорит `"lora"`, а `adapter_config.json` нет, будет `ValueError`. `base_revision` — потому что `--init_from` сравнивает архитектурные поля `COMPAT_FIELDS` до загрузки; несовпадение базы или ревизии — ошибка, а не «загрузим что получится».

`special_embeddings` и `option_isolation` входят в `COMPAT_FIELDS` вместе с `base`, `base_revision`, `lora`, `head_dim` и `weights`. Это защита от частичной загрузки: `peft` и `load_state_dict(strict=False)` молча пропускают несовпадающие ключи, и модель с половиной весов всё равно обучается и выдаёт loss.

## C.4 Файлы LoRA и full-weight

Формат каталога определяется наличием файлов, а `Meta.weights` должен с ним согласовываться.

| Тип | Обязательные файлы | Что грузится |
|---|---|---|
| LoRA | `head.pt`, `adapter_config.json`, `adapter_model.safetensors`, токенизатор | База по `meta.base` + адаптер; merge по `LoadOptions.merge` |
| Full-weight | `head.pt`, `config.json`, `model*.safetensors` (shards + index), токенизатор | Бэкбон из каталога, без merge |

`Checkpoint.full` — свойство, которое возвращает `True` для full-weight и проверяет согласие с `head.pt`. `Checkpoint.shards()` — отсортированный `glob("model*.safetensors")`; `weights_sha256()` считает либо sha256 адаптера, либо sha256 по строке `name:hash` каждого шарда. Это то, что `warm_start` записывает в провенанс как `weights_sha256`.

```bash
# LoRA
runs/kev-4b/checkpoint/
  adapter_config.json
  adapter_model.safetensors
  head.pt
  tokenizer.json tokenizer_config.json ...

# full-weight
runs/r19-27b/00-trial-0/checkpoint/
  config.json
  model.safetensors.index.json
  model-00001-of-000NN.safetensors
  head.pt
  tokenizer.json tokenizer_config.json ...
```

`kev.publish` использует ту же логику: для LoRA публикует адаптер, для full-weight — `config.json` и все шарды. Всегда едут `head.pt`, токенизатор и `eval.json`; `train.log` добавляется, если найден.

> **Ловушка.** Full-weight чекпоинт всегда грузится bf16 и несвёрнутым, даже если вы просите `KEV_DTYPE=fp32`. `_full_torch` ставит `dtype=opts.dtype or torch.bfloat16`, а `lora_scale != 1` для full-weight — ошибка, потому что интерполировать нечего. Не ждите, что `KEV_DTYPE=fp32` превратит 27B в fp32-модель: он либо upcast'нет веса (и не влезет), либо оставит bf16.

## C.5 Температура и OOF-отчёт

`PointerHead` применяет `head.pt["temperature"]` только в eval-режиме. `scripts/calibrate_checkpoint.py` подбирает одну T на development-строках, пишет её в `Meta.temperature` и складывает отчёт в `Meta.extra["temperature_fit"]`.

Структура отчёта:

```python
{
  "rows": "runs/.../development/rows.json",
  "n": 656,
  "method": "grid",                 # TEMPERATURE_FIT_METHOD
  "cross_validation": {
    "raw":           {"n": ..., "ece": ..., "brier": ..., "nll": ...,
                      "confident_error_rate": ..., "coverage_at_5pct_error": ...},
    "out_of_fold":   { ... те же ключи ... },
    "ece_ci95":      {"raw": [lo, hi], "out_of_fold": [lo, hi], "delta": [lo, hi]},
    "separated":     True,          # интервал delta не накрывает ноль
    "temperatures":  [1.31, 1.37, 1.40, 1.35, 1.39],   # по фолдам
    "folds":         5,
    "seed":          0,
    "samples":       1000,
    "groups":        123,
    "unit":          "source-stratified (source, group); ..."
  }
}
```

Ключевое различие: `temperature` — это T, подобранная на **всех** development-строках и записанная в чекпоинт; `cross_validation.out_of_fold` — честная оценка, где для каждой строки T подбиралась без неё. `separated=True` означает, что OOF-калибровка статистически отличима от сырых логитов; `False` — что на этих данных выигрыш не доказан.

`fit_temperature` минимизирует NLL по сетке из 81 точки на `0.25..4` (см. `kev/metrics.py`). Это не меняет argmax: температура монотонна, поэтому accuracy до и после совпадает, а ECE/Brier/NLL меняются.

```bash
uv run python scripts/calibrate_checkpoint.py \
  --run runs/night2-9b-du/00-trial-0/checkpoint \
  --rows runs/night2-9b-du/00-trial-0/development/rows.json \
  --transfer runs/night2-9b-du/00-trial-0/transfer/rows.json
```

`--temperature` пропускает подбор и CV, записывая заданное значение (полезно для воспроизведения). `--transfer` только печатает до/после, никогда не подбирает T на переносе.

## C.6 `LoadOptions` и загрузка

`Checkpoint.load(device, opts)` — единственный путь от файлов к модели. Он выбирает backend (`backend()`), грузит токенизатор из базы, собирает `DecisionModel` или `MLXDecisionModel`, применяет LoRA или full-веса, грузит голову и ставит температуру.

| Поле `LoadOptions` | По умолчанию | Влияет на `head.pt`? |
|---|---|---|
| `dtype` | `None` (fp32) | Нет; но bf16 меняет числа |
| `merge` | `True` | Нет; только на способ загрузки LoRA |
| `attn` | `None` | Нет |
| `lora_scale` | `1.0` | Нет; интерполирует веса |
| `temperature` | `None` (из `head.pt`) | Переопределяет T в памяти |
| `backend` | `None` (torch) | Нет |
| `cuda_graphs` | `None` (off) | Нет |
| `fused` | `None` (off) | Нет |

Порядок применения температуры: `m.head.temperature = meta.temperature if opts.temperature is None else opts.temperature`. То есть `KEV_TEMPERATURE` переопределяет файл, а не переписывает его. `KEV_TEMPERATURE=1.0` даёт сырые логиты, не трогая `head.pt`.

```python
from kev.checkpoint import Checkpoint, LoadOptions
import torch

ck = Checkpoint("jaredpalmer/kev-4b")
print(ck.meta.base, ck.meta.weights, ck.meta.temperature)
print(ck.weights_sha256()[:16])

tok, model = ck.load("cuda", LoadOptions(dtype=torch.bfloat16, temperature=1.0))
```

## C.7 Проверка целостности

Перед публикацией или сравнением пройдите шесть проверок.

| Проверка | Команда / поле | Ожидание |
|---|---|---|
| `head.pt` читается | `read_meta(run)` | нет исключения |
| `weights` согласован | `Checkpoint(run).full` | не бросает `ValueError` |
| Голова загружается | `ck.load(device)` | `load_state_dict` без ошибок |
| Температура есть | `meta.temperature` | число > 0 |
| OOF-отчёт есть | `meta.extra["temperature_fit"]["cross_validation"]` | `separated` и интервалы |
| Провенанс есть | `meta.extra["args"]`, `suite_sha256`, `init_source` | заполнены |

Если `head.pt` от older-чекпоинта не содержит `weights`, `Meta` подставит `"lora"`. Это совпадёт с адаптером, но для старого full-weight каталога без `weights` загрузчик может ошибиться. Поэтому новые чекпоинты всегда пишут `weights` явно (`kev.train` делает это в `Meta(...)`).

## C.8 Что коммитить

В git едут модель-карта, маленькие отчёты, манифесты и `head.pt` только если он не содержит весов бэкбона. Не едут сами веса, сырые партиции и приватные артефакты: для них есть Hub и volume. Проверка простая: если файл больше десятков мегабайт или меняется при каждом запуске, ему не место в репозитории. `.gitignore` уже исключает `runs/`, кроме ledgers, отчётов и provenance.

## Упражнения

1. Прочитайте `head.pt` любого локального чекпоинта через `read_meta`. Выпишите все ключи `extra` и объясните, какие из них нужны для провенанса.
2. Создайте копию LoRA-чекпоинта, удалите `adapter_config.json` и попробуйте загрузить. Прочитайте ошибку `Checkpoint.full` и восстановите файл.
3. Подберите температуру на development-строках с `--folds 3` и `--folds 5`. Сравните `temperatures` и `separated`. Насколько вывод зависит от числа фолдов?
4. Сравните `weights_sha256()` для LoRA и full-weight чекпоинтов. Что именно хешируется в каждом случае?
5. Загрузите чекпоинт с `LoadOptions(temperature=1.0)` и с `LoadOptions()`. Сравните вероятности и argmax. Объясните, почему accuracy не меняется.
