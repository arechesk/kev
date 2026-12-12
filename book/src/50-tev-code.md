# Tev: устройство кода и обучение

В предыдущей главе Tev выглядел как простой контракт. Здесь разберём, как этот контракт реализован в репозитории `togethercomputer/tev1` (ревизия `1dde778`) и как из него собирается обучающий пайплайн.

Главные файлы:

- `examples/decide.py` — inference: валидация входа, сборка payload, вызов API, разбор ответа;
- `examples/train_together.py` — preview/launch fine-tuning job;
- `build_dataset.py` — сборка JSONL-датасета из источников.

## 50.1 `decide.py`: минимальный production-shaped клиент

`decide.py` намеренно написан на стандартной библиотеке Python. Это полезно для учебного репозитория: легко читать и запускать.

### Валидация payload

```python
# /tmp/tev1/examples/decide.py (фрагмент с комментариями)
def payload(record, model):
    # 1) Проверяем обязательные поля контракта.
    for field in ("state", "question", "options"):
        if field not in record:
            raise ValueError(f"Missing {field}")

    options = record["options"]
    # 2) Ограничиваем число вариантов (A..X => максимум 24).
    if not isinstance(options, list) or not 2 <= len(options) <= 24:
        raise ValueError("Supply 2–24 options")
    if any(not isinstance(o, dict) for o in options):
        raise ValueError("Each option must be an object")

    # 3) Метки должны идти подряд: A,B,C,...
    if [o.get("label") for o in options] != list("ABCDEFGHIJKLMNOPQRSTUVWX"[:len(options)]):
        raise ValueError("Use consecutive unique labels A–X")

    # 4) У каждого option есть непустые key/description.
    for o in options:
        if any(not isinstance(o.get(k), str) or not o[k].strip()
               for k in ("key", "description")):
            raise ValueError("Each option needs a nonempty key and description")

    # 5) Ключи вариантов уникальны (важно для маппинга ответа).
    if len({o["key"] for o in options}) != len(options):
        raise ValueError("Option keys must be unique")

    if not isinstance(record["question"], str) or not record["question"].strip():
        raise ValueError("Supply a nonempty question")

    # 6) В запрос отправляем только decision-поля (без answer/provenance из eval-записи).
    decision = {k: record[k] for k in ("state", "question", "options")}
    ...
```

Это хороший пример «границы ввода»: до вызова модели мы уже гарантируем форму задачи.

### Сборка запроса к модели

```python
    return {"model": model, "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(decision, ensure_ascii=False)}],
        "temperature": 0,                 # детерминированный выбор
        "max_tokens": 8,                  # ответ должен быть коротким
        "logprobs": True, "top_logprobs": 5,  # можно посмотреть уверенность
        "response_format": {"type": "regex",
                            "pattern": "(" + "|".join(o["label"] for o in options) + ")"},
        "chat_template_kwargs": {"enable_thinking": False}}
```

Ключевые решения:

- **regex constraint** ограничивает выход одной допустимой буквой;
- **logprobs** дают наблюдаемость;
- **temperature=0** уменьшает случайность (но не отменяет необходимость eval).

### Разбор ответа

```python
def select(response, options):
    text = response["choices"][0]["message"].get("content")
    if not isinstance(text, str):
        raise ValueError("Response has no text")
    selected = next((o for o in options if o["label"] == text.strip()), None)
    if selected is None:
        raise ValueError("Model did not return exactly one allowed answer label")
    return {"label": selected["label"], "key": selected["key"]}
```

Даже при regex клиент всё равно проверяет ответ. Это правильный defensive pattern.

## 50.2 `train_together.py`: recipe как код

`train_together.py` не прячет обучение в «магической» CLI-команде, а хранит настройки в явном dict.

```python
# /tmp/tev1/examples/train_together.py (фрагмент)
SETTINGS = dict(
    model="Qwen/Qwen3.5-4B",
    suffix="tev1-4B-experimental",
    training_method="sft",
    lora=True,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0,
    lora_trainable_modules="all-linear",
    n_epochs=1,
    batch_size=8,
    learning_rate=5e-5,
    max_seq_length=2048,
    packing=True,
    n_evals=6,
    n_checkpoints=3,
    train_on_inputs=False,
)
```

Что важно заметить:

- это **SFT LoRA** на обычной chat-модели;
- `train_on_inputs=False` — учим ответ, а не копировать prompt;
- `packing=True` — эффективность по токенам;
- рецепт по умолчанию preview-only; реальный запуск требует `--launch`.

Паттерн запуска:

```diagram
preview settings -> upload train/dev -> create fine_tuning job -> save job id
```

Это хороший operational habit: не запускать billed job случайно.

## 50.3 `build_dataset.py`: от сырого датасета к decision JSONL

`build_dataset.py` показывает, что в Tev данные — это тоже код.

### Канонизация и детерминизм

```python
SEED = 20260920
...
def rng_for(value):
    return random.Random(int(digest(f"{SEED}:{value}"), 16))
```

Для многих операций используется детерминированный RNG от ключа/значения. Это помогает воспроизводимости (какие варианты перемешались, какой sample выбран).

### Финальная сборка записи

```python
def finalize(source, record_id, state, question, options, gold, split, provenance, kind="choice", group=None):
    key = f"{source}:{record_id}"
    rng = rng_for(key)
    # Для score порядок уровней сохраняется, для categorical вариантов — перемешивается.
    if kind != "score":
        options = list(options)
        rng.shuffle(options)

    tagged = [{"label": LABELS[i], "key": k, "description": d} for i, (k, d) in enumerate(options)]
    answer = next(o["label"] for o in tagged if o["key"] == gold)
    return {"id": key, "source": source, "split": split, "kind": kind,
            "group_id": group or ...,
            "state": state, "question": question, "options": tagged,
            "answer": answer, "answer_key": gold, "provenance": provenance}
```

Что здесь важно:

- перемешивание options снижает позиционный bias;
- ответ хранится как `label` и как `answer_key`;
- есть `provenance`/`group_id` для аудита и честных split'ов.

### Формат обучения

```python
def messages(record):
    payload = {k: record[k] for k in ("state", "question", "options")}
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        {"role": "assistant", "content": record["answer"]},
    ]
```

То есть training example — обычный chat SFT пример, где assistant должен выдать букву.

## 50.4 Где в Tev простота, а где цена

**Простота:**

- обычный LLM stack;
- минимум кастомного runtime;
- легко дебажить payload/logprobs.

**Цена/риски:**

- ответ опирается на текстовую генерацию буквы (даже если constrained);
- вероятность по букве не то же самое, что pointer distribution по option spans;
- несколько вопросов/branch isolation/structured decision head не являются центральной архитектурой.

## 50.5 Что стоит перенять у Tev

Даже если вы строите Kev-стиль систему, у Tev есть удачные практики:

- строгая валидация входа до inference;
- явный `repo@commit`/provenance в данных;
- preview-only режим для платных операций;
- детерминированная сборка датасета.

## Упражнения

1. Какие проверки в `payload()` защищают от сломанного датасета, а какие — от неоднозначного ответа?
2. Почему `answer_key` полезнее хранить рядом с `answer` (буквой)?
3. Что сломается, если перемешать options в `score`-вопросе?
4. Почему `train_on_inputs=False` обычно важен для SFT?
5. Сравните сигнал `logprobs` у Tev и `softmax(logits)` у Kev: что общего и что различается?

## Источник

- Репозиторий: `https://github.com/togethercomputer/tev1`
- Ревизия, разобранная в книге: `1dde778` (локальный clone: `/tmp/tev1`)

## Источники

- Tev repository: https://github.com/togethercomputer/tev1
- Разобранная ревизия: `1dde778` (локальный clone `/tmp/tev1`)
- Локальные файлы: `examples/decide.py`, `finetune.py`, `evals/metric.py`, `evals/eval.py`
