# Kev: устройство decision-модели в коде

Эта глава — практический walkthrough по коду Kev. Цель не пересказать весь репозиторий, а показать, как один запрос проходит путь `JSON -> record -> tokens -> hidden states -> logits -> answer`, и где в коде живут инварианты, о которых говорилось раньше.

Опираться будем на реальные файлы репозитория: `kev/api.py`, `kev/model.py`, `kev/train.py`, `kev/checkpoint.py`, `kev/serve.py`.

## 48.1 Карта модулей

<div class="figure"><img src="assets/diagrams/kev-modules.png" alt="kev-modules"/><div class="figure-caption">Рисунок 48.1. Путь запроса по модулям: `api.py` строит запись, `model.py` кодирует и считает логиты, `serve.py` держит HTTP и батчи, `checkpoint.py` отвечает за загрузку.</div></div>

| Модуль | Роль | Ключевые символы |
|---|---|---|
| `kev/api.py` | Контракт System One, рендер state, разбор ответов | `SystemOneRequest`, `to_record`, `render`, `question_keys` |
| `kev/model.py` | Токенизация/маски/row form/pointer head/forward | `encode`, `branch_mask_batch`, `rows_of`, `rows_form`, `PointerHead`, `DecisionModel` |
| `kev/train.py` | Training loop, loss | `training_requests`, `batch_loss`, `encode_batch`, `main` |
| `kev/checkpoint.py` | Загрузка/сохранение чекпоинта, backend selection | `Checkpoint`, `LoadOptions`, `read_meta`, `warm_start` |
| `kev/serve.py` | HTTP API, batching, prefix cache, CUDA graphs | `Server`, FastAPI routes |

## 48.2 Контракт: из запроса в record

`kev/api.py` принимает TypeSafe/System One-совместимый запрос и превращает его во внутреннюю запись. Это важно: и обучение, и serving используют один путь.

```python
# kev/api.py (фрагмент, с комментариями)
def to_record(req: SystemOneRequest):
    """-> внутренняя запись для encode() плюс метаданные вопросов."""
    qs, meta = [], []
    for qid, q in req.questions.items():          # вопросы приходят словарём
        if q.type == "noul":
            c = q.criteria or {}
            opts = [option_text("no", c.get("false")),
                    option_text("yes", c.get("true"))]
        elif q.type == "choice":
            opts = [option_text(k, v) for k, v in q.criteria.items()]
        else:                                      # score: уровни по порядку
            opts = [render(x) for x in q.criteria]
        qs.append({"instr": render(q.instructions), "options": opts, "label": 0})
        meta.append({"id": qid, "type": q.type,
                     "keys": question_keys(q.type, q.criteria)})
    return {"state": render(req.state), "questions": qs}, meta
```

Идея: формат текста стабилен. Если training рендерит иначе, чем serving, модель видит другой distribution. Второй элемент возврата, `meta`, хранит имена ключей: по ним вероятности из `encode` снова превращаются в читаемый ответ.

## 48.3 Encode: текст становится тензорами

`encode()` в `kev/model.py` — место, где появляется геометрия модели.

```python
# kev/model.py (упрощённо)
def encode(tok, rec, max_state=MAX_STATE, max_branch=MAX_BRANCH, strict=False, option_isolation=False):
    # 1) Пользовательский текст санитизируется: <|...|> нельзя подделать.
    state_tokens = user_tokens(tok, rec["state"])

    # 2) State обрезается (или падает в strict режиме).
    if strict and len(state_tokens) + 1 > max_state:
        raise ContextOverflow(...)
    S = [tok.convert_tokens_to_ids(SPECIAL[0])] + state_tokens[: max_state - 1]

    # 3) Для каждого вопроса строится branch: <q> instr <opt>... </opt> <decide>
    for k, q in enumerate(rec["questions"], start=1):
        instr = [q_id] + user_tokens(tok, q["instr"])
        spans = [[o_id] + user_tokens(tok, o) + [c_id] for o in q["options"]]
        br = instr + [t for sp in spans for t in sp] + [d_id]
        # Ветка не обрезается молча: переполнение = ошибка.
        if len(br) > max_branch - len(S):
            raise ContextOverflow(...)

        # 4) Индексы ответа: где <decide> и где </opt> каждого варианта.
        decide_idx.append(...)
        opt_idx.append(...)

    return {"ids": ids, "seg": seg, "pos": pos, "opt": opt,
            "decide_idx": decide_idx, "opt_idx": opt_idx, "labels": ...}
```

Что здесь критично:

- `user_tokens()` защищает delimiters;
- state может truncation-иться, branch — нет;
- `seg`/`opt` потом питают mask;
- `decide_idx`/`opt_idx` — единственный «адрес» ответа.

Разберём каждый пункт, потому что от них зависит всё дальше. `user_tokens()` преобразует `<|name|>` в `<¦name¦>` до токенизации. Без этого пользователь мог бы прислать строку, которая выглядит как граница варианта, и pointer head прочитал бы чужой span. Это не редкий случай: state часто приходит из внешнего API, и текст там не контролируется.

`max_state` и `max_branch` считают по-разному. State обрезается: длинный документ превращается в его начало, и поле `state_truncated` говорит об этом явно. Branch не обрезается: если инструкция и варианты не влезают в `max_branch`, `encode` бросает `ContextOverflow`. Так сделано потому, что отрезанный вариант меняет саму эффективную задачу, а отрезанный state только убирает контекст, который модель и так могла не использовать.

`seg` хранит номер сегмента для каждого токена: 0 для state, $k$ для $k$-го вопроса. `opt` хранит номер варианта внутри вопроса: `OPT_NONE` для state и инструкции, 0 до $K-1$ для вариантов, `OPT_DECIDE` для замыкающего токена. По этим двум массивам потом строится маска.

`decide_idx` и `opt_idx` — позиции, по которым модель читает ответ. `decide_idx[k]` — индекс токена `<decide>` в $k$-м вопросе. `opt_idx[k]` — список индексов токена `</opt>`, который закрывает каждый вариант. Голова берёт hidden state только из этих позиций, и всё остальное ей не нужно.

> **Под капотом.** В `option_isolation=True` меняется только `pos`, а `decide_idx` и `opt_idx` остаются теми же индексами в packed-последовательности. Это удобно: mask-код и голова не знают, изолированы ли варианты, они работают с индексами, а изоляцию задаёт геометрия позиций и маска.

## 48.4 Mask и row form

Для packed attention-only пути строится block-causal mask:

```python
causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device))  # обычная causal mask
same = (s[:, None, :] == s[:, :, None]) | (s[:, None, :] == 0)          # same branch или state
allow = causal[None] & same & valid_key                                   # block-causal правило
```

Но hybrid Qwen3.5 (с Gated DeltaNet) не может честно соблюдать эту маску в packed-виде, поэтому:

```python
def rows_form(self, encs):
    # Hybrid backbone (Gated DeltaNet) не может честно выполнить packed block-causal mask.
    # Тогда каждый вопрос прогоняется отдельной causal row: state + question branch.
    return self.hybrid or max((len(e["ids"]) for e in encs), default=0) > SERVE_MAX_PACKED
```

Это одно из самых важных архитектурных решений Kev: корректность изоляции важнее packed-эффективности.

## 48.5 Pointer head: как логиты становятся ответом

Backbone даёт hidden state на каждый токен. Pointer head сравнивает состояние на `<decide>` с состояниями на `</opt>`.

```python
class PointerHead(nn.Module):
    def __init__(self, d, dp=256):
        super().__init__()
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)  # query/key projections
        self.scale = 1 / math.sqrt(dp)
        self.temperature = 1.0  # calibration temperature, применяется только в eval mode

    def forward(self, h_decide, h_opts):  # [d], [K,d] -> [K]
        z = (self.k(h_opts) @ self.q(h_decide)) * self.scale  # score каждого option
        # В обучении temperature=1 (raw logits). В eval можно делить на T для calibration.
        return z if self.training or self.temperature == 1.0 else z / self.temperature
```

Комментарий к сути:

- модель не генерирует текст ответа;
- она ставит score каждому варианту;
- `softmax(z)` даёт вероятности;
- температура меняет confidence, но не argmax.

## 48.6 Training loss

В `kev/train.py` типичный путь — cross-entropy по правильному варианту. Упрощённо:

```python
# kev/train.py (концептуальный фрагмент)
logits = model(enc)                 # pointer logits по options
loss = F.cross_entropy(logits, y)   # y = индекс правильного option

# Дополнительно могут включаться:
# - permutation KL (--perm_kl): logits до/после перестановки options должны быть согласованы
# - anchor KL (--anchor_w): не уходить слишком далеко от frozen base
# - RPS / smoothing / Brier / focal (в отдельных режимах экспериментов)
```

Практическая интерпретация:

- CE/NLL учит правильный класс;
- permutation/anchor регуляризуют поведение;
- calibration позже настраивается temperature на development rows.

## 48.7 Checkpoint: что сохраняется

`kev/checkpoint.py` отвечает за воспроизводимую загрузку. Важная идея: run dir или Hugging Face repo должен содержать всё нужное для той же модели.

Что обычно важно в checkpoint:

- `head.pt` — веса pointer head и metadata (`base`, `revision`, `head_dim`, `temperature`, опции обучения);
- adapter/weights в зависимости от режима (LoRA или full-weight);
- tokenizer/base model reference.

```python
# kev/checkpoint.py (смысловой фрагмент)
# LoadOptions управляет backend/dtype/merge/temperature/rows_per_pass и др.
# Checkpoint.resolve() понимает локальный путь и Hub id[@rev].
# Loader выбирает путь для LoRA vs full-weight checkpoint и не смешивает несовместимые режимы.
```

Это защищает от «загрузил веса, но не тот base/revision/режим».

## 48.8 Serving path

`kev/serve.py` оборачивает модель в FastAPI сервис:

- `POST /v1/systemone` — обычный запрос;
- `POST /v1/systemone/permute` — диагностика permutation;
- `POST /v1/systemone/separate` — row-form debug/diagnostic path;
- `GET /v1/models` — список/метаданные.

Внутри `Server`:

1. запрос валидируется (`SystemOneRequest`);
2. строится record через `api.to_record()`;
3. `encode()` делает токены;
4. выбирается packed/row path (`rows_form`);
5. pointer head возвращает logits;
6. API форматирует probabilities/confidence/answers.

Для производительности есть batching, prefix cache, optional CUDA graphs, fused kernels (когда доступны). Но correctness path должен совпадать с eager/reference.

## 48.8.1 Почему `many()` появился в head

В `PointerHead` есть два метода с одинаковой формулой. Первый, `forward`, считает логиты для одного вопроса: `[d]` и `[K, d]`. Второй, `many`, обслуживает сразу много вопросов в одном проходе: `[Q, d]`, `[sum K, d]` и массив `owner`, который говорит, какой вопрос владеет каждым вариантом. Формула одна и та же, умножается на `scale`, делится на `temperature` в eval.

Разница в том, что `many` не вызывает матричное умножение на каждый вопрос отдельно. Запросы всех вопросов собираются в матрицу и умножаются на матрицу ключей всех вариантов за одну операцию. На CPU это мало помогает, на GPU разница заметна при батче из десятков запросов.

Это правило проходит через весь serving: один запрос с несколькими вопросами, несколько запросов в очереди, все варианты всех вопросов в одном тензоре. Если вы пишете свой путь инференса, повторите это правило. Цикл по вопросам с `forward()` даст правильные числа, но потеряет батчинг.

> **Ловушка.** Самая частая ошибка при доработке `kev/model.py` — поправить `forward()` и забыть `many()`. Формула должна совпадать до последнего множителя. Правильный тест — подать один и тот же вопрос обоими путями и сверить логиты побитово.

## 48.8.2 Что именно кэширует prefix cache

Prefix cache в Kev хранит не весь результат запроса, а скрытое состояние state-части. Когда приходит новый запрос с тем же state, что и предыдущий, state не прогоняется заново: модель берёт готовые ключи, значения и (для гибридов) состояние DeltaNet и считает только ветки вопросов.

Что это даёт и чего не даёт:

- Если state общий, а вопросы разные, кэш экономит самый дорогой проход. Так работают дашборды и пакетная обработка одного документа.
- Если state меняется на один символ, кэш не попадает, и экономии нет. Префикс сравнивается до токена, а не до смысла.
- Размер кэша задаётся `KEV_PREFIX_CACHE`. Слишком большой кэш держит память, слишком маленький даёт промахи.

Для hybrid backbone промах кэша дороже, потому что повторно считать нужно не только attention, но и состояние DeltaNet по всей последовательности. Поэтому в serving есть порог `prefix_min_tokens`: короткие state дешевле прогнать заново, чем хранить в кэше.

## 48.9 Инварианты, которые нельзя ломать

1. **Один encode для train/serve.** Иначе train/serve skew.
2. **`user_tokens()` обязателен для user text.** Иначе delimiter injection.
3. **Branch isolation.** Вопросы не должны видеть друг друга.
4. **Hybrid => row form.** Packed mask не защищает DeltaNet state.
5. **Temperature только в eval/inference по смыслу calibration.** Training использует raw logits.
6. **Checkpoint metadata проверяется.** Base/revision/options должны совпадать ожиданиям.

## 48.10 Мини-карта для чтения кода

Если хотите понять Kev за один вечер, читайте в таком порядке:

1. `kev/api.py` — что такое запрос/ответ.
2. `kev/model.py` (`encode`, `branch_mask_batch`, `rows_form`, `PointerHead`) — как думает модель.
3. `kev/train.py` (`batch_loss`, `main`) — как она учится.
4. `kev/checkpoint.py` — как всё воспроизводимо загружается.
5. `kev/serve.py` — как это становится API.

Пять файлов дают полный путь без чтения исследования: обучение, сохранение, загрузка, инференс. Всё остальное в репозитории — suite builders, эксперименты, раунды — надстраивается над этим путём, но не меняет его.

## Упражнения

1. Найдите в `kev/model.py` место, где branch получает ошибку при переполнении. Почему state ведёт себя иначе?
2. Проследите путь одного Choice-вопроса от `to_record()` до `PointerHead.forward()`.
3. Найдите `rows_form()` и объясните, почему условие включает и hybrid, и слишком длинный packed запрос.
4. Где в checkpoint хранится temperature и почему она не меняет argmax?
5. Какой тест вы бы добавили, если бы меняли mask-логику?

## Источники

- Код Kev (этот репозиторий): `kev/api.py`, `kev/model.py`, `kev/train.py`, `kev/checkpoint.py`, `kev/serve.py`
- Контракт API: `tests/test_api.py`, `README.md`
- История/протокол: `PLAN.md`, `AGENTS.md`, `docs/model-cards/`
