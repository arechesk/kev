# all-MiniLM и DistilBERT: encoder в decision model

Encoder смотрит на текст двунаправленно: каждый токен может видеть весь вход. Для обычной классификации это удобно — `[CLS]` или pooled embedding сразу становится представлением всего предложения. Для decision-модели это даёт два практических пути. Можно считать каждую пару `state+question` и `option` отдельно (cross-encoder). Можно положить все варианты в одну последовательность, но тогда нужно вручную запретить вариантам смотреть друг на друга.

В этой главе мы соберём оба пути на двух популярных encoder-семействах. **all-MiniLM** (обычно `sentence-transformers/all-MiniLM-L6-v2`) — лёгкий bi-encoder/sentence-embedding backbone: быстрый, маленький, хороший для retrieval-подобного скоринга. **DistilBERT** (`distilbert-base-uncased`) — классический encoder Transformer: удобен как cross-encoder или как backbone для packed decision input.

## 37.1 Что именно дают encoder-модели

| Модель | Типичная роль | Плюс | Минус для decision |
|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | sentence embeddings | очень быстрая, маленькая, хорошо работает на CPU | не trained для попарного сравнения вариантов из коробки |
| `cross-encoder/*` | pair scoring | естественный формат `state+option` | K проходов на K вариантов |
| `distilbert-base-uncased` | encoder backbone | простой, стабильный, есть в `transformers` | нужен дизайн mask/pooling для packed вариантов |

Ключевое отличие от главы 36: decoder сам по себе каузальный. Encoder по умолчанию не каузальный; изоляцию вариантов вы проектируете сами.

## 37.2 Два способа считать варианты

### Путь A: cross-encoder pairs

Самый простой и безопасный способ.

```pseudocode
(state, question, option_1) -> score_1
(state, question, option_2) -> score_2
(state, question, option_3) -> score_3
softmax([score_1, score_2, score_3])
```

Изоляция вариантов бесплатная: они вообще в разных forward pass. Цена — `K` проходов.

### Путь B: packed encoder

Все варианты в одном входе:

```diagram
[CLS] state question [SEP] option_1 [SEP] option_2 [SEP] option_3 [SEP]
```

Один проход дешёвле, но обычный BERT-style attention даст вариантам видеть друг друга. Для decision-скоринга это иногда полезно, а иногда ломает инвариант «вариант оценивается по state, а не по соседнему варианту». Если инвариант важен, добавьте block mask.

## 37.3 all-MiniLM как быстрый scorer

`all-MiniLM-L6-v2` обычно используют так: получить embedding текста и сравнить косинусом. Для decision-задачи это даёт полезный baseline даже без обучения.

### Bi-encoder baseline

```python
from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

state = "Customer was charged twice for the same order."
question = "Which team should handle this ticket?"
options = {
    "billing": "Payments, invoices, refunds",
    "shipping": "Delivery, tracking, lost parcels",
    "access": "Login, password, account access",
}

query = model.encode(f"{question}\n{state}", convert_to_tensor=True, normalize_embeddings=True)
opt_texts = [f"{k}: {v}" for k, v in options.items()]
opt_emb = model.encode(opt_texts, convert_to_tensor=True, normalize_embeddings=True)

scores = util.cos_sim(query, opt_emb)[0]  # [K]
probs = scores.softmax(dim=0)
for (key, _), p in zip(options.items(), probs):
    print(key, float(p))
```

Это не pointer head и не настоящая decision-model в смысле Kev: модель не обучалась читать ваш контракт вопросов. Но это хороший нулевой baseline. Если он уже решает задачу с приемлемым качеством, сложная дообученная модель может быть не нужна.

### Когда bi-encoder слаб

Cosine baseline плохо понимает:

- отрицания и исключения («not eligible», «except weekends»);
- инструкции вопроса, отличные от простого сходства;
- задачи, где правильный вариант не «похож» на state, а выводится из правил;
- `noul`/`score` с тонкой семантикой.

В этих случаях переходите к cross-encoder или обучаемой голове.

## 37.4 DistilBERT как cross-encoder

Cross-encoder получает пару текстов и возвращает score. Это естественно ложится на `choice`.

```python
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

model_id = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(model_id)
enc = AutoModel.from_pretrained(model_id)


class PairScorer(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.score = nn.Linear(h, 1)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]      # [N, H]
        return self.score(cls).squeeze(-1)      # [N]


scorer = PairScorer(enc)
```

### Формирование пар

```python
def build_pairs(state, question, options):
    left = f"Question: {question}\nState: {state}"
    rights = [f"Option {k}: {v}" for k, v in options.items()]
    batch = tok([left] * len(rights), rights, padding=True, truncation=True,
                max_length=256, return_tensors="pt")
    return batch, list(options.keys())

state = "I was charged twice for my order."
question = "Which team should handle this ticket?"
options = {"billing": "Payments and refunds", "shipping": "Delivery", "access": "Login"}

batch, keys = build_pairs(state, question, options)
logits = scorer(batch["input_ids"], batch["attention_mask"])   # [K]
probs = logits.softmax(dim=0)
print(dict(zip(keys, probs.detach().tolist())))
```

Здесь `N=K` пар для одного примера. Для батча из `B` примеров удобно собирать `B*K` пар и потом делать `view(B, K)`.

### Обучение

```python
# logits: [B, K], labels: [B]
loss = torch.nn.functional.cross_entropy(logits, labels)
loss.backward()
```

Это самый понятный encoder-путь. Его легко отлаживать: можно распечатать пару, посмотреть токенизацию, проверить, что label указывает на нужную option.

> **Практика.** На первом encoder-проекте начинайте с cross-encoder pair scoring. Packed-режим добавляйте только когда измерите, что `K` проходов действительно дорогие.

## 37.5 DistilBERT как packed decision model

Packed режим ближе к Kev: один проход, несколько option states.

### Сборка входа

```python
def build_packed(tok, state, question, options):
    ids = tok("[CLS] " + state + " [SEP] " + question, add_special_tokens=False)["input_ids"]
    seg = [0] * len(ids)
    option_spans = []
    for i, (k, v) in enumerate(options.items(), start=1):
        chunk = tok(f" {k}: {v} [SEP]", add_special_tokens=False)["input_ids"]
        start = len(ids)
        ids.extend(chunk)
        end = len(ids) - 1
        seg.extend([i] * len(chunk))
        option_spans.append((start, end))
    return ids, seg, option_spans
```

Для DistilBERT можно использовать `[CLS]` как decision token или добавить отдельный `<decide>` token. Если добавляете токен — не забудьте `resize_token_embeddings`.

### Block mask

Нужна маска `[B, 1, L, L]`/`[B, L, L]`, где option-блок видит prefix и себя, но не другие option-блоки.

```python
import torch


def option_block_mask(seg_ids: list[int]) -> torch.Tensor:
    seg = torch.tensor(seg_ids)
    same = seg[:, None] == seg[None, :]
    prefix = (seg[:, None] == 0) | (seg[None, :] == 0)
    allow = same | prefix
    return allow
```

Эту булеву маску нужно привести к формату attention mask вашей модели. В HF BERT-подобных моделях обычно ожидается additive mask или 0/1 mask в зависимости от реализации; safest path — проверить форму и тип в документации конкретной модели.

### Pooling option state

```python
def pool_options(hidden, option_spans):
    # hidden: [L, H]
    pooled = []
    for start, end in option_spans:
        pooled.append(hidden[start:end + 1].mean(dim=0))
    return torch.stack(pooled)  # [K, H]
```

После этого можно использовать тот же `PointerHead`: decision state = `[CLS]` или pooled prefix, option states = pooled spans.

## 37.6 all-MiniLM vs DistilBERT

| Критерий | all-MiniLM-L6-v2 | DistilBERT-base |
|---|---|---|
| Размер | ~22M параметров | ~66M параметров |
| Обычный режим | embeddings / bi-encoder | token-level encoder / cross-encoder |
| Скорость | очень высокая | высокая |
| Качество на similarity | хорошее | зависит от обучения |
| Качество на rule-based decision | ограничено без дообучения | лучше как обучаемый scorer |
| Удобство для packed mask | ниже | выше |
| Контекст | обычно 256 токенов | 512 токенов |

Практический вывод простой. Для retrieval-like задач («какой вариант ближе к запросу») all-MiniLM часто хватает. Для настоящего decision-контракта с инструкцией, исключениями и калибровкой DistilBERT cross-encoder обычно понятнее и надёжнее.

## 37.7 Обучение на CPU/GPU

Мини-эксперимент можно сделать локально. На CPU DistilBERT-base обучается медленно, но для маленького датасета (1–5 тысяч пар) терпимо. На T4 всё заметно бодрее.

Контрольный прогон перед обучением:

```bash
python - <<'PY'
from transformers import AutoTokenizer, AutoModel
import torch
tok = AutoTokenizer.from_pretrained('distilbert-base-uncased')
model = AutoModel.from_pretrained('distilbert-base-uncased')
batch = tok('refund requested', 'billing: payments and refunds', return_tensors='pt')
with torch.no_grad():
    out = model(**batch).last_hidden_state
print(out.shape)
PY
```

Если нужен all-MiniLM:

```bash
python - <<'PY'
from sentence_transformers import SentenceTransformer
m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb = m.encode(['refund requested', 'billing issue'], normalize_embeddings=True)
print(emb.shape)
PY
```

## 37.8 Частые ошибки

**Ошибка 1: забыли про cross-option leakage.** Packed encoder без mask видит все варианты сразу. Это может быть нормально для ranking, но не для изолированного decision.

**Ошибка 2: путают bi-encoder и cross-encoder.** Bi-encoder кодирует тексты отдельно; cross-encoder смотрит на пару вместе. Для тонких правил cross-encoder обычно сильнее.

**Ошибка 3: используют cosine score как калиброванную вероятность.** Softmax от cosine — не то же самое, что откалиброванная вероятность правильного решения. Калибруйте.

**Ошибка 4: слишком длинный state для 256/512 токенов.** Encoder-окна короткие. Режьте state или выносите факты в начало.

**Ошибка 5: сравнивают с Kev не на том же контракте.** DistilBERT pair scorer может быть отличным классификатором, но пока он не принимает System One JSON и не отдаёт `noul/choice/score`, это ещё не совместимый сервис.

## Упражнения

1. Посчитайте cosine baseline на all-MiniLM для 10 своих тикетов. Где он ошибается: по смыслу или по формулировке?
2. Обучите DistilBERT cross-encoder на маленьком CSV с колонками `state`, `question`, `option_text`, `label`.
3. Сравните cross-encoder и bi-encoder: accuracy, latency на один пример с 5 вариантами, latency с 50 вариантами.
4. Реализуйте packed DistilBERT и проверьте, меняется ли ответ при перестановке вариантов без mask и с mask.
5. Для `noul`-задачи сравните два варианта: один бинарный head и два варианта `true/false` как choice. Что удобнее калибровать?
6. Замерьте длину токенов у своих state. Какая доля обрезается при `max_length=256`?
7. Оберните свой scorer в HTTP endpoint с форматом, близким к `/v1/systemone`. Какие поля вам пришлось добавить?
