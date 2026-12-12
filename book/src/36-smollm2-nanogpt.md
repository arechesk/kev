# SmolLM2 и nanoGPT: decoder в decision model

В главе 31 мы разобрали общий механизм: decoder даёт hidden states, pointer head читает состояния на границах вариантов, cross-entropy обучает выбор. Теперь сделаем это на двух конкретных decoder-семействах. **SmolLM2** — готовая компактная LLM от Hugging Face, которую можно загрузить одной строкой и дообучить под decision-задачу. **nanoGPT** — минимальная GPT-реализация Карпати, удобная как «прозрачный» decoder: в ней видно каждый блок, и её легко превратить в decision model, не таща за собой тяжёлую инфраструктуру.

Обе модели каузальные. Это значит, что маска и изоляция вариантов работают так же, как в Kev: общий prefix виден всем, вариант видит prefix и свои токены, `decision`-токен видит выбранный контекст. Разница не в математике, а в упаковке: SmolLM2 даёт готовый словарь, веса и экосистему `transformers`; nanoGPT даёт контроль над каждой строкой.

## 36.1 Когда брать маленький decoder

SmolLM2 и nanoGPT полезны в разных ситуациях.

| Модель | Что это | Когда брать | Ограничение |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | готовый decoder LLM | нужен реальный язык, быстрый LoRA/полный fine-tune, мало GPU | качество ниже 4B/9B |
| `HuggingFaceTB/SmolLM2-360M` | тот же семейство, больше | лучший компромисс качества и цены на одной T4/L4 | всё ещё маленький контекст/знания |
| `HuggingFaceTB/SmolLM2-1.7B` | крупный SmolLM2 | нужен сильный маленький decoder без перехода к Qwen-4B | уже заметная память |
| nanoGPT | учебный GPT-код | нужно понять/контролировать каждую деталь, свой датасет, эксперименты | нет предобученного языкового знания |

Практическое правило: если задача на естественном языке и данных немного, начинайте с предобученного SmolLM2. Если вы изучаете механику или у вас узкий синтетический формат, nanoGPT/мини-GPT удобнее как лаборатория.

> **Ловушка.** Маленькая модель может уверенно ошибаться. SmolLM2-135M после обучения на 2 000 примеров легко показывает 90% accuracy на чистом синтетическом тесте и 55% на реальных формулировках. Держите отдельный development-набор с «грязными» примерами.

## 36.2 Общая схема: decoder -> pointer head

Независимо от базы, обвязка одна:

```diagram
state + question + options
          |
      tokenizer / encode
          |
      decoder forward
          |
  hidden states [B, L, H]
      |             |
 option </opt>    <decide>
      |             |
   [B, K, H]      [B, H]
          \       /
         PointerHead
              |
          logits [B, K]
```

Код головы можно взять почти без изменений из главы 31:

```python
import torch
from torch import nn


class PointerHead(nn.Module):
    def __init__(self, hidden: int, proj: int = 256):
        super().__init__()
        self.q = nn.Linear(hidden, proj)
        self.k = nn.Linear(hidden, proj)

    def forward(self, h: torch.Tensor, option_pos: torch.Tensor, decide_pos: torch.Tensor):
        # h: [B, L, H], option_pos: [B, K], decide_pos: [B]
        b = torch.arange(h.size(0), device=h.device)
        opt = h[b[:, None], option_pos]      # [B, K, H]
        dec = h[b, decide_pos]                # [B, H]
        logits = (self.q(dec)[:, None, :] * self.k(opt)).sum(-1) / (self.q.out_features ** 0.5)
        return logits
```

Этот же контракт используется в Kev (`kev/model.py`): `PointerHead` проецирует состояние решения и состояния опций в общее пространство и считает скалярное произведение.

## 36.3 SmolLM2: готовый decoder из Hugging Face

SmolLM2 — обычная causal LM. Для decision-модели нам не нужен метод `generate`; нужен прямой проход модели и `last_hidden_state`.

### Загрузка

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)
model.config.output_hidden_states = False  # нам нужен только last_hidden_state
```

Для обучения на T4 обычно достаточно `135M` или `360M` в bf16/fp16. Если память tight, включайте gradient checkpointing и маленький batch.

### Рендеринг decision-записи

SmolLM2 не знает про `<opt>`/`<decide>` как про специальные decision-токены, поэтому есть два пути.

**Путь A (быстрый).** Использовать обычные текстовые маркеры и следить, чтобы они не встречались в данных.

```python
OPT = "\n<opt>\n"
DECIDE = "\n<decide>\n"

def render(state: str, question: str, options: dict[str, str]) -> tuple[str, list[int], int]:
    text = f"STATE:\n{state}\nQUESTION:\n{question}\nOPTIONS:\n"
    # offsets считаем по токенам после токенизации частей
    # (в production лучше считать через tokenizer offsets)
    return text, [], 0
```

**Путь B (правильный для обучения).** Добавить специальные токены и resize embeddings. Это ближе к Kev, но Kev избегает resize, переиспользуя существующие токены базы. Для SmolLM2 проще явно добавить токены:

```python
special = {"additional_special_tokens": ["<opt>", "<decide>"]}
added = tok.add_special_tokens(special)
model.resize_token_embeddings(len(tok))
```

После `resize_token_embeddings` новые эмбеддинги инициализированы случайно, поэтому их нужно обучить (хотя бы вместе с head/LoRA).

### Сборка packed input

```python
def build_example(tok, state: str, options: dict[str, str], answer: str, max_len: int = 512):
    state_ids = tok(f"STATE:\n{state}\nOPTIONS:\n", add_special_tokens=True)["input_ids"]
    ids = list(state_ids)
    seg = [0] * len(ids)
    option_pos = []

    for i, (key, desc) in enumerate(options.items(), start=1):
        chunk = tok(f"{key}: {desc}<opt>\n", add_special_tokens=False)["input_ids"]
        ids.extend(chunk)
        seg.extend([i] * len(chunk))
        # позиция последнего токена маркера <opt> внутри этого chunk
        opt_id = tok.convert_tokens_to_ids("<opt>")
        # ищем справа налево на всякий случай
        pos = len(ids) - 1 - chunk[::-1].index(opt_id)
        option_pos.append(pos)

    decide = tok("<decide>", add_special_tokens=False)["input_ids"]
    ids.extend(decide)
    seg.extend([len(options) + 1] * len(decide))
    decide_pos = len(ids) - 1

    ids = ids[:max_len]
    seg = seg[:max_len]
    attn = [1] * len(ids)
    option_pos = [p for p in option_pos if p < len(ids)]
    label = list(options).index(answer)
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "segment_ids": seg,
        "option_pos": option_pos,
        "decide_pos": decide_pos,
        "label": label,
    }
```

Этот код намеренно компактный. Для production-версии добавьте: проверку, что все `option_pos` нашлись; паддинг; отсечение слишком длинного state; защиту от отсутствия `<opt>` в токенизации.

### Forward и loss

```python
def forward(model, head, batch):
    out = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        return_dict=True,
    )
    h = out.last_hidden_state  # [B, L, H]
    logits = head(h, batch["option_pos"], batch["decide_pos"])  # [B, K]
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    return loss, logits
```

Обратите внимание: вызывается `model.model(...)`, а не `model(...)`. У causal LM верхний wrapper обычно возвращает logits по словарю; нам нужны hidden states backbone. Для SmolLM2 это работает так же, как для Llama-подобных моделей.

### LoRA вместо полного обучения

Для `135M` можно обучать всё целиком. Для `360M/1.7B` на одной T4 практичнее LoRA:

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="FEATURE_EXTRACTION",
)
model = get_peft_model(model, config)
```

`task_type` здесь не `CAUSAL_LM`: мы не учим генерацию следующего токена. В Kev используется своя обвязка поверх PEFT/модели; идея та же — обучать маленькие адаптеры и pointer head.

## 36.4 nanoGPT: прозрачный decoder

nanoGPT полезен не как «ещё одна сильная модель», а как минимальный decoder, который можно прочитать целиком. Оригинальная идея Карпати — маленький GPT на одном файле. Для decision-модели нам нужна та же механика: causal self-attention, блоки Transformer, hidden states.

Ниже — минимальный GPT-блок в стиле nanoGPT. Он не зависит от внешнего кода и показывает, что именно нужно decision-голове.

```python
import math
import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        h = self.n_head
        q = q.view(B, T, h, C // h).transpose(1, 2)
        k = k.view(B, T, h, C // h).transpose(1, 2)
        v = v.view(B, T, h, C // h).transpose(1, 2)
        # attn_mask: [B, 1, T, T] with True where allowed
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.ln1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class NanoDecisionGPT(nn.Module):
    def __init__(self, vocab: int, n_embd: int = 256, n_head: int = 4, n_layer: int = 4, n_positions: int = 512):
        super().__init__()
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(n_positions, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = PointerHead(n_embd, proj=128)

    def forward(self, input_ids, attn_mask, option_pos, decide_pos):
        B, T = input_ids.shape
        x = self.tok(input_ids) + self.pos(torch.arange(T, device=input_ids.device))
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        x = self.ln(x)
        return self.head(x, option_pos, decide_pos)
```

Это и есть «decision model из nanoGPT»: мы сохранили GPT backbone, но убрали LM-head (`vocab` logits на каждый токен) и поставили pointer head на границы вариантов.

### Какая маска нужна nanoGPT

Если у вас один вопрос и варианты идут одной последовательностью после state, достаточно обычной causal mask. Если вариантов/вопросов несколько и их нельзя смешивать, используйте block-causal mask из главы 31:

```python
def block_causal_mask(seg: torch.Tensor) -> torch.Tensor:
    # seg: [B, T], 0=prefix, 1..K=option branches, K+1=decision
    B, T = seg.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=seg.device))
    allow = (seg[:, :, None] == 0) | (seg[:, :, None] == seg[:, None, :])
    # decision может смотреть на prefix и option branches; запрещаем option->option cross-talk
    # при необходимости уточните правило под вашу раскладку
    mask = causal[None, :, :] & allow
    return mask[:, None, :, :]
```

Для учебной версии допустимо начать с чисто causal mask и одним вопросом на запись. Когда переходите к нескольким вопросам в одном запросе, block mask становится обязательной.

## 36.5 Обучение на GPU

На доступной Tesla T4 можно прогнать реальный smoke-тест SmolLM2-135M. Смысл не в качестве, а в проверке цикла.

```bash
python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = 'HuggingFaceTB/SmolLM2-135M-Instruct'
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model.to(device)
batch = tok(['STATE: refund requested\nOPTIONS:\n billing<opt>\n shipping<opt>\n<decide>'], return_tensors='pt').to(device)
with torch.no_grad():
    h = model.model(**batch).last_hidden_state
print(device, h.shape)
PY
```

Что проверить по выводу:

- `device` — `cuda`, если вы хотите реальный GPU-прогон;
- `h.shape` — `[1, L, H]`, где `H` совпадает с hidden size модели;
- память не растёт от повторных запусков.

Для nanoGPT smoke-тест ещё проще: он запускается на CPU и на GPU одинаково, только тензоры нужно перенести на `cuda`.

## 36.6 От учебной модели к Kev-пайплайну

Переход от SmolLM2/nanoGPT к Kev — это не смена идеи, а усиление дисциплины.

| Учебный шаг | В Kev |
|---|---|
| текстовые маркеры или добавленные токены | существующие специальные токены Qwen, без resize embeddings |
| ручная сборка batch | `api.to_record()`, `model.encode()`, `batch_records()` |
| обычная causal mask | packed block-causal mask или row-form |
| своя training loop | `python -m kev.train` с resume, provenance, fixed eval |
| logits в ноутбуке | `/v1/systemone` ответ с `noul/choice/score` |

Если вы хотите довести SmolLM2 до рабочего сервиса, самый короткий путь — не изобретать собственный формат, а привести данные к `state/questions/label` и обучать через `kev.train`, выбрав `--base HuggingFaceTB/SmolLM2-135M-Instruct` (или другой совместимый causal base). Так вы получите чекпоинт, температуру, benchmark и HTTP API бесплатно.

## 36.7 Частые ошибки

**Ошибка 1: читают logits словаря вместо hidden states.** Для decision head нужен `last_hidden_state`, а не распределение по токенам.

**Ошибка 2: теряют позицию `<opt>`.** Если маркер токенизировался в несколько токенов, берите позицию последнего токена маркера. Лучше проверять это assert-ом.

**Ошибка 3: учат только head и ждут языкового чуда.** На маленьком синтетическом наборе это может работать. На реальном языке обычно нужен хотя бы LoRA на backbone.

**Ошибка 4: смешивают training/serving рендер.** Один шаблон текста при обучении и другой при инференсе дают тихое падение качества.

**Ошибка 5: сравнивают SmolLM2-135M с Kev-9B по accuracy без контекста.** Это разные классы моделей. Сравнивайте по задаче, latency, памяти и стоимости.

## Упражнения

1. Загрузите `HuggingFaceTB/SmolLM2-135M-Instruct` и выведите `hidden_size`, число слоёв и размер словаря. Сколько параметров у pointer head при `proj=256`?
2. Добавьте `<opt>` и `<decide>` как special tokens и проверьте, что их ID стабильны до и после токенизации примера.
3. Возьмите `NanoDecisionGPT` из главы и обучите его на синтетике из главы 24. Сравните loss с моделью, у которой нет позиционных эмбеддингей.
4. Обучите SmolLM2-135M дважды: только head и head+LoRA. Сравните accuracy и время эпохи на T4.
5. Сломайте пример намеренно: удалите sanitize/проверку маркеров и вставьте `<opt>` в user text. Как изменится `option_pos`?
6. Измерьте latency одного запроса для SmolLM2-135M и SmolLM2-360M на CPU и на GPU. Запишите batch size, dtype и длину входа.
7. Переведите одну свою задачу из JSONL в формат Kev и прогоните `uv run python -m kev.train --help`, чтобы сопоставить флаги с тем, что вы делали вручную.
