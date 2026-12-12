# Открытые энкодеры: BERT-style модели и полный разбор

После главы про открытость LLM логично задать тот же вопрос про энкодеры. Encoder-only модели (BERT-style) часто используются для retrieval, классификации, reranking, извлечения признаков и как backbone для decision/embedding систем. И здесь действует та же развилка: open-weight и fully open — это не одно и то же.

## 54.1 Что такое encoder-only модель

Encoder-only модель читает вход целиком и строит представления токенов/последовательности. В отличие от decoder-only LLM, она обычно не генерирует текст по одному токену, а использует bidirectional attention.

```diagram
Decoder-only (GPT/Qwen):          Encoder-only (BERT/ModernBERT):
x1 x2 x3 -> predicts next token   x1 x2 x3 <-> x1 x2 x3
causal mask                       bidirectional attention
generation                        representations / classification / embeddings
```

Для decision-задач encoder удобен, когда нужно понять весь state сразу (как в Laya). Для генерации текста он обычно не подходит.

## 54.2 Уровни открытости для энкодеров

| Уровень | Что открыто | Что можно честно заявить |
|---|---|---|
| Open-weight encoder | Веса, config, tokenizer | Можно запускать, анализировать активации, дообучать |
| Fully open encoder | Веса + код обучения + данные/recipe + конфиги + логи | Можно воспроизводить обучение и делать полный разбор |
| Closed/API embedding service | Только API | Можно измерять поведение, но не устройство/обучение |

Для статьи «как устроен и как обучался» нужен fully open encoder.

## 54.3 Практические кандидаты

Ниже ориентиры (лицензии и состав артефактов нужно проверять по конкретному релизу).

| Модель | Тип | Почему интересна | Нюанс |
|---|---|---|---|
| **ModernBERT** (base/large) | Encoder, modern BERT | Современный fully-open ориентир, длинный контекст, удобен для разбора | Проверить лицензию/артефакты релиза |
| **EuroBERT** | Encoder | Заявлен как fully open multilingual encoder | Проверить data/code/license по карточке |
| **Nomic Embed v1.5** | Embedding encoder | Хорош для contrastive/embedding pipeline | Embedding-модель, не MLM-классика |
| **BERT base** | Encoder | Классика, огромная литература по probing/interpretability | Данные обучения не полностью воспроизводимы |
| **RoBERTa** | Encoder | Сильный baseline | Не fully open по данным |
| **DeBERTa / DistilBERT / E5 / BGE** | Encoder/embedding | Полезные open-weight baselines | Обычно не полный training recipe/data stack |

Практическая рекомендация:

- **основной fully open разбор** — ModernBERT;
- **классический interpretability baseline** — BERT-base;
- **embedding/contrastive кейс** — Nomic Embed.

## 54.4 Что смотреть в encoder-модели

Мини-чеклист:

- `LICENSE`;
- `config.json`;
- `tokenizer.json` / vocab;
- веса модели;
- код обучения / recipe;
- состав данных, фильтры, dedup;
- checkpoints и логи;
- eval scripts.

В `config.json` encoder обычно важны:

- `hidden_size`, `num_hidden_layers`, `num_attention_heads`;
- `intermediate_size`;
- `max_position_embeddings`;
- `vocab_size`, tokenizer special tokens;
- тип positional embeddings / attention implementation.

## 54.5 Мини-эксперимент: посмотреть attention/hidden states

Ниже безопасный локальный шаблон (без обучения). Он показывает, как снять hidden states/attention.

```python
from transformers import AutoTokenizer, AutoModel

model_id = "answerdotai/ModernBERT-base"  # замените на нужный open encoder
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModel.from_pretrained(model_id, attn_implementation="eager")
model.eval()

text = "SRE alert: 5xx rate is above 5% after deploy."
inputs = tok(text, return_tensors="pt")

out = model(**inputs, output_hidden_states=True, output_attentions=True)

# hidden_states: tuple(length = layers + 1), each [batch, seq, hidden]
# attentions: tuple(length = layers), each [batch, heads, seq, seq]
last = out.hidden_states[-1]
attn0 = out.attentions[0]

print(last.shape)
print(attn0.shape)
```

Что можно извлечь дальше:

- probing classifier на token/CLS представлениях;
- attention maps по слоям/головам;
- cosine similarity между вариантами/документами;
- анализ сдвига представлений после fine-tune.

## 54.6 Где open encoder полезен в Kev-книге

Энкодеры важны для понимания альтернативы decoder-архитектуре:

- Laya использует encoder-подход (ModernBERT-подобная идея: bidirectional encoding + decision head);
- encoder проще для representation learning и некоторых decision/embedding задач;
- decoder проще совмещать с LLM ecosystem и генеративными расширениями.

Поэтому честное сравнение архитектур должно включать и open encoders.

## Источники

- ModernBERT (Answer.AI / Hugging Face): https://huggingface.co/answerdotai/ModernBERT-base
- BERT: https://huggingface.co/google-bert/bert-base-uncased
- Nomic Embed: https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
- EuroBERT project: https://huggingface.co/EuroBERT
- Model Openness Framework: https://arxiv.org/abs/2403.13784

## Упражнения

1. Классифицируйте BERT, ModernBERT и Nomic Embed по уровню открытости.
2. Какие артефакты нужны, чтобы назвать encoder fully open?
3. Почему attention map из encoder нельзя интерпретировать так же, как causal mask в decoder?
4. Для каких задач encoder удобнее decoder?
5. Какой encoder вы бы выбрали для статьи про interpretability и почему?
