# Laya: архитектура encoder decision model

Laya — это decision model из репозитория `nandhakishorm/laya` (ревизия `a3f64e7`, клонированная в `/tmp/laya`). В отличие от Kev и Tev, Laya строится не на causal decoder, а на encoder-подходе: ModernBERT + лёгкая decision head. Вопросы имеют типы (`choice`, `score`, `noul`), а варианты представлены маркерами `[MASK]` внутри одной последовательности.

Эта глава объясняет архитектуру и контракт Laya. Следующая — код, fast path и интеграцию.

## 51.1 Задача Laya

Laya решает ту же базовую задачу decision API:

```diagram
state + typed question + options  ->  answer (+ confidence/score)
```

Но внутренний механизм другой:

- encoder читает весь вход двунаправленно (bidirectional self-attention);
- каждый вариант получает свой marker token (`[MASK]`);
- scorer читает hidden state marker'ов и превращает их в logits.

Это ближе к «классификации по маркерам» внутри одного encode pass, чем к causal generation.

## 51.2 Типы вопросов

В `laya/common.py` типы вопросов заданы явно:

```python
QTYPES = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES = {v: k for k, v in QTYPES.items()}
```

Смысл типов:

| Тип | Что выбирается | Как интерпретируется |
|---|---|---|
| `choice` | Один вариант из списка | Категориальный выбор |
| `score` | Уровень по шкале | Упорядоченные уровни |
| `noul` | Нет/да (`false/true`) | Бинарное утверждение/none-of-the-above стиль |

Это близко к System One-типам в Kev (`choice/score/noul`), но реализация и encoding другие.

## 51.3 Как выглядит последовательность

Laya строит одну последовательность:

```diagram
[CLS] <qtype> question: ... [SEP] [MASK] opt1 [MASK] opt2 ... [SEP] state [SEP]
```

Идея:

- instruction/question идёт в начале;
- для каждого option вставляется `[MASK]` — это позиция, из которой потом читают score;
- state добавляется после вариантов.

ASCII-схема:

```diagram
tokens:   [CLS]  type question ... [SEP] [MASK] option A ... [MASK] option B ... [SEP] state ... [SEP]
roles:     cls    instruction              marker  option span  marker option span        context
readout:                                  ^                  ^
                                          scorer reads here  scorer reads here
```

Это удобно для encoder: bidirectional attention может смотреть и на state, и на вопрос, и на варианты.

## 51.4 Роль `[MASK]` маркеров

В BERT-подобных моделях `[MASK]` исторически использовался для MLM. В Laya он переиспользуется как «слот ответа» для варианта.

Почему это работает:

- marker находится рядом с текстом варианта;
- encoder даёт marker'у контекстное hidden state;
- decision head читает hidden state marker'а, а не текстовый decode.

То есть `[MASK]` здесь — не «пропущенное слово», а «позиция для scoring».

## 51.5 Архитектура модели

Упрощённо:

```diagram
input_ids / attention / layout
        |
        v
ModernBERT encoder (bidirectional)
        |
        v
hidden states for all tokens
        |
        +--> gather marker positions -> scorer -> logits per option
        |
        +--> pooled/cls/act head (в зависимости от реализации) -> act/confidence
```

Главные компоненты (см. `common.py`):

- `build_sequence()` / `render_options()` — превращают вопрос в токены и marker positions;
- encoder backbone — даёт контекстные представления;
- `scorer` — linear head над marker hidden states;
- `act_head` / confidence-related path — вспомогательная оценка действия/уверенности (в fast path используется отдельно).

## 51.6 Сравнение с Kev

| Аспект | Laya | Kev |
|---|---|---|
| Backbone | Encoder (ModernBERT) | Causal LM decoder (Qwen3.5) |
| Attention | Bidirectional внутри окна | Causal / block-causal |
| Представление option | `[MASK]` marker рядом с option text | `</opt>` span + `<decide>` pointer query |
| Несколько вопросов | Обычно отдельные encode/последовательности по задаче | Один request может содержать несколько questions; packed/row form |
| Изоляция вопросов | Естественно разделены по отдельным прогоном/структуре | Явная block-causal mask или row form |
| Позиции | Обычные encoder positions + layout/mask | Явные `pos/seg/opt`, prefix+branches |
| Основной runtime | Python + encoder fast path | Python/serve/MLX/CUDA path |

## 51.7 Когда encoder-подход удобен

Плюсы Laya-подхода:

- простая mental model: один encoder pass, marker logits;
- bidirectional контекст естественен для понимания state;
- хорошая база для CPU/fast path.

Ограничения:

- длинный state + много вариантов упираются в окно encoder;
- multi-question packed контракт не такой, как у Kev;
- architecture-specific оптимизации отличаются от causal LLM serving stack.

## 51.8 Источник

- Репозиторий: `https://github.com/nandhakishorm/laya`
- Ревизия, разобранная в книге: `a3f64e7` (локальный clone: `/tmp/laya`)
- Ключевые файлы: `laya/common.py`, `laya/fast.py`, README

## Что запомнить

- Laya — encoder decision model, а не causal decoder.
- Типы вопросов (`choice/score/noul`) встроены в контракт.
- `[MASK]` используется как marker для чтения score варианта.
- Это архитектурно проще в некоторых местах, но отличается от Kev по mask/branch/multi-question механике.

## Источники

- Laya repository: https://github.com/nandhakishorm/laya
- Разобранная ревизия: `a3f64e7` (локальный clone `/tmp/laya`)
- Локальные файлы: `laya/common.py`, `README.md`
