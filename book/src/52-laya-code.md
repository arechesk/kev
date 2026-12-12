# Laya: устройство кода, fast path и интеграция

Эта глава разбирает, как Laya реализована в коде (`nandhakishorm/laya`, ревизия `a3f64e7`, clone `/tmp/laya`). Фокус — на том, что делает Laya decision-моделью: как рендерятся варианты, как строится последовательность, как читаются marker-логиты и как fast path ускоряет инференс.

## 52.1 Карта кода

```tree
laya/
  common.py      # render_options, build_sequence, build_head, DecisionModel, calibration helpers
  fast.py        # быстрый/компилированный путь инференса, marker gather, batched scoring
  agent.py       # агентный слой поверх decision API
  backends/      # backend adapters
  integrations/  # интеграции (MCP и др.)
```

Для понимания архитектуры достаточно `common.py` + `fast.py`.

## 52.2 `render_options()`: варианты становятся текстом

В `laya/common.py` варианты нормализуются в список строк в порядке labels.

```python
# /tmp/laya/laya/common.py (фрагмент, с комментариями)
def render_options(q: Dict) -> List[str]:
    """Render option texts in label-index order. Noul semantic order is always [false, true]."""
    t, crit = q["t"], q.get("crit")

    # labels можно кастомизовать только для noul.
    if t != "noul" and "labels" in q:
        raise ValueError("labels is only supported for noul questions")

    if t == "choice":
        # None/"" = нет описания; 0/False — валидные значения критерия.
        # label всегда приводится к str, чтобы дальше не ломать .replace() в build_sequence.
        return [str(k) if v is None or v == "" else "%s: %s" % (k, render_criterion(v))
                for k, v in crit.items()]

    if t == "score":
        # score оставляет канонический порядок уровней.
        return ["level %d: %s" % (i, render_criterion(c)) for i, c in enumerate(crit)]

    # noul: всегда семантический порядок [false, true].
    crit = crit or {}
    false_label, true_label = _resolve_noul_labels(q.get("labels"))
    false_crit, true_crit = crit.get("false"), crit.get("true")
    return [
        false_label + ": " + (render_criterion(false_crit) if false_crit not in (None, "") else "no, the statement does not hold"),
        true_label + ": " + (render_criterion(true_crit) if true_crit not in (None, "") else "yes, the statement holds"),
    ]
```

Почему это важно:

- `choice`/`score`/`noul` имеют разные семантики;
- порядок `noul` фиксирован как `[false, true]`;
- функция защищает от странных типов (`int` labels, structured criteria).

## 52.3 `build_sequence()` и `build_head()`: где появляется `[MASK]`

`build_head()` собирает «вопросную» часть, `build_sequence()` добавляет state.

```python
# Смысловой фрагмент (по common.py)
# head: [CLS] <type> question: ... [SEP] [MASK] opt1 [MASK] opt2 ... [SEP]
# seq:  head + state_tokens + [SEP]

ids, markers, stats = build_head(tok, q, head_max_len, option_order=option_order)
head_len = len(ids)
room = max(0, max_len - len(ids) - 1)  # сколько токенов осталось под state
# state обрезается по оставшемуся бюджету (слева или справа)
ids = ids + st + [tok.sep_token_id]
```

`markers` — индексы `[MASK]` токенов, по одному на option. Именно они потом используются как точки чтения logits.

Важно и то, что `build_sequence()` возвращает статистику truncation: можно узнать, сколько state токенов было отброшено. Это полезно для дебага «модель не увидела конец документа».

## 52.4 `DecisionModel.forward()`: от hidden states к logits

В `common.py` (упрощённо) forward делает следующее:

```python
# Упрощённый путь DecisionModel.forward (common.py)
outputs = self.encoder(input_ids=..., attention_mask=..., ...)
hidden = outputs.last_hidden_state          # [B, L, H]

# Берём hidden state в позициях [MASK] маркеров для каждого option.
marker_h = hidden.gather(...)                # [B, Q*O, H] или аналогичный layout

# Scorer превращает marker representation в логит варианта.
logits = self.scorer(marker_h).squeeze(-1)   # [B, Q, O] / [N_options]

# Отдельная head может давать act/confidence сигнал.
act = self.act_head(pooled_or_marker_rep)
```

Главная идея: ответ — это score option markers, а не генерация текста.

## 52.5 Fast path (`fast.py`)

`fast.py` содержит более быстрый путь исполнения для инференса. Типичные задачи fast path:

- переиспользовать подготовленные token/layout структуры;
- минимизировать Python overhead;
- батчить запросы;
- быстро собирать marker logits.

Концептуально:

```diagram
build_sequence/build_head
      |
      v
fast batch tensors (ids, attn, marker positions/layout)
      |
      v
encoder forward (compiled/optimized path where available)
      |
      v
gather marker hidden states -> scorer -> logits
```

Это не меняет математику решения, но меняет latency/throughput.

## 52.6 Как читать кодовую базу Laya

| Путь | Что смотреть |
|---|---|
| `laya/common.py` | Контракт типов, render/build sequence, model heads |
| `laya/fast.py` | Инференс-производительность, batching, marker gather |
| `laya/agent.py` | Как decision model используется как компонент агента |
| `laya/backends/` | Подключение разных runtime/backend |
| `laya/integrations/` | MCP/внешние интеграции |

Если цель — понять «почему это decision model», начните с `common.py`. Если цель — «почему это быстро/как деплоить», потом `fast.py` и backends.

## 52.7 Сравнение с Kev по механике

| Механика | Laya | Kev |
|---|---|---|
| Где лежит контекст | Один encoder input (question+options+state) | Prefix state + question branches |
| Как выбирается ответ | Score marker tokens (`[MASK]`) | Score option boundary tokens относительно `<decide>` |
| Изоляция вопросов | Обычно отдельные задачи/последовательности | Внутри одного request через mask/rows |
| Тип backbone | Encoder, bidirectional | Decoder LM, causal + block-causal control |
| Сложность multi-question | Проще решать отдельными вызовами | Встроена в контракт/маску |
| Fast path | `laya/fast.py` | `serve.py`, CUDA graphs, MLX path, batching |

## 52.8 Практический вывод

Laya полезно изучать рядом с Kev, потому что она показывает другой минимальный дизайн decision-модели:

- не нужен causal generation;
- не нужен pointer-over-decoder в Kev-форме;
- достаточно encoder + markers + scorer.

Но когда нужен строгий multi-question контракт в одном запросе и decoder-backbone совместимость, Kev-архитектура естественнее.

## Источник

- Репозиторий: `https://github.com/nandhakishorm/laya`
- Ревизия: `a3f64e7` (локальный clone: `/tmp/laya`)
- Файлы: `laya/common.py`, `laya/fast.py`, `README.md`

## Источники

- Laya repository: https://github.com/nandhakishorm/laya
- Разобранная ревизия: `a3f64e7` (локальный clone `/tmp/laya`)
- Локальные файлы: `laya/common.py`, `laya/fast.py`, `laya/agent.py`, `README.md`
