# Рекуррентные сети, linear attention и DeltaNet

Когда в главе 5 и 10 мы говорили, что hybrid backbone Qwen3.5 ломает packed block-causal mask, это звучало как инженерная деталь. На самом деле это следствие архитектуры. Чтобы понять, почему Kev переключается в row form, нужно увидеть разницу между обычным attention, RNN-подобным состоянием и linear attention / DeltaNet.

Эта глава даёт интуицию, достаточную для чтения кода и архитектурных решений Kev/Qwen. Это не полный курс по sequence models.

## 47.1 Обычный attention: смотреть на весь контекст

В self-attention каждый токен строит query $q_t$, а память представлена ключами и значениями всех предыдущих токенов $k_i, v_i$.

:::formula Scaled dot-product attention
\\mathrm{Attn}(q_t, K, V) = \\sum_{i \\le t} \\alpha_{ti} v_i, \\qquad
\\alpha_{ti} = \\mathrm{softmax}_i\\!\\left(\\frac{q_t k_i^T}{\\sqrt{d}}\\right)
Note:
Символы: $q_t$ — запрос текущего токена, $k_i,v_i$ — ключ/значение токена $i$, $\\alpha_{ti}$ — вес внимания.
Чтение: токен $t$ смотрит на прошлые токены и берёт взвешенную сумму значений.
Свойство: можно точно запретить/разрешить связи маской (например block-causal mask).
Цена: память и/или вычисления растут с длиной контекста.
:::

Для decision-модели это удобно: можно собрать packed запись и маской сказать «q2 не видит q1».

## 47.2 RNN: состояние вместо истории

Классическая RNN хранит не все прошлые токены, а сжатое состояние $h_t$:

:::formula Рекуррентное состояние
\begin{aligned}
h_0 &= 0 \\
h_t &= f(h_{t-1}, x_t) \\
y_t &= g(h_t)
\end{aligned}
:::

Плюс: на каждый новый токен нужна фиксированная по размеру память состояния.
Минус: всё прошлое сжато в один вектор/матрицу состояния, модель может забывать детали.

LSTM/GRU улучшают это gates (воротами), но принцип тот же: есть переносимое состояние, которое обновляется по шагам.

```diagram
RNN/LSTM/GRU:            Attention:
x1 -> h1                 x1 x2 x3 x4
x2 -> h2                 \  \  |  /
x3 -> h3                  \  \ | /
x4 -> h4                   -> attention weights -> output
```

## 47.3 Linear attention: попытка получить лучшее из двух миров

Linear attention переписывает attention так, чтобы не хранить все пары токен-к-токену, а накапливать состояние. Интуитивно:

- обычный attention: «для каждого запроса пересмотри всю историю»;
- linear/recurrent attention: «обнови состояние истории и отвечай из него».

Упрощённая форма (без деталей нормализации/ядер):

:::formula DeltaNet update
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)\,v_t^{\top} \\
\mathrm{out}_t &= S_t\,\phi(q_t)
\end{aligned}
:::

Здесь $S_t$ — матрица состояния. Это даёт O(1) память на токен по длине контекста (состояние фиксированного размера), но точность доступа к произвольному старому факту может быть хуже, чем у полного attention.

## 47.4 Delta rule и DeltaNet

DeltaNet (и его gated-варианты) можно понимать как RNN/linear-attention слой с правилом обновления состояния «исправь то, что уже хранится».

Интуиция delta rule:

состояние <- состояние + поправка на ошибку прогноза по текущему key/value

То есть слой не просто добавляет новую информацию, а пытается переписать часть состояния более аккуратно. Gated DeltaNet добавляет gates (сколько забыть/обновить), что делает обновление управляемым.

По материалам о Qwen3.5 (официальная карточка/README и обзоры архитектуры, включая разборы на Habr), семейство Qwen3.5 использует гибрид **Gated DeltaNet + Gated Attention**: обычно 3 линейных/DeltaNet слоя на 1 полный attention слой (соотношение 3:1), с GQA и RoPE на attention-слоях. Это снижает стоимость длинного контекста и KV cache.

Практический смысл для Kev:

| Архитектурный блок | Как читает контекст | Что легко контролировать маской |
|---|---|---|
| Full attention | Явно обращается к прошлым токенам | Можно запретить конкретные key positions |
| Gated DeltaNet / linear attention | Обновляет внутреннее состояние по последовательности | Маской attention нельзя «стереть» уже попавшее в state |

## 47.5 Почему hybrid ломает packed block-causal mask

Packed запись Kev содержит несколько вопросов:

```diagram
[state] [q1 ...] [q2 ...]
```

Для full attention мы можем замаскировать `q2 -> q1`. Но recurrent/DeltaNet слой всё равно пройдёт по токенам в порядке последовательности и обновит своё состояние, когда увидит `q1`. К моменту `q2` это состояние уже изменено.

Поэтому packed mask «честная» только там, где чтение контекста реально контролируется attention mask. Для hybrid Qwen3.5 Kev выбирает row form:

```diagram
row 1: [state] [q1]
row 2: [state] [q2]
```

Q2 физически не проходит через q1. Цена — повторный прогон state.

В коде Kev это решение явное:

```python
def rows_form(self, encs):
    # Hybrid backbone (Gated DeltaNet) не может честно выполнить packed block-causal mask.
    # Тогда каждый вопрос прогоняется отдельной causal row: state + question branch.
    return self.hybrid or max((len(e["ids"]) for e in encs), default=0) > SERVE_MAX_PACKED
```

## 47.6 Trade-off: скорость/контекст vs изоляция

| Форма | Плюс | Минус | Когда Kev использует |
|---|---|---|---|
| Packed + block-causal mask | Один проход по state для всех вопросов | Требует attention-only семантику маски | Attention-only backbone, короткий packed запрос |
| Row form (`state+q`) | Корректная изоляция для hybrid/DeltaNet | State считается повторно | Hybrid backbone (Qwen3.5), длинные запросы |
| Prefix cache + rows | Меньше повторов по state | Сложнее serving-код | Serving runtime, когда backend это поддерживает |

Для длинных состояний повтор state дорог, поэтому в serving есть prefix cache. Но корректность важнее микро-оптимизации: если архитектура не умеет честно маскировать ветки, packed путь нельзя использовать.

## 47.7 Как читать архитектуру Qwen3.5 в документации

Когда будете читать карточку модели/конфиг Qwen3.5, ищите поля:

- `layer_types` / наличие `linear_attention` — признак hybrid;
- соотношение full attention к linear attention (часто 1:3);
- `max_position_embeddings` / RoPE параметры;
- размерности attention heads (`num_attention_heads`, `num_key_value_heads`, `head_dim`);
- текстовая/мультимодальная конфигурация (`text_config`, `vision_config`).

Для Kev важен текстовый backbone: decision-модель использует скрытые состояния токенов, а не генерацию.

## Источники для этой главы

- Habr: «Вышли младшие модели Qwen-3.5 — и 9B-версия обходит ИИ в 13 раз крупнее» (про гибрид Gated DeltaNet + Gated Attention, 3:1), https://habr.com/ru/amp/publications/1005612/
- Habr: «Qwen 3.5 Medium — серия средних моделей...» (hybrid Gated Delta Networks + sparse MoE), https://habr.com/ru/articles/1003280/
- Qwen3.5 Model Card (Hugging Face): https://huggingface.co/Qwen/Qwen3.5-4B-Base
- Обзор linear attention / DeltaNet: https://llmanatomy.com/learn/linear-attention

## Упражнения

1. Почему обычная causal mask не решает проблему cross-question leakage?
2. Почему mask attention не «откатывает» состояние DeltaNet?
3. В каком случае row form будет дороже packed mask, но всё равно обязателен?
4. Какие поля в конфиге Qwen3.5 подскажут, что модель hybrid?
5. Придумайте бенчмарк, который поймает ошибку «packed mask использовали на hybrid backbone».
