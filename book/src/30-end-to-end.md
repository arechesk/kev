# Сквозной проект: logistics exception triage

Пора собрать всё вместе. В этой главе один проект проходит путь от интервью до работающего эндпоинта: четыре решения по логистическому исключению (exception), 2 400 размеченных кейсов, базовая линия на правилах, delta-обучение, калибровка, парное сравнение с родителем, порог автоматизации, деплой и мониторинг. Это не учебная игрушка: та же последовательность шагов работает для любой задачи, где решение выбирается из закрытого списка.

Числа в отчётах ниже — иллюстративные. Они показывают форму результата и порядок величин, а не измерение конкретного чекпоинта Kev: пилот на 2 400 кейсах здесь не прогонялся. Всё, что можно проверить в репозитории, помечено источником. Свои числа вы получите, выполнив команды на своих данных.

## 30.1 Задача и первый артефакт

Оператор логистики хочет автоматически разбирать исключения по доставкам: часть кейсов отправлять в нужную очередь, часть — закрывать стандартным действием, а рискованные — эскалировать человеку. Текущий процесс: оператор читает трек-номер, статус перевозчика, SLA, заметки склада и историю клиента, затем выбирает очередь, решает, нужен ли ручной review, и выставляет приоритет. Среднее время ручной обработки — около 7 минут; на 2 400 исключений в месяц это 280 часов.

Первый артефакт — одна запись в том виде, в каком она пойдёт в модель:

```json
{"state": "Shipment: SHP-88231\nCarrier: NovaPost\nStatus: delivered_to_wrong_pickup_point\nSLA: 24h\nCustomer: business\nNote: Recipient says pickup point is closed and package is missing.",
 "questions": {"route": {"type": "choice", "options": ["carrier_ops", "warehouse_ops", "customer_care", "fraud_review"]},
              "needs_human_review": {"type": "noul"},
              "priority": {"type": "score", "options": ["low", "medium", "high", "critical"]},
              "safe_auto_action": {"type": "choice", "options": ["none", "request_carrier_trace", "notify_customer", "open_return"]}},
 "answers": {"route": "carrier_ops", "needs_human_review": true, "priority": "critical", "safe_auto_action": "request_carrier_trace"}}
```

Пять полей `state` здесь выбраны не случайно. `status` и `note` несут причину исключения; `carrier` и `SLA` определяют очередь и срочность; `customer` влияет на приоритет и допустимость авто-действия. Внутренние ID системы маршрутизации, полное имя получателя, номер телефона и адрес не входят: они не помогают решению и создают риск утечки.

## 30.2 Интервью

Перед разметкой — пять вопросов владельцу процесса. Они звучат просто, но на них обычно уходит больше времени, чем на обучение.

1. **Какое решение принимаете?** «Куда отправить кейс, нужен ли человек, какой приоритет и можно ли безопасно запустить стандартное действие». Четыре решения — четыре вопроса.
2. **Какой вход доступен в момент решения?** Только данные, которые есть до действия: статус перевозчика, SLA, тип клиента, заметка, история инцидента. Не итог расследования.
3. **Какие варианты допустимы?** Четыре очереди маршрута, булево решение о ручном review, четыре уровня приоритета, четыре безопасных действия.
4. **Какая цена ошибки?** Неправильный `route` стоит времени на перекладку. Ложный `needs_human_review = false` на потере/споре по доставке дороже ложного `true`. Неверный `request_carrier_trace` дешевле, чем неверный `open_return`.
5. **Когда нельзя автоматизировать?** Споры о мошенничестве, повреждение дорогого груза, противоречивые статусы, отсутствие ключевых полей.

Ответ на пятый вопрос даёт правило abstention: модель не обязана отвечать на каждый кейс. Она обязана быть честной там, где отвечает.

## 30.3 Формализация state и questions

State фиксируем схемой, не свободным текстом. Для production это JSON-объект; для быстрого пилота — текст, собранный из тех же полей. Важно одно: одно и то же поле всегда означает одно и то же.

```json
{
  "state": {
    "shipment_id": "SHP-88231",
    "carrier": "NovaPost",
    "status": "delivered_to_wrong_pickup_point",
    "sla_hours_left": 6,
    "customer_tier": "business",
    "note": "Recipient says pickup point is closed and package is missing.",
    "previous_exceptions_30d": 0
  },
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which operations queue should handle this case first?",
      "criteria": {
        "carrier_ops": "Carrier-side delivery problem or trace",
        "warehouse_ops": "Warehouse packing, inventory, or handoff problem",
        "customer_care": "Customer communication or address clarification",
        "fraud_review": "Possible abuse, conflicting evidence, or suspicious claim"
      }
    },
    "needs_human_review": {
      "type": "noul",
      "instructions": "Does this case need a human review before action?",
      "criteria": {"false": "can follow standard action", "true": "needs human review"}
    },
    "priority": {
      "type": "score",
      "instructions": "How urgent is the case?",
      "criteria": ["low", "medium", "high", "critical"]
    },
    "safe_auto_action": {
      "type": "choice",
      "instructions": "Which standard action is safe to start now?",
      "criteria": {
        "none": "No automatic action",
        "request_carrier_trace": "Ask carrier to trace the shipment",
        "notify_customer": "Send a status/next-step notification",
        "open_return": "Open a return flow"
      }
    }
  }
}
```

`safe_auto_action` специально содержит `none`. Без него модель будет выбирать действие даже тогда, когда безопасного действия нет. Это та же логика, что и с `none` в `noul`: вариант «ничего не делать» должен быть явным.

## 30.4 Мини-датасет

Нам нужно 2 400 размеченных кейсов. На практике это неделя работы разметчика с хорошей инструкцией, не квартал. Разбиение:

| Часть | Кейсов | Роль |
|---:|---:|---|
| train | 1 680 | обучение |
| calibration | 240 | подбор порогов |
| development | 240 | выбор кандидата |
| test | 240 | один финальный прогон |

Сплиты делаются по `shipment_id`/case-id, а не по строке: один и тот же кейс не должен попасть в train и test в разных формулировках. Правило то же, что в `kev.suite.split_rows`: детерминированно, с фиксированным seed.

Пример размеченной строки JSONL:

```json
{"state": "Shipment: SHP-90014\nCarrier: NovaPost\nStatus: delayed_in_transit\nSLA: 48h\nCustomer: regular\nNote: Tracking has not moved for 30 hours.",
 "questions": {"route": {"type": "choice", "options": ["carrier_ops", "warehouse_ops", "customer_care", "fraud_review"]},
              "needs_human_review": {"type": "noul"},
              "priority": {"type": "score", "options": ["low", "medium", "high", "critical"]},
              "safe_auto_action": {"type": "choice", "options": ["none", "request_carrier_trace", "notify_customer", "open_return"]}},
 "answers": {"route": "carrier_ops", "needs_human_review": false, "priority": "medium", "safe_auto_action": "request_carrier_trace"},
 "_meta": {"id": "log-90014", "source": "ops_export", "split": "train"}}
```

Сумма `p_none`/`p_none_distract`/`p_distract` в генерации/аугментации не должна превышать 1.0 — это жёсткое правило `kev.data.build` (`tests/test_unit.py::test_build_rejects_invalid_augmentation_probabilities`). Для реальных кейсов чаще полезнее аугментировать осторожно и не раздувать synthetic там, где важны границы классов.

## 30.5 Baseline на правилах

До модели полезно сделать глупую базу. Она даёт нижнюю границу и показывает, где правил уже достаточно.

```python
def baseline(state: dict) -> dict:
    status = state["status"]
    note = state["note"].lower()
    route = "customer_care"
    if "damaged" in note or "warehouse" in note:
        route = "warehouse_ops"
    if "fraud" in note or "chargeback" in note:
        route = "fraud_review"
    if "delivered" in note or "pickup" in note or "lost" in note or "transit" in status:
        route = "carrier_ops"
    urgent = state["sla_hours_left"] <= 6 or "missing" in note
    review = route == "fraud_review" or "missing" in note
    return {
        "route": route,
        "needs_human_review": review,
        "priority": "critical" if urgent else "medium",
        "safe_auto_action": "none" if review else "request_carrier_trace",
    }
```

На наших иллюстративных 240 test-кейсах такой baseline даёт примерно 64% route-accuracy, 71% по `needs_human_review`, 0.58 macro-F1 по priority и много ложных авто-действий. Этого достаточно, чтобы не автоматизировать ничего, кроме самых простых кейсов.

## 30.6 Delta-обучение

Тонкая настройка стартует от существующего чекпоинта Kev. Зафиксируйте родителя: его ответы на development нужны для парного сравнения.

```bash
uv run python -m kev.train \
  --init_from jaredpalmer/kev-4b \
  --data logistics-train.jsonl \
  --lr 2e-5 --epochs 2 --batch 4 --accum 2 \
  --lora 16 --dtype bf16 --device cuda \
  --p_none_pair 0.25 --replay 2000 \
  --save_every_minutes 30 \
  --out runs/logistics-4b-delta
```

`--init_from` берёт LoRA и head родителя и продолжает обучение на ваших данных. `--p_none_pair` учит модель варианту «ни один не подходит» через парные примеры. `--replay 2000` подмешивает записи из базового корпуса, чтобы модель не забыла общий домен. `--save_every_minutes 30` пишет resume-точку.

Почему не с нуля? Потому что у вас 2 400 кейсов, а не 2 400 000. Дельта-обучение переносит уже выученное представление языка и формат decision-запроса; вам остаётся доучить домен.

## 30.7 Таргеты и early stop

Смотрите на training loss, но не доверяйте ему решение. Loss падает и на шуме разметки. Нужны три внешних сигнала на development:

| Сигнал | Что считать | Порог |
|---|---|---|
| Route accuracy | доля верных route | > 0.82 |
| Review F1 | F1 по `needs_human_review = true` | > 0.80 |
| ECE | expected calibration error | < 0.08 |

Если после эпохи route accuracy выросла, а ECE ухудшилась с 0.06 до 0.12, чекпоинт не готов: он стал увереннее, но не честнее. В Kev после обучения калибровочная температура подбирается на development отдельно (`scripts/calibrate_checkpoint.py`), но температуру нельзя компенсировать плохую разметку.

## 30.8 Evaluation

Сначала прогоним development для выбора порога, потом один раз test.

```bash
uv run python -m kev.benchmark --run runs/logistics-4b-delta/checkpoint \
  --data logistics-dev.jsonl --out runs/logistics-4b-delta/dev
```

Иллюстративный `report.json` (фрагмент):

```json
{
  "examples": 240,
  "questions": 960,
  "accuracy": 0.854,
  "exact_match": 0.683,
  "selective": {"coverage": [1.0, 0.8, 0.6], "accuracy": [0.854, 0.913, 0.951], "aurc": 0.071},
  "calibration": {"ece": 0.039, "brier": 0.118, "nll": 0.401},
  "temperature": 1.0
}
```

`exact_match = 0.683` означает: в 68% кейсов все четыре ответа совпали с эталоном. Это строже, чем accuracy по отдельным вопросам. Для продакшена смотрите оба числа: exact match показывает «кейс решён целиком», accuracy — где именно модель ошибается.

По осям картина обычно неровная (пример):

| Вопрос | Accuracy | Комментарий |
|---|---:|---|
| route | 0.86 | путает `carrier_ops` и `warehouse_ops` на повреждениях в пути |
| needs_human_review | 0.90 | редко пропускает fraud/потерю |
| priority | 0.81 | средние уровни шумные |
| safe_auto_action | 0.84 | осторожна, часто выбирает `none` |

Неровность полезна: она говорит, где нужен порог и где — больше данных.

## 30.9 Сравнение с родителем

Кандидат нельзя принимать только потому, что «86% выглядит неплохо». Его надо сравнить с родителем на тех же записях. `kev.compare` делает парный bootstrap по кластерам записей:

```bash
uv run python -m kev.compare \
  --candidate runs/logistics-4b-delta/dev \
  --reference runs/kev-4b/dev
```

Иллюстративный результат:

| Метрика | Родитель | Кандидат | Дельта | 95% CI |
|---|---:|---:|---:|---:|
| accuracy | 0.781 | 0.854 | +0.073 | [+0.041, +0.106] |
| ECE | 0.062 | 0.039 | -0.023 | [-0.041, -0.008] |
| AURC | 0.113 | 0.071 | -0.042 | [-0.061, -0.024] |

CI по accuracy целиком выше нуля — кандидат реально лучше родителя на этом workload. Если бы CI пересекал ноль, результат был бы «не доказано». Для маленьких пилотов это обычная ситуация: тогда нужен больший test или более узкий домен.

## 30.10 Threshold и policy

Модель возвращает ответ и confidence. Policy решает, что с ним делать. Простой вариант:

```python
def apply_policy(answer: dict, confidence: float) -> dict:
    action = "auto"
    if confidence < 0.85:
        action = "human"
    if answer["needs_human_review"]:
        action = "human"
    if answer["route"] == "fraud_review":
        action = "human"
    if answer["safe_auto_action"] == "open_return" and confidence < 0.95:
        action = "human"
    return {"action": action, **answer}
```

На иллюстративной calibration-выборке порог 0.85 даёт 61% автоматических кейсов при 2.1% ошибок среди автоматических. Порог 0.92 даёт 44% автоматизации и 0.8% ошибок. Какой выбирать — вопрос стоимости: час оператора против стоимости неверного авто-действия/эскалации.

`needs_human_review` и `fraud_review` здесь работают как жёсткие предохранители. Даже уверенный ответ не должен автоматически запускать опасное действие.

## 30.11 Деплой и мониторинг

Минимальный деплой — FastAPI-эндпоинт из `kev.serve`:

```bash
uv run --extra serve python -m kev.serve --run runs/logistics-4b-delta/checkpoint --port 8009
```

Клиент отправляет тот же state/questions JSON, который использовался в обучении. В ответе — выбранный вариант, вероятности и confidence. Поле `x-typesafe-request-id` в ответе сохраняйте в логах: оно связывает запрос с инцидентом.

Мониторить нужно четыре вещи:

- **Доля auto/human.** Резкое падение auto часто значит drift во входных данных.
- **Confidence по осям.** Если `route` стал менее уверенным после изменения шаблонов статусов, модель видит новый язык.
- **Ручные override.** Оператор поменял решение — это будущая обучающая запись.
- **Ошибки по классам.** Одна редкая категория (`fraud_review`) может деградировать незаметно для общей accuracy.

Логируйте сырой state, версию чекпоинта, ответ, confidence, решение policy и итог человека. Без этого нельзя будет честно собрать следующий датасет.

## 30.12 Что считать успехом

Успех — не «модель отвечает». Успех — измеримый сдвиг в процессе.

| Метрика | До | После (пример) |
|---|---:|---:|
| Среднее время на кейс | 7 мин | 2.5 мин |
| Доля автоматических кейсов | 0% | 61% |
| Ошибки среди автоматических | — | 2.1% |
| Ошибки маршрута после человека | 9% | 3% |

Если автоматизация выросла, но операторы стали чаще чинить неверные действия, модель не помогает. Считайте end-to-end стоимость, а не только accuracy.

## Упражнения

1. Возьмите 200 своих исключений и сформулируйте пять вопросов из 30.2. Проверьте, что ни один ответ нельзя вывести из другого: если пять вопросов сводятся к двум, датасет раздут.
2. Соберите baseline на публичных данных и на своих. Насколько расходится accuracy? Объясните расхождение тем, что изменилось в state, а не «данные сложнее».
3. Запустите delta от `kev-4b` на 2 000 кейсов. Сравните с baseline через `kev.compare` и назовите интервал, а не одно число.
4. Откалибруйте порог 0.85 и 0.92 на development. Посчитайте стоимость обоих вариантов в рублях (или минутах оператора) для 2 400 кейсов в месяц. Какой порог вы бы выбрали и почему?
5. Включите в policy правило «fraud_review всегда в human» и уберите его. Что происходит с automation rate и error rate среди автоматических кейсов? Стоит ли этого экономия?
6. Напишите тест, который сверяет ответ HTTP-эндпоинта с `LocalPredictor` на ста сохранённых записях. Зачем он нужен перед каждым деплоем?

## Что дальше

Этот же цикл повторяется для следующей задачи: новая формулировка, новый state, новый датасет, новый порог. Часть V покажет, как сделать похожий шаг не обучением с нуля и не delta от малого чекпоинта, а превращением готового decoder- или encoder-моделя в decision-голову.
