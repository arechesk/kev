# Ollama: команды, Modelfile и рецепты

Ollama — самый короткий путь от «хочу попробовать decision-модель» до работающего HTTP-запроса. Одна команда скачивает веса, один endpoint отвечает на `/v1/systemone`. Но у этого пути есть две ловушки: тег в каталоге и имя модели в API — не одно и то же, а размер файла и резидентная память расходятся в разы. Это приложение собирает каталог, команды, Modelfile и замер в одном месте.

Каталог меняется. Всё ниже — снимок на 10 декабря 2026, Ollama 0.40.21, машина с NVIDIA Tesla T4 15 ГБ и 12 ГБ RAM. Числа, снятые на этой машине, помечены как локальный замер; числа из карточек вендоров — как опубликованные. Перед покупкой железа и перед выбором тега проверяйте `ollama list` и `ollama show` на своей машине.

## F.1 Четырнадцать моделей каталога

В категории `decision` на момент снимка четырнадцать имён. Часть из них — семейства с несколькими размерами; тег по умолчанию — один из них.

| # | Модель | Вендор | База | Размеры | Вход | Тег (проверьте `ollama list`) |
|---:|---|---|---|---|---|---|
| 1 | **Kev** | Jared Palmer | Qwen3.5 / Qwen3.8 | 0.8B, 4B, 9B, 27B | текст | `kev` (16 тегов) |
| 2 | Tev1 | Together AI | Qwen3.5 | 0.8B, 4B | текст | `tev1:0.8b`, `tev1:4b` |
| 3 | Nimble | Bespoke Labs | Qwen3.5-9B | 9B | текст | `nimble` |
| 4 | Nimble v3 | Bespoke Labs | Qwen3.5-9B | 9B | текст | `nimble-v3` |
| 5 | Clef | Cloudflare | Qwen3.8-27B | 27B | текст, изображения | `clef` (cloud) |
| 6 | Clef Flash | Cloudflare | Qwen3.5-9B | 9B | текст, изображения | `clef-flash` |
| 7 | d3 | vLLM Semantic Router | Qwen3.5 | 2B, 4B, 9B, 27B | текст, изображения | `d3` |
| 8 | pplx-decider | Perplexity | Qwen3.8-27B | 27B | текст, изображения | `pplx-decider` |
| 9 | pplx-decider Flash | Perplexity | Qwen3.5-4B | 4B | текст, изображения | `pplx-decider-flash` |
| 10 | d1 | Liquid AI | LFM2.5-VL-3B | 3B | текст, изображения | `d1` |
| 11 | d1-omni | Liquid AI | LFM2.5-Encoder | 0.6B | текст, изображения, аудио | `d1-omni` |
| 12 | autotrust-jev | AutoTrust | не раскрыта | 9B, 35B | текст, изображения | `autotrust-jev` |
| 13 | strands-decider | Strands Agents | не раскрыта | 2B | текст | `strands-decider` |
| 14 | laya | Convai | ModernBERT-large | 421M | текст | `laya` |

Две оговорки к таблице. Первая: `clef` — облачная модель, её нельзя скачать через `ollama pull`; остальные локальные. Вторая: имена тегов у новых четырёх записей могут отличаться от имени модели; `ollama list` — источник истины. У Kev шестнадцать тегов от `0.8b-q8_0` до `27b-mlx-bf16`; `kev:latest` не всегда самый большой или самый маленький, поэтому не полагайтесь на `latest`, если вам нужен конкретный размер.

## F.2 Установка и основные команды

```bash
# скачать модель (примеры)
ollama pull kev:4b
ollama pull tev1:0.8b
ollama pull laya
ollama pull d1-omni

# что установлено и что реально загружено
ollama list
ollama ps

# метаданные: параметры, квантование, контекст, capabilities
ollama show kev
ollama show kev --modelfile
ollama show kev --parameters
ollama show laya

# удалить тег, чтобы освободить диск
ollama rm nimble-v3
```

Проверка API идёт теми же двумя запросами, что и в главе 2:

```bash
curl -s http://127.0.0.1:11434/api/tags | python -m json.tool
curl -s http://127.0.0.1:11434/api/show -d '{"model":"kev"}' | python -m json.tool
```

`ollama show` печатает то, что реально умеет установленный пакет. Если у `d1-omni` нет `audio` в `capabilities`, значит, ваша сборка Ollama ещё не поддерживает звук для этого тега, даже если карточка вендора его обещает. Это не ошибка модели, а версия рантайма.

`ollama ps` важнее `ollama list` для проверки памяти: он показывает, что загружено сейчас и сколько занимает. Модель может весить 5.6 ГБ на диске и занимать 11 ГБ резидентно. На машине с 12 ГБ RAM разница между этими числами решает, будет ли она работать.

## F.3 API: `/v1/systemone`

Ollama отдаёт TypeSafe-совместимый endpoint для decision-моделей. Форма запроса та же, что в главе 3: `model`, `state`, `questions`. Дополнительно можно передать `keep_alive`, чтобы модель не выгружалась между запросами.

```bash
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d '{
    "model": "kev:4b",
    "keep_alive": "10m",
    "state": "Shoes arrived two weeks late and in the wrong size. I also see two charges on my card.",
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {
          "billing": "Charges, invoices, refunds and payment problems",
          "returns": "Exchanges, wrong items and damaged goods",
          "technical": "App errors, integrations and account access"
        }
      },
      "refund": {
        "type": "noul",
        "instructions": "Is the customer explicitly asking for a refund?"
      }
    }
  }' | python -m json.tool
```

Ответ содержит `answers`, `usage` и идентификатор запроса. Как и в Kev, `noul` возвращает вероятность `true`, `choice` — выбранный ключ, `probabilities` и `confidence`, `score` — уровень и `legend`. Не все модели каталога поддерживают все три типа; проверяйте на своих вопросах. Ожидайте поля `model`, `answers`, `usage`; для `noul` в ответе должен быть числовой `noul`, для `choice` — `choice` и `probabilities`, для `score` — `score`.

```python
import json, urllib.request

def ask(model, state, questions):
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:11434/v1/systemone",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        return json.loads(resp.read().decode())

out = ask("laya", "The invoice is wrong.", {
    "route": {"type": "choice", "instructions": "Which team?",
              "criteria": {"billing": "Invoices", "returns": "Exchanges"}}
})
print(out["answers"]["route"]["choice"], out["answers"]["route"]["confidence"])
```

Если сервер Ollama работает не на `127.0.0.1:11434`, замените `base_url`. Для удалённого хоста включите `OLLAMA_HOST` на стороне сервера и не открывайте порт в интернет без аутентификации: у Ollama её нет из коробки.

## F.4 Modelfile и `ollama create`

Если у вас есть свой GGUF (например, обычная генеративная модель или собственный экспорт), его можно упаковать в тег Ollama. Modelfile — это текстовый рецепт, а не сама модель.

```dockerfile
FROM ./my-decision-model.gguf
TEMPLATE {{ .Prompt }}
PARAMETER num_ctx 4096
# необязательно:
# PARAMETER temperature 1
# LICENSE """..."""
```

Создание и проверка:

```bash
ollama create my-decision -f Modelfile
ollama show my-decision --modelfile
ollama show my-decision --parameters
ollama list
```

После создания сделайте smoke-тест на том же endpoint. Если модель создалась, но `/v1/systemone` не отвечает как decision endpoint, скорее всего это обычная генеративная GGUF без головы: проверьте, что тег действительно собран для decision-задачи, а не просто переименован.

```bash
MODEL=my-decision
curl -s http://127.0.0.1:11434/v1/systemone \
  -H 'content-type: application/json' \
  -d "{\"model\":\"$MODEL\",\"state\":\"The app crashes after login.\",\"questions\":{\"bug\":{\"type\":\"noul\",\"instructions\":\"Is this a bug report?\"}}}" \
  | python -m json.tool
```

> **Ловушка.** `ollama create` не добавляет decision-голову и не пересобирает маску. Он лишь регистрирует файл и параметры. Если исходный GGUF — обычный LLM, `/v1/systemone` не станет работать от одной строки `FROM`.

## F.5 Локальный замер

Скрипт `book/code/python/ollama_probe.py` задаёт один и тот же набор вопросов, делает прогревающий вызов, затем несколько замеров, а потом оценивает модель на десяти размеченных строках `evals/smoke-v1` с урезанным до 25 списком вариантов. Таблица ниже — не переписанные вручную числа, а `book/data/ollama-probe.md`, который генерирует тот же скрипт.

```bash
# все установленные модели
uv run python book/code/python/ollama_probe.py

# две конкретные модели, 10 строк
uv run python book/code/python/ollama_probe.py laya tev1:0.8b --rows 10

# пересобрать таблицу из готового JSON, добавив метаданные /api/show
uv run python book/code/python/ollama_probe.py --render book/data/ollama-probe.json
```

<!-- snippet: data/ollama-probe.md -->

В таблице только те теги, которые были установлены на машине замера. Это не весь каталог: отсутствие строки означает «не установлено», а не «не существует». Колонка «Токенов» — `usage.input_tokens` из ответа; у разных шаблонов она разная, поэтому задержку нельзя делить на токены и получать универсальное «мс на токен».

Три вывода из замера. Память — стена: 9B и 27B в контейнер с 12 ГБ RAM не влезают, сколько бы ни было свободно на диске. Порядок по скорости обычно сохраняется: меньшая модель быстрее большей, короткий prompt быстрее длинного. И уверенность завышена у всех: средняя `confidence` 0.82–0.90 при точности 0.5–0.6 на чужом наборе. Это ровно та проблема, которую глава 6 лечит температурой на ваших данных.

> **Оговорка.** Замер на CPU не предсказывает latency на GPU. Он показывает нижнюю границу и то, какие модели вообще помещаются в память. Для продакшена мерьте на своём железе и с `keep_alive`, чтобы не платить за загрузку весов на каждом запросе.

## F.6 GGUF: конвертация и её границы

`ollama pull` работает с GGUF-артефактами, но это не значит, что любую decision-модель можно получить конвертацией. У Kev в репозитории нет экспортёра в GGUF или ONNX, и это осознанное решение: pointer head, раздельные состояния границ и блочно-каузальная маска не входят в стандартный граф LLM. Если экспортировать только бэкбон, на стороне инференса всё равно придётся заново реализовать упаковку, маску и голову — и доказать паритет.

| Путь | Что получится | Ограничение |
|---|---|---|
| `ollama pull kev` | готовый артефакт с головой | это опубликованный тег, не ваш delta |
| Конвертация бэкбона в GGUF | LLM без decision-головы | нужен свой рантайм для головы и маски |
| Полный экспорт Kev | нет в репозитории | голова и маска вне стандартного графа |

Если вам нужен именно GGUF, относитесь к этому как к отдельному проекту: свой экспортёр, свой рантайм, отдельная проверка паритета на `tests/test_model.py` и на вашем наборе. Опубликованный `kev` в Ollama — пример того, что такой проект возможен, а не доказательство, что он бесплатный.

> **Ловушка.** Не сравнивайте GGUF-тег с вашим LoRA-чекпоинтом по имени. `kev:9b-q4_K_M` — это квантованная сборка релиза, а не «тот же чекпоинт в другом формате». Квантование меняет ответы: на 231 задаче JevBench 9B BF16 и NVFP4 отличались на один ответ, а 27B — на три в другую сторону. Это шум на такой выборке, но он означает, что паритет надо измерять, а не предполагать.

## F.7 Железо и выбор тега

| Память | Разумные теги | Почему |
|---|---|---|
| 8 ГБ RAM | `laya`, `d1-omni`, `tev1:0.8b`, `kev:0.8b` | 0.4–0.8B, сотни мегабайт |
| 16 ГБ RAM | `kev:4b`, `d3:4b`, `tev1:4b` | 3–6 ГБ, приемлемое качество |
| 32–64 ГБ RAM | `kev:9b`, `clef-flash`, `nimble` | 9B в Q4/Q8, нужен запас под KV-кэш |
| 80 ГБ GPU | `kev:27b`, `clef`, `pplx-decider` | 17–20 ГБ в Q4, лучшие числа линейки |
| Облако | `clef` | не скачивается локально |

Выбор почти никогда не делается по одному числу. Сначала отсекаются модели, которые не влезают в память и не умеют нужную модальность. Потом на 50–100 своих примерах сравниваются два-три кандидата. Потом победитель калибруется, и только тогда идёт в продакшен. Опубликованные бенчмарки годятся, чтобы выбрать этих двух-трёх кандидатов, а не чтобы объявить победителя.

## F.8 Диагностика

```bash
# какой endpoint доступен
curl -i http://127.0.0.1:11434/api/tags

# модель видна runtime
ollama show my-decision
ollama ps

# детальная metadata
curl -s http://127.0.0.1:11434/api/show -d '{"model":"my-decision"}' | python -m json.tool

# логи сервиса (Linux/systemd)
journalctl -u ollama --no-pager -n 100
```

Если модель создалась, но `/v1/systemone` не работает как decision endpoint, проверьте, что это действительно decision-модель, а не обычная генеративная GGUF. Если `ollama pull` не находит тег, сверьте имя с `ollama list` и карточкой вендора: у новых записей каталога тег может отличаться от имени модели.

## F.9 Минимальная проверка перед использованием

1. `ollama ps` под нагрузкой: сколько резидентно занимает выбранный тег.
2. `ollama show`: `num_ctx`, `capabilities`, квантование.
3. Один запрос из главы 1: отвечает ли модель на все три типа вопросов.
4. Десять своих размеченных строк: accuracy и средняя `confidence`.
5. `keep_alive`: не выгружается ли модель между запросами.
6. Сравнение с Kev или другой моделью на тех же строках, а не по чужим таблицам.

## Упражнения

1. Запустите `ollama list` и `ollama show` для всех установленных decision-тегов. Составьте таблицу «тег → параметры → квант → `num_ctx` → capabilities».
2. Скачайте `laya` и `kev:0.8b`. Прогоните `ollama_probe.py` на десяти строках. Совпадает ли порядок с таблицей F.5?
3. Соберите свой тег из GGUF через Modelfile и `ollama create`. Какие параметры вы задали явно, а какие остались по умолчанию?
4. Отправьте один и тот же запрос с `keep_alive: "0"` и `keep_alive: "10m"`. Сравните latency первого и второго запроса.
5. Возьмите модель, которая не влезает в вашу RAM, и объясните по `ollama ps` и размеру файла, почему.
6. Проверьте, поддерживает ли ваша сборка Ollama `audio` у `d1-omni`. Если нет — что нужно обновить?
7. Попробуйте найти в каталоге тег, которого нет в таблице F.1. Обновите таблицу по `ollama list`, не выдумывая числа.
8. Объясните, почему конвертация Kev в GGUF — отдельный проект, а не вызов одной команды. Какие три компонента придётся реализовать в рантайме?
