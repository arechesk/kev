# Шпаргалка

Одна страница для тех, кто уже прочитал книгу и хочет быстро вспомнить команду, переменную или порог. Здесь нет объяснений — только ссылки на главы. Если команда или флаг не совпадают с `--help`, прав код, а не шпаргалка.

## D.1 Установка и первый запуск

```bash
uv sync                                  # библиотека + тесты
uv sync --extra serve                    # + FastAPI, TypeSafe SDK; на Mac ещё mlx-lm
uv sync --extra mlx                      # только MLX для библиотеки

uv run python -m kev.train --n_per_source 40 --accum 4 --out runs/smoke   # ~1 минута
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
```

```bash
curl -s http://127.0.0.1:8009/v1/systemone \
  -H 'content-type: application/json' \
  -d '{"state":"I was charged twice.","questions":{"billing":{"type":"noul","instructions":"Is this about billing?"}}}'
```

| Задача | Команда |
|---|---|
| Первый запрос | `python book/code/python/first_request.py` |
| Проверить сервер | `curl -s localhost:8009/v1/models` |
| Smoke на GPU | `KEV_GPU=T4 uv run modal run modal_app.py::smoke` |
| Тесты без весов | `uv run --extra serve python -m pytest tests/test_unit.py tests/test_research.py tests/test_generators.py tests/test_conventions.py tests/test_documents_tools.py tests/test_hard_v1.py tests/test_devtools_v1.py tests/test_breadth_v1.py tests/test_rounds.py -q` |
| API-тесты | `KEV_BASE_URL=http://127.0.0.1:8009 uv run --extra serve python -m pytest tests/test_api.py -q` |

## D.2 Обучение

```bash
# релизный рецепт 4B/9B
uv run python -m kev.train --suite evals/v7/decision-v7 --base Qwen/Qwen3.5-4B-Base \
  --base_revision <sha> --epochs 2 --lr 5e-5 --batch 4 --accum 2 --dtype bf16 \
  --checkpointing 1 --p_none_pair 0.25 --device cuda --out runs/kev-4b

# delta на своих данных
uv run python -m kev.train --data train.jsonl --base Qwen/Qwen3.5-4B-Base \
  --init_from jaredpalmer/kev-4b --epochs 2 --lr 2e-5 --batch 1 --accum 8 \
  --dtype bf16 --checkpointing 1 --device cuda --out runs/mine

# full-weight, 8 GPU
torchrun --standalone --nproc_per_node 8 -m kev.train --full_ft 1 \
  --weights_dtype bf16 --dtype bf16 --suite evals/v7/decision-v7 \
  --base Qwen/Qwen3.8-27B --base_revision <sha> --out runs/27b
```

| Флаг | Значение | Зачем |
|---|---|---|
| `--init_from` | run dir или Hub id | delta от выпущенного чекпоинта |
| `--lr` | 5e-5 (4B/9B), 2e-5 (delta) | скорость обучения |
| `--p_none_pair` | 0.25 | none-of-the-above парами |
| `--holdout` | источники через запятую | out-of-source оценка |
| `--perm_kl/--perm_frac` | 0 / 0.3 | согласованность перестановок |
| `--ord_w` | 0 | RPS для `score` |
| `--anchor/--anchor_w` | выкл / 0 | KL к базе |
| `--label_smoothing/--brier_w/--focal_gamma` | 0 | калибровочные лоссы |
| `--length_sort` | 0 | сбалансированные micro-batch'и |
| `--row_budget` | нет | лимит padded-токенов на пасс |
| `--max_steps` | нет | остановиться после N шагов |

## D.3 Оценка

```bash
uv run python -m kev.benchmark --run runs/kev-4b --suite evals/v4/transfer-v4 --out runs/eval
uv run python -m kev.calibrate --rows runs/eval/rows.json
uv run python -m kev.compare --candidate runs/new --reference runs/old
uv run python -m kev.experiment --plan experiments/your.json --suite evals/v7/decision-v7 --out runs/study
uv run python -m kev.rounds readout experiments/rounds/r19.json
```

| Артефакт | Что внутри |
|---|---|
| `rows.json` | по строке на вопрос, с логитами и метаданными |
| `report.json` | accuracy, ECE/Brier/NLL, coverage, permutation, isolation |
| `rejected.json` | записи, не влезшие в контекст |
| `training_metrics.json` | loss, grad norms, шаги, память |

`--allow-test` — только для зарегистрированной confirmation-стадии. `--remote <url>` оценивает любой System One endpoint; `--rotations N` усредняет порядки вариантов.

## D.4 Переменные окружения

| Переменная | Значения | По умолчанию |
|---|---|---|
| `KEV_DTYPE` | `bf16`, `fp16`, `fp32` | `None` (fp32) |
| `KEV_MERGE` | `0`, `1` | `1` |
| `KEV_ATTN` | `sdpa`, `eager` | дефолт модели |
| `KEV_LORA_SCALE` | число | `1.0` |
| `KEV_TEMPERATURE` | число | T из `head.pt` |
| `KEV_BACKEND` | `torch`, `mlx`, `auto` | `torch` (сервер: `auto`) |
| `KEV_CUDA_GRAPHS` | `0`, `1` | off (сервер CUDA: on) |
| `KEV_FUSED` | `0`, `1` | off (сервер CUDA: on) |
| `KEV_API_KEY` | строка | открыт |
| `KEV_PREFIX_CACHE` | целое | `4` |
| `KEV_PREFIX_MIN_TOKENS` | целое | `0`/`384` по модели |
| `KEV_DATE_FACTS` | `0`, `1` | `0` |
| `KEV_GPU` | `H100`, `H200:8`, `T4`… | `H100` |
| `KEV_APP_NAME` | строка | `kev-research` |

## D.5 Контекст и лимиты

| Лимит | Значение | Где |
|---|---:|---|
| `MAX_STATE` | 384 | обучение |
| `MAX_BRANCH` | 1 024 | обучение |
| `MAX_PACKED` | 2 048 | обучение |
| `MAX_TRAIN_STATE` | 7 552 | обучение, `--max_state` |
| `SERVE_MAX_STATE` | 8 192 | serving |
| `SERVE_MAX_BRANCH` | 8 192 | serving |
| `SERVE_MAX_PACKED` | 16 384 | serving |
| `n_perm` | 1–64 | `/permute` |

## D.6 Решения и пороги

| Вопрос | Правило |
|---|---|
| Сравнивать модели? | Только на своих строках, paired record-clustered bootstrap |
| Публиковать? | После confirmation; test читается один раз |
| Выбирать кандидата? | Прошедший правило с лучшим зарегистрированным рангом |
| Guard | Нижняя граница интервала, размер под suite |
| Калибровка | T на development, served-vs-served |
| Автоматизация | Порог по coverage@error на своих данных |
| Откат | Предыдущий Hub-тег, не перезапись |

Ориентиры из README (не универсальные): Kev автоматизирует 0.45–0.57 решений при 5 % ошибок, Jev — 0.70. Это свойство модели и данных, а не гарантия для вашего workload.

## D.7 Стоимость

| Ресурс | Ставка |
|---|---:|
| H100 | $3.95 / GPU·час |
| H200 | $4.54 / GPU·час |
| B200 | $6.25 / GPU·час |
| T4 | $0.59 / GPU·час |
| CPU | $0.0473 / core·час |
| RAM/диск | $0.008 / GiB·час |

Источник — `kev/budget.py`. Full-weight trial на 8×H200 стоит около $41/час; бюджет study и admission bound считаются в `kev.rounds.validate`. 27B один эпох на 8×H200 — около 7.1 ч / $293 (PLAN.md).

## D.8 Модели

| Модель | База | Память (bf16) | GPU |
|---|---|---:|---|
| Kev-0.8B | Qwen3.5-0.8B | ~1.5 ГБ | L4, любой Mac |
| Kev-4B | Qwen3.5-4B | ~8.4 ГБ | L40S, H100, 32 ГБ Mac |
| Kev-9B | Qwen3.5-9B | ~18 ГБ | L40S, H100, 32 ГБ Mac |
| Kev-27B | Qwen3.8-27B | ~51 ГБ (66 резидентных) | B200, H200, H100 80 ГБ |

## D.9 Ollama и учебные модели

```bash
ollama list && ollama pull kev
ollama show kev --modelfile
ollama ps                       # резидентная память, а не размер файла
```

> **Ловушка.** Размер файла на диске не равен резидентной памяти. Сверяйте `ollama ps`, а не `ollama list`, прежде чем решать, влезет ли модель.

Для глав 36–37 быстрая проверка, что база вообще загружается и отдаёт скрытые состояния:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
import torch

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
dec = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
print(dec.model(**tok(["hello"], return_tensors="pt")).last_hidden_state.shape)

etok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
enc = AutoModel.from_pretrained("distilbert-base-uncased")
print(enc(**etok("refund requested", return_tensors="pt")).last_hidden_state.shape)
```

## Упражнения

1. Сверьте каждую команду из D.2 с `--help`. Какие флаги изменились с момента выхода книги?
2. Возьмите свой workload и заполните таблицу D.6: порог, метрика, guard, размер панели.
3. Посчитайте стоимость часа вашего сервера по D.7 и сравните с ценой за 1M запросов при вашем QPS.
4. Проверьте, какие переменные из D.4 читает `kev.serve`, а какие — `kev.train`. Совпадает ли с главой 42?
5. Выберите модель из D.8 под вашу память с запасом 30 %. Влезает ли она в fp32? Почему нет?
