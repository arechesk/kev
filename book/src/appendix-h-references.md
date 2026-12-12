# Источники и как ссылаться на результаты

В этой книге встречаются четыре типа утверждений: архитектурные факты, числа качества/латентности, операционные команды и методические рекомендации. Для них нужны разные источники. Эта глава — единая точка входа: где проверять утверждения и как оформлять ссылки так, чтобы их можно было воспроизвести.

## H.1 Правило provenance для чисел

Любое число, которое может измениться (accuracy, ECE, latency, VRAM, цена, throughput, размер датасета), должно иметь контекст:

| Что указать | Пример |
|---|---|
| Что измерено | accuracy / ECE / p95 latency / VRAM peak |
| Артефакт | checkpoint/run id, commit, model revision |
| Данные | suite/partition, число строк/вопросов |
| Условия | GPU/CPU, dtype, batch/concurrency, context length |
| Источник | `report.json`, `rows.json`, README table, model card, script output |

Хорошая формулировка:

> Kev-4B, checkpoint `jaredpalmer/kev-4b@<rev>`, `evals/v4/transfer-v4`, partition `test`, n=..., metric=accuracy, source=`runs/.../report.json`.

Плохая формулировка:

> Kev-4B даёт около 90% качества.

Для этой книги: учебные числа в сквозных проектах помечены как иллюстративные; числа Kev/железа/бюджетов сверяются с `README.md`, `docs/model-cards/`, `docs/claims.json`, `kev/budget.py` и committed report-файлами.

## H.2 Kev: первичные источники в репозитории

| Артефакт | Путь / ссылка | Что подтверждает |
|---|---|---|
| Код и история | https://github.com/daggerfu/kev (и локальный checkout) | Реализация, CLI, тесты, контракты |
| Операционный мануал | `AGENTS.md` | Команды, ограничения, workflow, инварианты |
| Пользовательская документация | `README.md` | Быстрый старт, serving/perf claims, API примеры |
| Исследовательский статус | `PLAN.md` | Раунды, negative/positive findings, протокол |
| Claims registry | `docs/claims.json` | Связь публичных числовых claims с report-файлами |
| Model cards | `docs/model-cards/` | Рецепт, данные, метрики, provenance чекпоинтов |
| Suites/manifests | `evals/*/manifest.json`, `kev/suite.py` | Состав данных, partitions, hash/revision policy |
| Budget/rates | `kev/budget.py` | Ставки GPU/CPU/RAM, admission bounds |
| API contract | `kev/api.py`, `tests/test_api.py` | Формат System One request/response |
| Serving/perf scripts | `scripts/serving_bench.py`, `scripts/mlx_parity.py` | Как получались latency/parity измерения |

При цитировании кода указывайте commit/tag:

kev/model.py @ <commit-sha>

## H.3 Внешние модели и репозитории

| Проект | Ссылка | Как использовать в книге |
|---|---|---|
| Qwen3.5 model cards/configs | https://huggingface.co/Qwen/Qwen3.5-4B-Base | Архитектура backbone, `config.json`, tokenizer/model artifacts |
| Qwen3.5 blog | https://qwen.ai/blog?id=qwen3.5 | Официальное описание hybrid architecture/MoE/Gated DeltaNet |
| Qwen3.5 GitHub | https://github.com/QwenLM/Qwen3.5 | Официальный репозиторий/README (проверять состав артефактов) |
| Tev / Tev1 | https://github.com/togethercomputer/tev1 | Архитектура Tev, decision runtime, примеры кода |
| Laya | https://github.com/nandhakishorm/laya | Encoder decision model, `[MASK]` markers, fast path |
| OLMo / AllenAI | https://allenai.org/olmo | Пример open-science LLM проекта |
| Pythia | https://github.com/EleutherAI/pythia | Открытые чекпоинты для interpretability |
| LLM360 | https://www.llm360.ai/ | Open training lifecycle (Amber/K2) |
| ModernBERT | https://huggingface.co/answerdotai/ModernBERT-base | Современный encoder baseline |
| BERT | https://huggingface.co/google-bert/bert-base-uncased | Классический encoder baseline |
| Nomic Embed | https://huggingface.co/nomic-ai/nomic-embed-text-v1.5 | Open embedding encoder |
| BigScience BLOOM | https://huggingface.co/bigscience/bloom | Пример открытой LLM с RAIL ограничениями |
| StarCoder2 | https://huggingface.co/bigcode/starcoder2-15b | Пример открытой code-модели/процесса |

## H.4 Открытость, лицензии и определения

| Источник | Ссылка | Зачем |
|---|---|---|
| Model Openness Framework | https://arxiv.org/abs/2403.13784 | Таксономия открытости моделей/артефактов |
| OSI Open Source AI Definition | https://opensource.org/ai/open-source-ai-definition | Критерии open source AI; полезно не путать с open-weight |
| Hugging Face model cards / licenses | https://huggingface.co/docs/hub/repositories-licenses | Практическая проверка лицензий и карточек моделей |

## H.5 Архитектура и методы (выборочно)

| Тема | Источник | Комментарий |
|---|---|---|
| Qwen3.5 architecture overview | https://qwen.ai/blog?id=qwen3.5 | Hybrid attention, Gated DeltaNet, MoE context |
| Qwen3.5-4B config/model card | https://huggingface.co/Qwen/Qwen3.5-4B-Base/blob/main/config.json | Конкретные поля `layer_types`, размеры, linear/full attention |
| Gated DeltaNet (background) | https://arxiv.org/abs/2412.06464 | Линейный attention/дельта-правило (фон для главы 47) |
| Mamba / selective state spaces (background) | https://arxiv.org/abs/2312.00752 | Исторический фон для SSM/linear-time sequence models |
| Transformers / self-attention | https://arxiv.org/abs/1706.03762 | Базовая ссылка для attention-механизма |
| LoRA | https://arxiv.org/abs/2106.09685 | Низкоранговая адаптация |
| BERT | https://arxiv.org/abs/1810.04805 | Encoder-only masked LM baseline |
| RoBERTa | https://arxiv.org/abs/1907.11692 | Практики pretraining encoder-моделей |
| Focal loss | https://arxiv.org/abs/1708.02002 | Для обсуждения focal loss в главе 39 |

Примечание: список не пытается быть полной библиографией по LLM. Он покрывает источники, которые нужны для проверки ключевых утверждений книги.

## H.6 Как ссылаться в тексте

Рекомендуемый формат для инженерной книги:

- **Код:** `путь @ commit` (и при необходимости функция/класс).
- **Эксперимент:** run id + suite/partition + report path.
- **Внешняя модель:** HF repo id + revision/tag + дата обращения.
- **Внешняя статья/блог:** название + год/дата + URL.

Пример:

См. `kev/model.py` (`branch_mask_batch`, commit 025d495) и model card Qwen/Qwen3.5-4B-Base (config.json, accessed 2026-12-12).

## H.7 Чего не должно быть в источниках

- Чисел без partition/report/условий.
- Утверждений «полностью открытая модель» без проверки данных/кода/логов/лицензии.
- Ссылок на закрытые приватные артефакты как на доказательство публичного claim.
- Выводов «стало лучше», если нет парного сравнения или доверительного интервала.

Если источник недоступен (private dataset, gated artifact), это нужно писать прямо. Для публичного claim в Kev доказательство должно вести к committed/public artifact.
