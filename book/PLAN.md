# План книги «Kev и decision models»

Статус: расширенный черновик полной рукописи. Главы 39–44 и приложения C–H слиты 2026-12-11; главы 45–54
дописаны и вынесены в часть VII 2026-12-13 (объём пока ниже целевого).
Дата: 2026-12-13 (первый план — 2026-12-10).
Автор: Jared Palmer / OpenCode. Последние правки плана: Куликов Александр (2026-12-12). Язык книги: русский; код, команды, имена API — английский.

## 1. Результат

Один самодостаточный PDF-учебник: **≈275 страниц A4** (жёсткий минимум — 100), собранный из Markdown-исходников
в этом репозитории. Не пересказ README: книга ведёт от «что такое decision model» до собственного дообученного и
задеплоенного чекпоинта, с работающими примерами, разбором внутренностей Kev и отдельной главой про шахматы.

Целевой читатель — инженер, знающий Python и HTTP, с интересом к вероятностным алгоритмам, но не обязанный быть
ML-исследователем. Математика даётся обзорно, с числовыми примерами; главный упор — на практику.

## 2. Решения по книге

- **Язык:** русский. Термины `state`, `question`, `option`, `choice`, `noul`, `score`, `pointer head`, `temperature`,
  `ECE`, `Brier`, `AURC`, `NLL`, `log loss`, `cross-entropy`, `KL divergence`, `prior`, `posterior`, `likelihood`,
  `reward`, `policy`, `block-causal`, `prefix`, `branch isolation`, `causal mask`, `DeltaNet`, `linear attention`
  остаются английскими и объясняются при первом появлении.
- **Математика:** глава 4 — развёрнутая вводная теория (≈16 стр., вдвое больше прежнего плана) + врезки в прикладных
  главах. Без measure theory и тяжёлых доказательств, но с аккуратными определениями, числовыми примерами, графами
  интуиции и явными связями с кодом Kev. Обязательные темы главы 4: условная вероятность и Байес (включая байесовский
  вывод как обновление убеждений и границу «Bayes о событии» vs «не Bayesian neural net»), случайные величины и
  категориальное распределение, softmax/температура, энтропия/cross-entropy/KL/**NLL** (почему NLL = negative
  log-likelihood, почему для one-hot это то же самое, что cross-entropy, как читать значение в логах и в `report.json`),
  LLN/CLT/доверительные интервалы, bootstrap, proper scoring rules, калибровка, а также **алгоритмы сэмплирования**
  (argmax, categorical sampling, temperature/top-k/top-p как идеи, stratified/bootstrap resampling, seed и
  воспроизводимость) с примерами, где это нужно в decision-моделях.
- **Формулы (Markdown + PDF):** главный целевой формат — PDF (`book/build.py`, WeasyPrint). MathJax в браузере не
  является механизмом PDF-сборки, поэтому его не используем как runtime-зависимость билда; но пишем формулы в
  LaTeX-нотации, совместимой с MathJax, чтобы исходник можно было проверять в Markdown/браузере. Конкретный способ:
  1) inline-формулы — `$...$`, display-формулы — `$$...$$` на отдельной строке; 2) каждая display-формула идёт в
  блоке-«формула-карточка»: название, формула, расшифровка символов, числовой пример/связь с Kev (HTML `<div
  class="formula">` + подпись), чтобы её было удобно читать даже без рендера LaTeX; 3) `book/build.py` расширяется
  препроцессором формул: `$...$`/`$$...$$` преобразуются в статический HTML для WeasyPrint (предпочтительно через
  `latex2mathml`/MathML или `katex` CLI, если установлен; fallback — моноширинный `<pre class="math">`/Unicode +
  оригинальный LaTeX в `data-tex`), так что PDF не зависит от JavaScript; 4) длинные выкладки оформляем как
  нумерованные шаги (`(1) ... (2) ...`) и таблицы подстановки чисел, а не как одну огромную строку; 5) рядом с каждой
  важной формулой даём «чтение по-русски» одной строкой. До внедрения препроцессора формулы уже пишутся в этом
  формате и остаются читаемыми как plain text.
- **Разнообразие примеров:** биллинг/поддержка — не основной и не повторяющийся сквозной кейс. Для каждой главы
  выбирается домен, где решение естественно; один домен может повториться только если глава прямо продолжает прежний
  кейс. Базовая карта примеров: поддержка/возвраты — только точечные контрасты; модерация UGC; маршрутизация
  инцидентов SRE/on-call; fraud/risk review платежей (не «биллинг-тикет», а решение о риске); логистика и задержка
  доставки; медицинский triage как безопасный учебный пример (не диагноз, не лечение); code review / security review;
  классификация документов и извлечение маршрута; подбор инструмента агентом; кредитный/страховой скоринг как пример
  калибровки и порога; шахматы; рекомендательная ранжировка/подбор next best action; A/B guardrail / release decision.
  В начале каждой новой главы план фиксирует её основной домен и почему он показателен.
- **Практика:** части III–IV — самые большие (≈100+ стр. против ≈90 на теорию и внутренности).
- **PDF:** A4, светлая тема. Основной путь — XeLaTeX (`texbuild.py` → `tex/main.tex`); WeasyPrint остаётся запасным. Шрифты Liberation Serif/Sans/Mono (кириллица есть в системе),
  код — Pygments. Формулы — статический HTML/MathML/SVG или читаемый fallback, встроенный в PDF. TOC с номерами
  страниц, колонтитулы, врезки, подписи к рисункам.
- **Версионирование:** в предисловии фиксируются git-коммит `kev`, ревизии чекпоинтов и дата прогонов. Числа в тексте
  берутся из committed-отчётов (`runs/*/report.json`, `docs/claims.json`), а не пересчитываются вручную.
- **GPU:** сейчас не нужен. Пишем и проверяем на CPU/маленькой модели. GPU понадобится только к главе про delta/full
  training; сигнал и точный список прогонов — в разделе 10.
- **Каталог моделей (глава 2):** обзор всех decision-моделей категории `decision` в Ollama (14 имён на снимке
  2026-12-10), с честными оговорками. Размер, квантизация, контекст и модальность берутся из `ollama show`/`ollama
  list` на этой машине; качество — из опубликованных отчётов вендоров с указанием, на каком наборе оно получено;
  скорость — из локального замера `book/code/python/ollama_probe.py` плюс опубликованные цифры с указанием железа.
  Цифры разных вендоров не сводятся в одну колонку и не ранжируются между собой.
- **Исходный код в главах про архитектуры:** объясняя устройство Kev, Tev, Laya и Qwen 3.5/Qwen3.8, вставляем короткие
  сниппеты реального кода (не псевдокод «по памяти»). Для Kev — только из этого репозитория, с комментариями в коде,
  объясняющими роль строк. Для Tev — из `https://github.com/togethercomputer/tev1` (в первую очередь
  `examples/decide.py`, `examples/train_together.py`, `build_dataset.py`, docs). Для Laya — из
  `https://github.com/nandhakishorm/laya` (в первую очередь `laya/common.py`, `laya/fast.py`, README/документация по
  decision head). Для Qwen 3.5/Qwen3.8 — из официального `https://github.com/QwenLM/Qwen3.8` (README, cookbook/model
  card, примеры инференса) и из кода/конфига открытых весов Qwen3.5/Qwen3.8 на Hugging Face (`config.json`,
  `modeling_*.py`, tokenizer/chat template), с точной ссылкой на файл и ревизию/тег. Если код недоступен, пишем
  «reference implementation unavailable» и используем только опубликованный артефакт.

## 3. Структура книги

Уровни: ⚪ базовый, 🔵 продвинутый, ⚫ исследовательский (можно пропускать).

«Стр.» — оценка по текущим word counts (≈450 слов на страницу A4) для существующих глав и плановая оценка для новых.

| Часть | Глава | Стр. | Ур. | Что внутри |
|---|---|---:|---|---|
| **0** | 0. Предисловие: как читать | 3 | ⚪ | Три уровня, структура репозитория, где данные и отчёты, пин версии |
| **I. Decision models** | 1. Что такое decision model | 5 | ⚪ | Генерация vs классификация vs извлечение; prefill-only; один forward pass; Jev/System One; доменный пример — маршрутизация инцидента SRE (не биллинг) |
| | 2. Каталог decision-моделей в Ollama | 8 | ⚪ | 14 имён категории `decision`: параметры, квантизация, модальность, контекст; бенчмарки вендоров и почему их нельзя сравнивать; данные обучения; локальный замер; как выбрать |
| | 3. Контракт System One | 8 | ⚪ | `state`, `questions`, `noul/choice/score`, `answers`, `usage`; инварианты; основной пример — модерация пользовательского контента |
| | 4. Вероятностный минимум | 16 | ⚪🔵 | Вдвое больше: события/условная вероятность/Байес и байесовский вывод (prior, likelihood, posterior, evidence, posterior predictive); случайные величины и categorical; softmax/температура/log-sum-exp; энтропия, CE, KL, **NLL** подробно (negative log-likelihood, MLE, связь CE↔NLL↔KL, log loss в `report.json`, числовые примеры уверенной ошибки); LLN/CLT/доверительные интервалы; bootstrap и permutation test; proper scoring rules и калибровка; **алгоритмы сэмплирования** (argmax, categorical sampling, temperature, top-k/top-p как сравнение, Gumbel-max интуиция, Monte Carlo/stratified/bootstrap resampling, seed/reproducibility, когда sampling вреден для decision API); все формулы в PDF-friendly LaTeX-нотации + карточки «формула → смысл → числа → где в Kev» |
| | 5. Анатомия decision-модели | 8 | 🔵 | State prefix, question branches, option spans, pointer readout; **обычное LM causal masking** vs **block-causal mask** decision-модели; prefix/branch isolation/option isolation; что видит `state`, инструкция, `opt`, `decide`; почему branches не видят друг друга, а state не видит будущие вопросы; packed mask vs row form; пошаговая таблица внимания на игрушечном примере |
| | 6. Вероятности, калибровка, селекция | 5 | 🔵 | ECE/Brier/NLL, reliability diagram, coverage@error, AURC, confident errors, температура, OOF/grouped CV; пример — fraud/risk review платежей (порог блокировки vs ручная проверка) |
| | 7. Инварианты и слабые места | 7 | 🔵 | Перестановка опций, изоляция, unknowable, длинный контекст, даты, галлюцинации vs уверенность; примеры — логистика (пропущенные факты) и мед. triage как безопасный учебный кейс |
| | 8. Когда decision-модель не нужна | 4 | ⚪ | Генерация, CoT, огромные пространства метк, строгая логика; чек-лист выбора; пример — юридическое резюме с цитатами, где нужна генерация с проверкой |
| | 45. Обучение с подкреплением: введение для decision-моделей | 8 | 🔵 | RL как оптимизация ожидаемой награды: agent/environment/state/action/reward/trajectory/return/discount; policy gradient интуитивно, PPO/GRPO/DPO/RLHF/RLAIF как карта ландшафта (без тяжёлого вывода); reward model vs verifiable reward; где RL уместен для decision-моделей (routing policy, tool-use decision, cost/latency-aware action, preference optimization) и где вреден (калибровка, rare classes, дорогая reward-функция); связь с Kev: Kev обучается supervised/CE (+aux losses), а RL — соседний, не основной путь; как оценивать RL-политику теми же proper scoring/selection метриками; пример — next best action в продукте с отложенной наградой |
| **II. Kev изнутри** | 9. Карта репозитория и поток данных | 6 | 🔵 | `record → encode → forward → pointer → answers`; `data/model/api/checkpoint`; пример — классификация документа на маршрут обработки |
| | 10. Токенизация, делимитеры и маски внимания | 8 | 🔵 | `<|fim_prefix|>`, `user_tokens`, `encode`, `branch_mask`/packed mask, `rows_form`, `fits`, `MAX_*`; подробный разбор causal LM mask, block-causal mask, branch isolation, option isolation, prefix cache; ASCII/таблица «кто кого видит»; сниппеты из `kev/model.py` с комментариями |
| | 11. Модель, LoRA и pointer head | 7 | 🔵 | Backbone, `PointerHead`, температура в `head.pt`, LoRA/full-weight; где в Kev живут DeltaNet/linear-attention слои и почему для гибридов нужен row form; сниппеты `kev/model.py`, `kev/checkpoint.py` с комментариями |
| | 12. Чекпоинты, LoadOptions и бэкенды | 5 | 🔵 | LoRA vs full, `Meta`, `weights_sha256`, `KEV_*`, MLX, fused, CUDA graphs |
| | 13. Serving | 6 | 🔵 | Один модельный поток, батчинг, prefix cache, маршруты, auth, лимиты; пример — API проверки риска платежа |
| | 14. Метрики и оценка | 5 | 🔵 | `kev.benchmark`, `rows.json/report.json`, paired bootstrap, `kev.calibrate`, `kev.compare`; пример — A/B guardrail перед релизом модели |
| | 15. Research harness | 5 | ⚫ | Suites, `kev.experiment`, `kev.rounds`, регистрация, read-once |
| **III. Практика с Kev** | 16. Установка и первый запуск | 7 | ⚪ | `uv sync`, CPU/Mac/CUDA, первый запрос, выбор размера; первый пример — приоритет инцидента |
| | 17. HTTP API полностью | 6 | ⚪ | Все типы вопросов, structured state, criteria-объекты, ошибки, заголовки, батчинг, curl; пример — модерация объявления |
| | 18. Python: SDK и прямой API | 6 | ⚪🔵 | `TypeSafeClient`, `httpx`, `Checkpoint.load`, `encode/probs`, `to_record/to_answers`, async; пример — маршрутизация обращения в нужную очередь |
| | 19. Рецепты | 7 | ⚪ | Каталог рецептов без доминирования биллинга: модерация UGC, SRE routing, fraud review, logistics exception, document routing, agent tool choice, next best action; Score-ранжирование, abstention, пороги |
| | 20. Шахматы: decision-модель в игре | 5 | 🔵 | Ход как Choice, позиция как state, legal moves как опции, Score, game loop, валидация, турнир, ограничения |
| | 21. Сложные кейсы | 7 | 🔵 | Длинные политики, tool routing, code/security review, multi-question дашборд, пакетная обработка, человеческая эскалация; пример — review PR и решение «merge/block/needs human» |
| | 22. Деплой и эксплуатация | 5 | 🔵 | FastAPI, Docker, GPU-sizing, Modal/`kev-deploy`, стоимость, наблюдаемость |
| **IV. Decision model с нуля** | 23. Проект: от задачи до датасета | 6 | ⚪ | Framing, state schema, вопросы, таксономия метк, split по state, утечки, baseline, критерии; пример — классификация обращений в ЖКХ/городской сервис (не support billing) |
| | 24. Минимальная decision-модель на PyTorch | 8 | 🔵 | Своя модель с random init: токенизация, эмбеддинги, границы вариантов, pointer head, CE, температура, инференс |
| | 25. От игрушки к масштабу | 7 | 🔵 | Pretrained backbone, LoRA/full FT, batching, masks, mixed precision, три уровня масштаба, бюджет |
| | 26. Данные: сбор, генерация, разметка | 7 | ⚪ | Record, positive/negative/none, permutation, distractors, contrastive-пары, учителя, контаминация, splits; примеры — модерация + извлечение маршрута документа |
| | 27. Обучение: лоссы, оптимизатор, мониторинг | 7 | 🔵 | CE/NLL подробно, smoothing, Brier, focal, RPS, perm KL, anchor KL; AdamW, lr, batch, dtype, clipping, логи, early stopping; что означает рост/падение NLL |
| | 28. Калибровка и оценка своей модели | 7 | 🔵 | Температура на dev, OOF, reliability, coverage/AURC, bootstrap, test-once, error и slice analysis; пример — порог fraud review |
| | 29. Serving своей модели | 6 | 🔵 | Checkpoint format, `LoadOptions`, FastAPI, tokenization parity, batching, cache, quantization, health, versioning |
| | 30. Сквозной проект: logistics exception triage | 8 | 🔵 | Сквозной проект заменён с биллинга на logistics/delivery exceptions: 5 вопросов (тип проблемы, нужен ли ручной разбор, приоритет, виновная сторона/зона ответственности, действие), 2–5k кейсов, baseline, delta, калибровка, bootstrap, порог, деплой, мониторинг |
| **V. Готовые модели** | 31. Decoder → decision model | 5 | ⚫ | Токенизатор и делимитеры, pointer head, LoRA/full FT, masks vs rows, loss, калибровка, serving |
| | 32. Encoder → decision model | 5 | ⚫ | Bidirectional attention, cross-encoder vs packed vs bi-encoder, pointer над span'ами/`[CLS]`, contrastive, Laya |
| | 33. Decoder, encoder или с нуля | 5 | 🔵 | Quality/latency/memory/cost/context/isolation, матрица решений, три сценария, рекомендация |
| | 46. Qwen 3.5: устройство backbone для Kev | 10 | 🔵⚫ | Целая глава: семейство Qwen3.5/Qwen3.8, dense/MoE, гибрид attention + linear attention/DeltaNet, tokenizer/chat template, RoPE/normalization/MLP/MoE блоки, multimodal/text конфиги, контекст, почему Kev использует Qwen3.5 как backbone; разбор реальных артефактов: `QwenLM/Qwen3.8` README, Hugging Face `config.json`/`modeling_*.py`/generation config, отличие dense от MoE; сниппеты кода с пояснениями и ссылками на файлы/ревизии |
| | 47. Рекуррентные сети, linear attention и DeltaNet | 8 | 🔵⚫ | От RNN/LSTM/GRU к linear attention/state-space intuition: почему рекуррентность даёт O(1) память на токен, где теряет качество; DeltaNet/Gated DeltaNet как современный линейный слой; как гибрид «attention + DeltaNet» меняет маскирование и кэш; почему packed block-causal mask невозможен для recurrent слоёв и Kev переходит в row form (`is_hybrid`, `rows_form`); сниппеты `kev/model.py` (`is_hybrid`, `forward_rows_batch`, `logits_rows`) с комментариями |
| | 48. Kev: устройство decision-модели в коде | 10 | 🔵⚫ | Подробный walkthrough по реальному коду репозитория: `api.py` (контракт), `model.py` (encode/mask/rows/pointer), `train.py` (loss), `checkpoint.py` (load), `serve.py` (batch/cache). Каждый ключевой сниппет — из репозитория, с комментариями; объясняет, как state/prefix, branch isolation, option isolation и pointer readout выражены в коде |
| | 49. Tev: архитектура и продуктовая модель | 8 | 🔵 | Глава 1/2 по Tev (репозиторий `togethercomputer/tev1`, клонируется в `book/external/tev1`): что такое Tev (open-weight Jev-inspired decision model), какую задачу решает, контракт state/question/options/answer, отличие от Kev (обычный LM head + SFT/LoRA, ответ буквой/лейблом через chat format) и общее (decision framing, structured options, eval); диаграмма запроса/ответа, таблица полей payload, скриншот/пример реального `examples/*.json`; числа только из README/eval артефактов репозитория с указанием файла |
| | 50. Tev: устройство кода и обучение | 8 | 🔵 | Глава 2/2 по Tev: разбор реального кода `examples/decide.py` (валидация payload, `SYSTEM`, logprobs, regex-constrained answer), `examples/train_together.py` (preview/launch recipe, LoRA/SFT параметры), `build_dataset.py` (schema, balanced sampling, audit), `docs/DATASET.md`/`docs/TRAINING.md`; сниппеты кода с комментариями; диаграмма data build → train → inference; что в реализации просто и воспроизводимо, где меньше инвариантов, чем в Kev |
| | 51. Laya: архитектура encoder decision model | 10 | 🔵⚫ | Глава 1/2 по Laya (репозиторий `nandhakishorm/laya`, клонируется в `book/external/laya`): ModernBERT encoder + decision head, typed questions (`choice/score/noul`), token markers `[MASK]`, scorer и act/confidence head, state+options packing; диаграмма последовательности `[CLS] question [SEP] [MASK] opt ... [SEP] state [SEP]`; таблица ролей модулей (`type_emb`, `scorer`, `act_head`); сравнение с Kev на уровне архитектуры |
| | 52. Laya: устройство кода, fast path и интеграция | 10 | 🔵⚫ | Глава 2/2 по Laya: разбор `laya/common.py` (`QTYPES`, `render_options`, `build_sequence`, `build_head`, `DecisionModel.forward`) и `laya/fast.py`/backend path (fast/compiled execution, marker gather, logits/act head, batching); сниппеты кода с комментариями; диаграмма forward pass и CPU/GPU fast path; как читать кодовую базу Laya (common/agent/backends/mcp/integrations); сравнение с Kev: bidirectional encoder vs causal decoder, marker scoring vs pointer over option boundary, packed sequence vs prefix+branches |
| | 34. Дообучение Kev: данные и delta | 6 | 🔵 | Workload extraction, convert/split/`plan_size`, `--init_from`, lr/replay/holdout, benchmark, compare, ошибки |
| | 35. Full-weight SFT и масштабирование | 6 | ⚫ | `--full_ft`, `MasterAdamW`, FSDP2, shared prefix, length sort, row budget, resume, память и стоимость |
| | 36. SmolLM2 и nanoGPT: decoder в decision model | 4 | ⚫ | Маленький decoder, random init vs pretrained, pointer head, обучение на CPU, сравнение с Kev |
| | 37. all-MiniLM и DistilBERT: encoder в decision model | 3 | ⚫ | Bidirectional encoder, cross-encoder на вариант, pooling, contrastive-пары, CPU serving, ограничения |
| | 39. Продвинутые лоссы и negative results | 6 | ⚫ | Anchors, perm KL, RPS, soft targets; NLL/CE/Brier/focal trade-offs; раунд 3; статусы идей; как ставить ablation |
| | 40. Упаковка и запуск decision-модели в Ollama | 2 | ⚪ | Modelfile, `ollama create`, лимиты GGUF, локальный probe, команды |
| **VI. Справочник** | 38. CLI | 5 | ⚪ | `train`, `benchmark`, `experiment`, `rounds`, `autoresearch`, `serve`, `publish`, `calibrate`, `compare`, `jev` |
| | 41. Оценка, статистика и release | 6 | 🔵 | Paired bootstrap, размер выборки, guard'ы, test-once, release checklist, model card, claims, publish, rollback |
| | 42. Переменные окружения и конфигурация | 5 | ⚪ | `KEV_*`, `LoadOptions`, размеры, лимиты, dtype/merge/backend/fused/graphs/cache, Modal, приоритет |
| | 43. Troubleshooting | 7 | ⚪ | OOM, dtype, MPS, MLX, fla, CUDA graphs, hub auth, битые partitions, медленный сервер, NaN, resume, Ollama |
| | 44. Глоссарий | 5 | ⚪ | State, option, pointer head, temperature, NLL, log loss, CE, KL, prior/posterior, block-causal, branch isolation, DeltaNet, reward/policy, flip rate, AURC, guard, delta, full FT, GGUF |
| **Приложения** | A. JSON-схемы API | 4 | ⚪ | Request/response, `permute`, `separate`, `/v1/models` |
| | B. Таблица suites | 3 | ⚪ | Назначение, partitions, trainable/eval-only, приватные зеркала |
| | C. Схема checkpoint | 3 | 🔵 | `head.pt`, `Meta`, температура, CV-отчёт, full-weight, что коммитить |
| | D. Шпаргалка | 3 | ⚪ | Команды, переменные, решения и пороги на одной странице |
| | E. Rounds и PLAN: как читать исследование | 4 | ⚫ | Регистрация, read-out, paired bootstrap, guards, test-once, архивный тег, как воспроизвести |
| | F. Ollama: команды, Modelfile и рецепты | 4 | ⚪ | 14 имён, установка, `/v1/systemone`, `ollama create`, probe, GGUF, диагностика |
| | G. Железо, память и стоимость | 5 | ⚪ | GPU/CPU memory table, latency, стоимость, sizing, квантизация |

Итого (план): **≈390 страниц** (было ≈275). Крупнейшие приросты: глава 4 (+14 стр.), новая теория masking/RL/DeltaNet (+24 стр.), Qwen/Kev (+18 стр.), Tev и Laya по две главы вместо одной (+26 стр.), расширение практики/примеров (+14 стр.), визуальный материал/диаграммы/фото/листинги (+19 стр. эквивалента). Практика (III–IV) остаётся самой большой прикладной частью; теория и архитектура увеличены, потому что без них главы про Kev/Tev/Laya/Qwen становятся поверхностными.

**Факт сборки (13 декабря 2026):** XeLaTeX собирает **523 страницы** при 137 тысячах слов и 373 кодовых блоках. Оценка в 390 страниц была ниже фактической; ориентир в разделе 12 заменён на 500–540. Основной сборщик — `texbuild.py` + `tex/main.tex` (XeLaTeX); `build.py` (WeasyPrint) остаётся запасным путём и даёт около 598 страниц из-за другой вёрстки, поэтому сравнивать числа страниц между сборщиками нельзя. Главы 45–54 в готовой книге вынесены в отдельную часть VII «Архитектуры и код» (в `book.yaml`), а не в части I и V, как предполагал первоначальный план: так линейный порядок PDF не разрывает практику между теорией и разбором кода.

### Новые главы (добавить в `book/src/` и `book/book.yaml` при написании)

| Файл | Глава | Статус |
|---|---|---|
| `src/45-rl-intro.md` | 45. Обучение с подкреплением: введение для decision-моделей | draft, below target |
| `src/46-qwen35.md` | 46. Qwen 3.5: устройство backbone для Kev | draft, below target |
| `src/47-deltanet.md` | 47. Рекуррентные сети, linear attention и DeltaNet | draft, below target |
| `src/48-kev-code.md` | 48. Kev: устройство decision-модели в коде | draft, below target |
| `src/49-tev-architecture.md` | 49. Tev: архитектура и продуктовая модель | draft, below target |
| `src/50-tev-code.md` | 50. Tev: устройство кода и обучение | draft, below target |
| `src/51-laya-architecture.md` | 51. Laya: архитектура encoder decision model | draft, below target |
| `src/52-laya-code.md` | 52. Laya: устройство кода, fast path и интеграция | draft, below target |
| `src/53-open-llms.md` | 53. Открытость LLM: веса, код, данные и воспроизводимость | draft, below target |
| `src/54-open-encoders.md` | 54. Открытые энкодеры: BERT-style модели и полный разбор | draft, below target |

Примечание по нумерации: проход по нумерации сделан. Части и порядок глав задаёт `book.yaml`, `tex/main.tex` генерируется из него. Главы 45–54 идут в части VII, приложения A–H — после неё. Свободных номеров в диапазоне 1–54 нет; новая глава получает следующий номер и добавляется в конец своей части, а не в середину.

### Глава 2: каталог

Глава строится вокруг одной сводной таблицы и восьми коротких профилей. Состав:

1. **Сводная таблица** — модель, вендор, база, размеры, параметры, квантизация, контекст, модальность, лицензия,
   лимит вариантов. Источник: `ollama list` + `ollama show <model>` на машине с каталогом (снимок 2026-12-10,
   Ollama 0.40.21), плюс страницы моделей на ollama.com для лицензий и баз.
2. **Профили** — по одному абзацу на модель: кто сделал, на чём обучена, чем отличается, где сильна, где ломается.
3. **Бенчмарки** — JevBench у Kev, 13 публичных наборов Bespoke Labs у Nimble/Tev1, Jev Decision Index 0.2.1/0.3.2 у
   d1/d3, 11 наборов Perplexity у pplx-decider, Decision Index и Typesafe Evals у Clef. Отдельный раздел о том,
   почему эти числа нельзя ставить в одну колонку: разные наборы, разные метрики (точность / macro-F1 / выбор
   уровня), micro vs macro, эффект квантизации.
4. **Скорость** — опубликованные замеры вендоров (с указанием железа) и локальный замер `ollama_probe.py` на
   CPU-only контейнере; почему задержка на ноутбуке не переносится на сервер.
5. **Данные обучения** — открытые рецепты Tev1 (37 840 примеров, таблица источников), контрастивные пары Nimble,
   RLCD и ECE у Laya, человек-разметка, закрытые корпуса у остальных.
6. **Как выбрать** — таблица «ограничение → модель»: только текст, картинки, аудио, 16 языков, 421M на edge,
   255 вариантов, 64K контекст, открытые данные.

Снимок каталога фиксируется в тексте: количество тегов и размеры меняются, а выводы «кто меньше/быстрее» — нет.

#### Инвентарь: что установлено (снимок 2026-12-10)

Десять тегов, десять моделей, восемь команд. Эти строки — фактическая база главы; они же попадают в сводную
таблицу 2.2. Источник: `ollama list` + `ollama show <model>` (Ollama 0.40.21).

| Тег | Вендор | База | Параметры | Квант. | Файл | `num_ctx` | Вход | Лицензия |
|---|---|---|---:|---|---:|---:|---|---|
| `kev:latest` | Jared Palmer | Qwen3.5 | 9.0B | Q4_K_M | 5.6 ГБ | 73 728 | текст | Apache-2.0 |
| `nimble` | Bespoke Labs | Qwen3.5 | 9.0B | Q8_0 | 9.5 ГБ | 8 194 | текст | Apache-2.0 |
| `tev1:0.8b` | Together AI | Qwen3.5 | 772M | Q8_0 | 833 МБ | 8 192 | текст | Apache-2.0 + MIT |
| `clef` | Cloudflare | Qwen3.8 | 27.0B | Q4_K_M | 20 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `clef-flash` | Cloudflare | Qwen3.5 | 9.1B | Q8_0 | 10 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `d3` | vLLM Semantic Router | Qwen3.5 | 4.8B | Q8_0 | 5.8 ГБ | 4 096 | текст, изображения | Apache-2.0 |
| `pplx-decider` | Perplexity | Qwen3.8 | 26.9B | Q4_K_M | 17 ГБ | 16 384 | текст, изображения | Apache-2.0 |
| `d1` | Liquid AI | LFM2.5-VL | 2.7B | Q8_0 | 3.7 ГБ | 16 384 | текст, изображения | LFM Open License |
| `d1-omni` | Liquid AI | LFM2.5-Encoder | 380M | Q8_0 | 849 МБ | 16 384 | текст, изображения | LFM Open License |
| `laya` | Convai | ModernBERT-large | 421M | BF16 | 844 МБ | 512 | текст | Apache-2.0 |

Замер `ollama_probe.py` на CPU-only контейнере (2 vCPU, 12 ГБ RAM) покрывает четыре тега из десяти — `laya`,
`tev1:0.8b`, `d1-omni`, `d1`; остальные в память не влезают, и в главе это сказано прямо, а не замаскировано.
Результат лежит в `book/data/ollama-probe.json` и `book/data/ollama-probe.md`.

## 4. Математическое содержание (глава 4 + врезки)

Глава 4 — развёрнутая теория (целевой объём ~16 стр., вдвое больше прежней версии). Она должна читаться инженером
без матбэкграунда, но быть достаточно точной, чтобы по ней можно было понимать метрики, loss и отчёты Kev.

### 4.1 Стиль формул (главное — PDF)

Проблема: в сыром Markdown формулы в `$...$`/`$$...$$` выглядят плохо и не объясняют смысл символов. Решение — двойное
представление: LaTeX-нотация в исходнике + читаемая карточка в PDF.

- **Исходник:** формулы пишем в LaTeX-совместимой нотации (`$...$`, `$$...$$`), чтобы их можно было проверить в
  MathJax/Markdown preview. MathJax — ориентир совместимости, но не runtime для PDF.
- **PDF:** `book/build.py` получает препроцессор формул перед Markdown-рендером. Предпочтительный путь: преобразовать
  LaTeX в MathML/статический HTML (`latex2mathml`/аналог) и встроить в HTML; допустимый fallback — `<pre class="math">`
  с Unicode/ASCII-формулой плюс исходный LaTeX в `data-latex` атрибуте. Никакого JavaScript в WeasyPrint.
- **Карточка формулы:** каждая важная формула оформляется блоком:
  - название («Формула Байеса», «Negative log-likelihood»);
  - сама формула;
  - расшифровка символов;
  - маленький числовой пример;
  - строка «Где в Kev»: поле/функция/метрика (`report.json -> nll_mean`, `train.py -> cross_entropy`, и т.п.).
- **Длинные выкладки:** только пошагово. Пример: не одна строка с длинной суммой, а таблица подстановки значений
  (`z_i`, `exp(z_i)`, `p_i`) и 2–4 нумерованных шага.
- **Текстовое чтение:** после каждой display-формулы одна фраза обычным языком («NLL — это штраф, который растёт,
  когда модель даёт маленькую вероятность правильному ответу»).

### 4.2 Содержание главы 4

1. **События и условная вероятность.** Пространство исходов, событие, пересечение/дополнение, условная вероятность
   `P(A|C)`, независимость. Пример: fraud review (`F` — мошенничество, `S` — сигнал от правила). Сразу оговорка: Kev не
   строит байесовскую posterior over parameters.
2. **Формула Байеса и байесовский вывод.** `posterior ∝ likelihood × prior`; evidence/normalization; prior/posterior/
   likelihood/posterior predictive простым языком. Числовой пример с базовой ставкой (редкий fraud). Показать, как
   posterior обновляется после второго сигнала. Отдельный блок: байесовский вывод о событии/гипотезе ≠ байесовская
   нейросеть. Kev выдаёт модельную оценку `p(y|x)`, а не posterior over weights.
3. **Случайные величины и распределения.** Bernoulli/categorical, ожидание, дисперсия, почему confidence — не дисперсия.
   Логиты как ненормированные scores; softmax как отображение в simplex.
4. **Softmax, температура, log-sum-exp.** `softmax(z)_i`, температурное масштабирование, числовая таблица для 3–4
   опций, почему T не меняет argmax, но меняет NLL/Brier/ECE; численная стабильность через log-sum-exp.
5. **Энтропия, cross-entropy, KL, NLL (подробно).**
   - `H(p)`, `H(p,q)`, `KL(p||q)`, `NLL = -log p_model(y|x)`.
   - Почему для one-hot цели `CE = NLL`.
   - Почему минимизация NLL эквивалентна maximum likelihood.
   - Разложение `H(p,q)=H(p)+KL(p||q)` и что оно значит для обучения.
   - Как NLL наказывает уверенную ошибку (таблица: `p(correct)=0.99/0.8/0.5/0.1/0.01`).
   - Где в Kev: training loss в `kev/train.py` (cross-entropy по pointer logits), `nll_mean`/`log_loss` в
     `kev/metrics.py` и `report.json`; связь с calibration temperature.
   - Перевод в биты/наты (`log2` vs `ln`) и почему важно не сравнивать смешанные единицы.
6. **Оценивание.** Выборка, LLN, CLT, стандартная ошибка, доверительный интервал для accuracy; почему 656 вопросов дают
   ±~1.7 п.п., а 89 — ±~6 п.п.; зависимые наблюдения и clustered bootstrap.
7. **Алгоритмы сэмплирования.**
   - **Выбор ответа:** argmax vs categorical sampling; когда sampling уместен (шахматы/разнообразие), когда опасен
     (детерминированный decision API).
   - **Temperature/top-k/top-p:** показать на одном распределении; объяснить, что top-k/top-p меняют поддержку
     распределения, а температура — резкость.
   - **Gumbel-max trick** (интуиция): categorical sampling как argmax(`log p + g`).
   - **Monte Carlo:** оценка ожидания через среднее сэмплов.
   - **Bootstrap resampling:** record-clustered bootstrap, 2,000 ресэмплов, seed 0; paired vs unpaired.
   - **Stratified / importance sampling (обзорно):** зачем нужны, когда простой Monte Carlo шумный.
   - **Seed и воспроизводимость:** один seed не делает сравнение честным, если поменялся набор данных.
8. **Proper scoring rules.** Brier, log loss/NLL, почему accuracy — не proper rule; ECE как binning-эвристика и её
   смещение; reliability diagram.
9. **Селективное предсказание.** Coverage@error, AURC, confident error rate; выбор порога по calibration/development,
   не по test.
10. **Чего здесь нет.** Полный Bayesian neural network posterior, MCMC, variational inference, measure theory — только
    ссылки для дальнейшего чтения.

Врезки в прикладных главах: KL/RPS/perm-KL в 39; bootstrap и мощность в 41; температура и OOF в 28; sampling в 20/45;
NLL в 14/27/28.

### 4.3 Подробное объяснение masking (главы 5 и 10)

Это обязательный учебный блок, не один абзац.

- **Обычное causal LM masking:** нижнетреугольная маска; токен `t` видит `<=t`; используется для next-token prediction.
  Показать маленькую матрицу 6×6.
- **Почему этого мало для decision-модели:** варианты ответа не должны подглядывать друг в друга; вопрос B не должен
  менять скрытое состояние вопроса A; state не должен «видеть будущее» из branches.
- **Block-causal mask в Kev:** packed последовательность = `[state] + [q1 branch] + [q2 branch] + ...`; разрешено
  внимание внутри state causal, внутри своей branch causal, `<decide>` видит свой вопрос и option spans; option spans
  изолированы от других branch; state не видит branch tokens. Дать таблицу «кто кого видит».
- **Prefix + branches:** state prefix считается как общий контекст; каждая question branch — отдельный хвост. Для
  attention-only packed pass это выражено маской; для hybrid/row form — отдельными rows, где row = `state + branch`.
- **Branch isolation:** защита от утечки между вопросами и от позиционных артефактов.
- **Option isolation:** опция не видит текст других опций; `decide` видит boundary/представления опций по правилам маски.
- **Почему hybrid/DeltaNet требует row form:** recurrent/linear-attention слой несёт состояние по последовательности и
  не эквивалентен произвольной block-causal маске packed batch; поэтому `kev.model.is_hybrid` ведёт в row path.
- **Код для главы 10/48:** `kev/model.py` — `encode`, `branch_mask`/packed mask construction, `rows_form`,
  `forward_rows_batch`, `logits_rows`; комментарии в каждом сниппете объясняют смысл строк.

## 5. Практические артефакты

- Полные примеры кода лежат в `book/code/` и **включаются в главы из файлов**, а не копируются в Markdown. Один
  источник — примеры не разъедутся с текстом.
- `book/code/python/`: `first_request.py` (SDK), `ollama_probe.py` (замер каталога), `decoder_decision.py` и
  `encoder_decision.py` (глава 32), `tiny_decision.py` (глава 24, CPU, без загрузок).
- `book/code/python/ollama_probe.py` + `book/data/ollama-probe.json`: один запрос, все установленные decision-модели,
  латентность и точность на 10 строках `smoke-v1` (список вариантов урезан до 25, чтобы прошли модели с лимитом 26).
  Глава 2 цитирует этот файл; скрипт перезапускается при изменении каталога или машины.
- Шахматы, delta-обучение и serving-клиент живут **листингами в главах 20, 34–35 и 22**; отдельных каталогов
  `book/code/chess`, `book/code/finetune`, `book/code/serving` нет. Если понадобится запускаемый harness, он
  добавляется туда же, в `book/code/python/`, а не в новый каталог.
- Каждая глава заканчивается упражнениями; к части IV — чек-лист «готов ли ваш датасет».

## 5.1 Визуальный материал (обязательно)

Книга не должна быть «стеной текста». Для каждой крупной главы планируется минимум 2 визуальных элемента (диаграмма,
схема, таблица-плакат, график, фотография/скриншот), а для архитектурных глав (5,10,11,46–50) — 4–6.

**Типы визуалов:**
- **Схемы/диаграммы (SVG из `.dot`/matplotlib):** поток `record → encode → forward → pointer → answers`; causal LM mask vs block-causal mask; prefix+branches/branch isolation/option isolation; packed vs row form; архитектура Kev/Tev/Laya/Qwen; карта loss/метрик; serving pipeline; training loop; дерево решений «какую архитектуру выбрать».
- **Графики:** reliability diagram, coverage-risk/AURC, bootstrap distribution, NLL/Brier trade-off, latency/VRAM по моделям.
- **Таблицы-плакаты:** «кто кого видит» (mask visibility matrix), сравнение Kev vs Tev vs Laya, API contract cheat sheet.
- **Фотографии/скриншоты (растровые, с подписью и источником):** скриншоты Ollama/TypeSafe playground/терминала; фото/рендер GPU или сервера только если с лицензией/собственный; скриншоты страниц моделей Hugging Face/Ollama; для Laya/Tev — изображения из их репозиториев/README (с attribution) там, где лицензия разрешает. Каждый растровый внешний asset хранить в `book/assets/photos/` с файлом `SOURCE.md` (URL, автор/проект, лицензия, дата).
- **Сниппеты кода как «фигуры»:** ключевые сниппеты оформлять как листинги с подписью, номером и ссылкой на файл/ревизию; длинные листинги — в `book/code/`/приложение, в тексте — 20–60 строк.

**Правило:** визуал должен объяснять идею, а не украшать. У каждой фигуры — подпись, что на ней видно и какой вывод
читатель должен сделать.

## 5.2 Внешние репозитории (клонировать в работу над книгой)

Для архитектурных глав недостаточно описания «по памяти»: перед написанием глав 46/47/49/50 клонировать/обновить
репозитории и ссылаться на конкретные файлы и ревизии.

```bash
mkdir -p book/external
git clone --depth 1 https://github.com/togethercomputer/tev1 book/external/tev1
git clone --depth 1 https://github.com/nandhakishorm/laya book/external/laya
git clone --depth 1 https://github.com/QwenLM/Qwen3.8 book/external/Qwen3.8
# опционально для референсной реализации Qwen3.5:
git clone --depth 1 https://github.com/huggingface/transformers book/external/transformers
```

- `book/external/` добавить в `.gitignore` (или хранить как pinned manifests с commit SHA), чтобы не тащить чужие репозитории в git книги.
- В тексте указывать `repo@commit:path`.
- Сниппеты в книге должны соответствовать клонированной ревизии; при обновлении ревизии — перепроверить листинги.
- Для Qwen3.5/Qwen3.8 дополнительно фиксировать ссылки на Hugging Face model card/config (`config.json`, `generation_config.json`, `modeling_*.py`, tokenizer/chat template) с revision SHA.

## 6. Rounds и PLAN (приложение E)

Коротко, но по делу:

- зачем регистрировать раунд до обучения и чтения;
- как устроен `experiments/rounds/r<N>.json`: studies, arms, parents, reads, rule, confirmation;
- как читать `runs/r<N>-readout/round<N>.json` и `r<N>-verdict`;
- paired record-clustered bootstrap: что такое «кандидат минус родитель» и почему критерии на границах интервалов;
- guards, sized-to-suite, test-once, «served against served»;
- архивный тег `research-archive-2026-09-24` и `KEV_ROUNDS_ROOT`;
- как воспроизвести read-out: `uv run python -m kev.rounds readout <spec>`;
- как читать PLAN.md: findings с evidence, negative results, «Next»;
- чего нельзя делать: читать test повторно, тренировать на eval-only, публиковать без Jared.

## 7. Структура репозитория

```
book/
  PLAN.md                    # этот файл
  AUTHORING.md               # контракт для авторов глав
  book.yaml                  # метаданные, порядок глав, версия
  src/
    00-preface.md
    01-decision-models.md
    ...
    50-laya.md               # новые planned главы
    appendix-a-api.md
    ...
    appendix-g-hardware.md
    appendix-h-references.md
  code/
    python/                  # first_request, ollama_probe, decoder_decision, encoder_decision
    chess/
    finetune/
    serving/
  data/                      # ollama-probe.json/.md
  assets/
    diagrams/*.dot           # Graphviz → SVG
    figures/                 # matplotlib/plotly exports (PNG/SVG)
    photos/                  # скриншоты/фото с SOURCE.md (лицензия/атрибуция)
    screenshots/
  external/                  # gitignored clones: tev1, laya, Qwen3.8, transformers
  theme/book.css             # A4, шрифты, колонтитулы, врезки, formula cards
  fonts/                     # Liberation Serif/Sans/Mono
  build.py                   # Markdown → HTML → PDF (+ formula preprocessor)
  tests/test_book_code.py    # Tier A: примеры без весов
  out/kev-book.pdf           # gitignored
```

Сборка:

```bash
# --no-project обязателен: без него uv ставит зависимости проекта (torch, CUDA) — это 50 минут
uv run --no-project --with weasyprint --with markdown-it-py --with pygments --with pyyaml \
  python book/build.py
uv run --no-project --with pytest python -m pytest book/tests -q
```

`build.py`: нумерация глав, TOC с номерами страниц (`target-counter`), колонтитулы, подсветка Pygments, врезки
«Совет / Ловушка / Под капотом», подписи, проверка битых ссылок и «сиротских» заголовков.

## 8. Проверка кода

- **Tier A (CI, CPU):** схемы API, `api.to_record`, разбор ответов, метрики на сохранённых `rows.json`, примеры без
  весов. Запускается в `book/tests`.
- **Tier B (локально, 0.8B):** `Checkpoint`, `smoke-v1`, prefix cache, MLX/torch parity, HTTP-примеры против
  локального сервера.
- **Tier C (GPU/Modal):** delta training 4B, опционально full-weight 27B, serving benchmark. Скрипты и ожидаемые
  выводы — в `book/code/`; прогон фиксируется в книге (команда, GPU, время, стоимость, git-коммит).

Правила:
- числа в тексте — только из `runs/*/report.json` или `docs/claims.json`; для книги добавляем `book/claims.json` и
  проверку `scripts/verify_claims.py`-совместимым способом;
- в предисловии — пин коммита и ревизий чекпоинтов;
- Tier A обязателен перед каждой сборкой PDF.

## 9. Визуальный язык

- A4, поля 22/20 мм, основной текст 10.5–11 pt Liberation Serif; код Liberation Mono 8.5–9 pt.
- Палитра как в `scripts/chartstyle.py`: чёрный текст, серые линии, один акцент.
- Много визуала: минимум 2 фигуры на главу, 4–6 на архитектурные главы (4,5,10,11,46–50). Текст объясняет фигуру, фигура закрепляет текст.
- Graphviz (`dot` установлен): поток данных, packed vs rows, serving-батчинг, training pipeline, цикл шахматной
  партии, схема раунда, causal mask vs block-causal mask, prefix+branches, архитектуры Tev/Laya/Kev/Qwen.
- Графики: существующие `docs/kev-family.png`, `kev-benchmark*.png` + новые matplotlib-графики калибровки,
  reliability diagrams, NLL/confidence histograms, bootstrap distributions (генерируются из `rows.json`/reports).
- Фотографии/скриншоты: терминал/Playground/Ollama/HF model cards, фото оборудования только собственные или с
  лицензией; внешние изображения — с attribution в `book/assets/photos/SOURCE.md`.
- Кодовые листинги: 20–60 строк, с подписью `файл:строки`, комментарием назначения и ссылкой на commit/revision.
- Врезки: «Под капотом» (ML-читателю), «Практика» (команды), «Ловушка» (реальные ошибки из репозитория), «Формула» (карточка).

## 10. GPU: когда и зачем

**Для вёрстки и Tier A/B GPU не нужен.** Части I–III, каркас, вёрстка, Tier A и Tier B на 0.8B пишутся и
проверяются без него.

GPU понадобится, когда дойдём до **главы 34 (delta-обучение Kev)**. К этому моменту будет готово:

1. датасет и split (главы 23 и 26), скрипт обучения и ожидаемая схема `result.json`;
2. точная команда, `--init_from`, lr, replay, batch/accum, оценка времени и стоимости;
3. список прогонов: обязательный — delta Kev-4B на support-workload (H100, ~15 мин, ~$1–3); опциональные —
   full-weight 27B (8×H200, глава 35) и serving benchmark (глава 22);
4. чек-лист «что записать»: GPU, git-коммит, время, стоимость, `report.json`, `rows.json`, температура.

Сигнал будет такой: «Нужен GPU: глава 34, H100, ~15 минут, бюджет ~$3». Тогда подключаешь GPU (Modal или локальный
CUDA), я запускаю, записываю результаты в книгу и продолжаю.

Пока GPU нет — можно сделать всё остальное, включая шахматы на CPU (0.8B) и все примеры API.

## 11. Порядок работ

1. **Каркас и сборка** — `book/`, CSS, TOC, первая глава, PDF end-to-end; проверить кириллицу и шрифты.
2. **Части I–II** — теория, вероятность, внутренности; диаграммы и глоссарий параллельно.
3. **Часть III** — API, Python, рецепты, шахматы, деплой; Tier A и Tier B на 0.8B.
4. **Часть IV** — данные и дообучение; здесь запрашивается GPU (глава 34), затем калибровка и сквозной проект.
5. **Части V–VI и приложения** — готовые модели, справочники, troubleshooting, rounds/PLAN.
6. **Редактура и вёрстка** — единый голос, ссылки, page count, финальный PDF.

## 12. Критерии готовности

- PDF не меньше 100 страниц; фактическая сборка XeLaTeX — 523 страницы, ориентир 500–540. Все ссылки живые, TOC и номера страниц корректны.
- Tier A зелёный; Tier B пройден на 0.8B; Tier C записан с провенансом. На 13 декабря 2026 `book/tests` ещё нет: Tier A не автоматизирован, проверка примеров ручная.
- Каждая глава имеет цель, примеры и упражнения; ни одного числа без источника.
- В каждой крупной главе есть минимум 2 визуала; в архитектурных главах (4,5,10,11,46–52) — 4–6 визуалов/листингов.
- Для Tev и Laya есть по две главы: архитектура/продуктовая модель и устройство кода/обучение/fast path; сниппеты взяты из клонированных репозиториев и проверены на ревизию.
- Для Kev сниппеты взяты из этого репозитория и содержат комментарии в коде.
- Формулы в PDF читаемы (карточка + рендер/fallback), а не «сырая LaTeX-строка».
- Книга не дублирует README: README — быстрый старт, книга — обучение и понимание.
- Предисловие фиксирует версию `kev` и чекпоинтов.

## 13. Риски

| Риск | Снятие |
|---|---|
| Нет LaTeX | WeasyPrint (согласован), проверка в шаге 1 |
| Кириллица в PDF | Liberation шрифты уже есть; проверить встраивание на первой сборке |
| Примеры устаревают | include из файлов + Tier A в CI + пин коммита |
| Нет GPU вовремя | Tier B на 0.8B; GPU только для главы 25, сигнал заранее |
| «Вода» на 190 страниц | код-первый стиль, упражнения, запрет пересказа README, контроль по главам |
| Расхождение с репозиторием | ссылки на файлы-источники; `test_conventions` и `verify_claims` — арбитры |
