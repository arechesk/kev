# Таблица suites и data policy

Suite в Kev — это замороженный набор записей с манифестом. Манифест фиксирует, какие partition-файлы входят в набор, их `sha256`, количество записей, допустимые источники и ограничения по контексту. Код, который работает с suites: `kev/suite.py` (загрузка, проверка, зеркала, UTF-8/LF), `kev/data.py` (источники и политика trainable/eval-only), `tests/test_conventions.py` (правила на private mirrors и claims).

Главная операционная идея простая: frozen suite — это контракт на данные. Если partition изменился, его hash не совпадёт с manifest; если eval-only набор попал в обучение, это ошибка процесса, а не «вариант эксперимента».

## B.1 Формат suite

Типичный каталог suite выглядит так:

```tree
evals/<version>/<name>/
  manifest.json
  train.jsonl          # может отсутствовать для eval-only suite
  calibration.jsonl
  development.jsonl
  test.jsonl
```

Имена partition фиксированы в `kev/suite.py`: `train`, `calibration`, `development`, `test`. Загрузка идёт через `load_split(directory, split, allow_test=False)`:

- неизвестный split → ошибка;
- `test` без `allow_test=True` → ошибка (`locked test requires explicit --allow-test; never use it for search`);
- отсутствующий partition может быть скачан из mirror;
- после скачивания/чтения проверяются `sha256` и число записей из manifest.

Контекст кодирования, который manifest записывает в поле `context`, задаётся в `kev/suite.py`:

| Поле | Значение | Смысл |
|---|---:|---|
| `max_state` | 384 | Лимит state-токенов для training context. |
| `max_branch` | 1024 | Лимит токенов одной вопросной ветки. |
| `max_packed` | 2048 | Лимит packed-записи (state + все ветки). |
| `truncate` | false | Переполнение — ошибка/отбраковка, а не молчаливое усечение. |
| `admission_branch_headroom` | 64 | Запас при admission, чтобы варианты с дополнительной опцией (`none`, distractor) тоже укладывались. |

Для eval-only suite, замороженных «как опубликованы», `SERVING_CONTEXT` допускает более длинные поля: state 8192, branch 8192, packed 16384, тоже без truncation.

> **Ловушка.** `allow_test=True` в API — это техническая возможность, а не разрешение на подбор. В research-протоколе test читают один раз на выбранного кандидата. Обычная разработка и подбор гиперпараметров идут по `development`.

## B.2 Partition'ы и их роль

| Partition | Для чего используется | Кто его читает |
|---|---|---|
| `train` | Обучение, replay, построение training corpus | `kev.train`, `kev.experiment`, builders |
| `calibration` | Подбор температуры / калибровочные отчёты | calibration scripts, experiment flows |
| `development` | Выбор кандидата, сравнения, регрессии | `kev.benchmark`, `kev.rounds`, исследовательские отчёты |
| `test` | Одноразовое подтверждение | benchmark/round confirmation с явным `--allow-test` |

Не у каждого suite есть все четыре partition'а. Eval-only наборы обычно не содержат `train`. Private held-out наборы могут публиковать только manifest.

## B.3 Зеркала и доступ

`kev/suite.py` использует два уровня зеркал:

| Случай | Где лежат данные | Как получить |
|---|---|---|
| Public suite, большой partition не в git | Hugging Face dataset `jaredpalmer/kev-suites`, ревизия `SUITES_REVISION` в `kev/suite.py` | `load_split()` скачает и проверит hash; можно также заранее сделать `hf download`. |
| Private held-out suite | Dataset из `manifest["mirror"]` (`jaredpalmer/kev-private-evals` или `jaredpalmer/kev-private-train`) | Нужен доступ и `hf auth login`/`HF_TOKEN`; иначе `PermissionError`. |

`SUITES_REVISION` в текущем коде: `a88f56db5341397299137cb68775c2ea6e3f68cb`. Для private mirror manifest фиксирует собственную ревизию mirror.

Правило из `tests/test_conventions.py`: если manifest объявляет private mirror, partition-файлы не должны быть закоммичены в git. В репозитории могут быть только manifest и мелкие файлы, не раскрывающие held-out/test данные.

## B.4 Таблица актуальных suite

Ниже — suites, которые реально видны в `evals/` на текущем checkout. Колонки «train/cal/dev/test» отражают наличие partition'ов в manifest. Если partition в manifest не объявлен, в таблице стоит `—`.

| Suite | Назначение | train | cal | dev | test | Trainable/eval-only | Доступ |
|---|---|---:|---:|---:|---:|---|---|
| `evals/v7/decision-v7` | Основной release recipe для 0.8B/4B/9B | — | — | — | — | trainable: agnews, amazon, banking77, boolq, dbpedia14, imdb, mnli, sst5, trec, yelp, legacy_policy, compositional; eval-only: mmlu, emotion, tweet_offensive, qnli, paws, sciq, contrastive, legacy_holdout, composition_holdout | public manifest; partitions по mirror/public flow |
| `evals/v8/decision-v8` | Следующая версия decision suite | — | — | — | — | trainable: как v7; eval-only: как v7 | public manifest |
| `evals/v4/transfer-v4` | OOD transfer: held-out sources + short-state guard | — | — | — | — | eval-only only: mmlu, emotion, tweet_offensive, qnli, paws, sciq, contrastive, legacy_holdout, composition_holdout | eval-only |
| `evals/v9/transfer-v9` | Расширенный OOD transfer: MMLU-Pro, buried states, unknowable | — | — | — | — | eval-only only: v4 sources + mmlu_pro, buried, unknowable, unknowable_control | eval-only |
| `evals/round3/decision-r3` | Decision suite с night2/date/unknowable calibration-aware данными | — | — | — | — | trainable включает public + legacy_policy/compositional + night2_dates/unknowable*; eval-only как v7 | public manifest |
| `evals/round3/transfer-r3` | Калибровочный/short-state guard transfer | — | — | — | — | eval-only: mmlu, emotion, tweet_offensive, qnli, paws, sciq, legacy_holdout, composition_holdout, unknowable, unknowable_control | eval-only |
| `evals/smoke-v1` | Минимальный sanity-check suite | — | — | — | — | manifest без явных trainable/eval-only списков | local smoke |
| `evals/hard-v1` | Сложные long-policy/tradeoff/probability/multi-hop/temporal/judge/ambiguous задачи | — | — | — | — | trainable: hard_* families; eval-only sources пусто | trainable; train partition не в git, воспроизводится builder'ом |
| `evals/devtools-v1` | Coding/devtools задачи: review, commit, aegis, flake tests + eval-only when2call/prompt_injection | — | — | — | — | trainable: codereviewer, commitpackft, aegis, flakeflagger; eval-only: when2call, prompt_injection | mixed |
| `evals/documents-v1` | Документные CFPB-задачи | — | — | — | — | trainable: cfpb | train partition не в git; текст public, но mirror не обязателен |
| `evals/documents-v2` | Held-out document test suite | — | — | — | — | trainable по manifest: cfpb, но набор используется как private held-out test | private mirror `jaredpalmer/kev-private-evals@a54a79c...` |
| `evals/breadth-v1` | Широкий eval-only breadth набор | — | — | — | — | eval-only: musr, sata_bench, chessbench, contractnli, hellaswag, clinc150, sgd, bright, bfcl, toolret, apibank, routerbench, humicroedit, cfcolor | private mirror `jaredpalmer/kev-private-evals@aeaaed0...` |
| `evals/sft-v1` | Большой private SFT corpus для Kev-27B | — | — | — | — | trainable: большой список public + hard + synthetic-v1 + night2 + longstate; eval-only пусто | private mirror `jaredpalmer/kev-private-train@119c1e7...`; только manifest public |
| `evals/external/scienthoon-v1` | Внешний eval-only набор | — | — | — | — | eval-only: scienthoon | external |
| `evals/external/semif-v1` | Внешний eval-only набор | — | — | — | — | eval-only: semif_authored, semif_perturbation | external |
| `evals/external/typesafe-v1` | Внешний eval-only набор | — | — | — | — | eval-only: typesafe | external |
| `evals/external/wanli-v1` | Внешний eval-only набор | — | — | — | — | eval-only: wanli | external |
| `evals/external/wanli-v2` | Внешний eval-only набор (v2) | — | — | — | — | eval-only: wanli | external |

Пустые колонки partition в таблице — следствие того, что в текущем checkout manifest доступен, но сами partition-файлы могут быть не материализованы локально или не перечислены как локальные файлы. Это нормальное состояние для больших public и private suites: manifest определяет истину, а `load_split()` материализует partition по требованию.

## B.5 Что нельзя смешивать

Правила из `AGENTS.md` и кода важнее удобства:

- `breadth-v1`, `transfer-*`, `documents-v2`, `external/*` и JevBench — eval-only; их нельзя включать в training corpus.
- `hard-v1` и `documents-v1` — training data, но их train partitions не лежат в git в обычном виде; для hard-v1 builder воспроизводит данные, documents-v1 — public CFPB text.
- `sft-v1` — private training corpus: manifest public, partitions в private mirror.
- Любой новый набор — новая версия каталога. Frozen files не переписываются на месте.

Проверка перед обучением:

```bash
# посмотреть manifest и политику
sed -n '1,160p' evals/v7/decision-v7/manifest.json

# загрузить partition через канонический код (проверит sha256/count)
uv run python -c "from kev.suite import load_split; rows=load_split('evals/v4/transfer-v4','development'); print(len(rows))"

# тест читается только явно
uv run python -c "from kev.suite import load_split; rows=load_split('evals/v4/transfer-v4','test', allow_test=True); print(len(rows))"
```

## B.6 Как читать manifest при ревью

При ревью PR с данными проверяйте не только содержимое JSONL, но и метаданные:

1. `version` и путь каталога совпадают с intent изменений.
2. `trainable_sources` не пересекаются с eval-only/held-out.
3. У suite есть `selection`/`objective`/контекстные поля, если это frozen benchmark suite.
4. Для private mirror partition-файлы не закоммичены.
5. Для public больших partition’ов после freeze выполнен upload в `jaredpalmer/kev-suites`, а `SUITES_REVISION` обновлён.

> **Практика.** Если вам нужно «просто добавить пару примеров» в существующий frozen suite, почти всегда правильный ответ — сделать новую версию suite. Перезапись старой версии ломает смысл sha256 и делает старые отчёты несопоставимыми.

## Упражнения

1. Откройте `evals/v9/transfer-v9/manifest.json` и выпишите, чем его eval-only sources отличаются от `v4/transfer-v4`.
2. Найдите в `kev/suite.py` проверку `allow_test`. Объясните, почему она находится в loader, а не только в CLI.
3. Для `documents-v2` и `sft-v1` проверьте, какие mirror'ы объявлены и почему partition-файлы не должны лежать в git.
4. Сравните training context (`CONTEXT`) и serving context (`SERVING_CONTEXT`). Какой риск появился бы, если бы admission делался по serving context?
5. Возьмите любой eval-only suite и попробуйте мысленно спроектировать эксперимент, который случайно использует его в train. Какой код должен это поймать?
