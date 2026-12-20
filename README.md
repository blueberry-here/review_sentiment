# Review Sentiment — определение тональности отзывов

Курсовой проект по дисциплине «Операционализация моделей машинного обучения».

**Задача:** по тексту отзыва на женскую одежду и аксессуары (русский язык) определить тональность:
`negative` / `neutral` / `positive`.
**Модель:** TF-IDF + логистическая регрессия (scikit-learn), выбрана из 5 экспериментов, учёт — MLflow.
**Сервис:** FastAPI (`/health`, `/predict`, `/docs`) в Docker-контейнере; дополнительно — CI (GitHub Actions) и веб-интерфейс (Streamlit).

![Архитектура](docs/architecture.svg)

```mermaid
flowchart LR
  RAW[(raw CSV)] --> PREP[sentiment.data]
  PREP --> DS[data/processed v1,v2]
  PREP --> MAN[data_manifests/*.json]
  DS --> TRAIN[sentiment.train]
  CFG[configs/config.yaml + .env] --> TRAIN
  TRAIN <--> MLF[(MLflow)]
  TRAIN --> ART[models/model.joblib + model_meta.json]
  ART -- volume /models --> API[Docker: FastAPI /health /predict /docs]
  API --> UI[Streamlit UI / curl / smoke_test]
  GH[GitHub Actions] -. lint, tests, docker build, smoke .-> API
```

## Требования к окружению

| Что | Версия |
|---|---|
| Python | 3.12 (поддерживается `>=3.11,<3.13`; `uv` скачает сам) |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | 0.11.x |
| Docker (+ Compose v2) | любой современный Docker Desktop / Engine |
| Git | любой |

## Быстрый старт

```bash
# 1. Клонирование и переход в нужную версию
git clone https://github.com/blueberry-here/review_sentiment.git
cd review-sentiment
git checkout v1.0.0

# 2. Восстановление окружения и запуск тестов
uv sync --frozen --extra train --group dev
uv run pytest --cov

# 3. Подготовка конфигурации
cp .env.example .env

# 4. Подготовка данных и обучение
# ВАЖНО: положите файл women-clothing-accessories_3-class_balanced.csv в папку data/raw/
uv run python -m sentiment.data
uv run python -m sentiment.train

# 5. Запуск сервиса в Docker
# ВАЖНО: запустить в отдельном окне терминала!
docker compose up --build

# 6. Проверка работы сервиса (в новом окне терминала)
python scripts/smoke_test.py --url http://localhost:8000

# 7. Пользовательский интерфейс
$env:API_URL="http://localhost:8000"
uv run --extra ui streamlit run ui/app.py
```

## Восстановление зависимостей

* Зависимости описаны в `pyproject.toml`, точные версии — в `uv.lock`; Python — `.python-version`.
* `uv sync --frozen` ставит ровно версии из lock-файла (флаг `--frozen` запрещает их менять).
* Группы: базовые (инференс), `--extra train` (pandas, MLflow), `--extra ui` (Streamlit), `--group dev` (pytest, ruff).
* Обновить lock-файл (нужен интернет): `uv lock`, затем закоммитить `uv.lock`.

## Конфигурация и секреты

* Формат — YAML: `configs/config.yaml`, секции `data`, `train`, `inference`. Секции проверяются независимо:
  сервису не нужны настройки обучения, и наоборот.
* Среда запуска задаётся переменными окружения (шаблон — `.env.example`; реальный `.env` в Git не попадает):
  `MODEL_DIR`, `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `DATA_RAW_PATH`, `API_HOST`, `API_PORT`, `LOG_LEVEL`,
  `SENTIMENT_CONFIG` (путь к другому YAML).
* Пути относительные от корня проекта — привязки к компьютеру автора нет.
* Ошибки конфигурации (нет модели, неверный порт, неизвестный уровень логов, не сходится сумма долей split и т. д.)
  приводят к понятному сообщению при старте. Пример: `MODEL_DIR=/nope uv run sentiment-serve`.
* Секретов в проекте нет. Если подключите удалённый MLflow с токеном — задавайте его только через переменные окружения.
* Режим train/inference переключается без изменения кода: `python -m sentiment.train` vs `sentiment-serve`.
* Параметры обучения сохраняются в эксперименте MLflow (`params`, артефакты `config_snapshot.json`, `config.yaml`).

## Данные

Исходный файл: `women-clothing-accessories_3-class_balanced.csv` (TSV, колонки `review`, `sentiment`, 90 000 строк,
sha256 `db226708…330fd` — проверяется при запуске). Положите его в `data/raw/` (в Git он не хранится) или укажите `DATA_RAW_PATH`.

```bash
uv run python -m sentiment.data            # обе версии
uv run python -m sentiment.data --version v2
```

Создаются **две воспроизводимые версии препроцессинга** (`data/processed/v1`, `data/processed/v2`) и манифесты
`data_manifests/v1.json`, `v2.json` (источник, sha256 исходника и каждого файла, статистика очистки, правило split) — они лежат в Git.

| Версия | Что делает |
|---|---|
| `v1` | техническая чистка (буквальные `\r\n`, пробелы); регистр и пунктуация сохраняются |
| `v2` | + нижний регистр, `ё→е`, ссылки→`url`, числа→`num`, схлопывание повторов символов (`оооочень`→`оочень`) |

Общие для обеих версий шаги: исправление метки `neautral→neutral`, удаление пустых текстов, отзывов с конфликтующими метками и дубликатов.
**Единое правило split** (80/10/10): `sha1(seed:ключ_текста)` → доля; одинаковые тексты всегда в одной выборке, состав выборок одинаков для v1 и v2.
Подробности — в [DATASET_CARD.md](DATASET_CARD.md).

## Обучение и эксперименты

```bash
uv run python -m sentiment.train                    # все 5 экспериментов
uv run python -m sentiment.train --only lr_word_v2  # один эксперимент
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # http://localhost:5000
```

Методика одинакова для всех экспериментов: обучение на `train`, метрики (macro-F1, accuracy, …) на `val`; лучший по `val_f1_macro`;
**test используется один раз** — только для выбранной модели. Для каждого run сохраняются параметры, метрики, git commit
(`git_commit`, `git_dirty`), версия и контрольные суммы данных (`data_id`, манифест), снимок конфигурации.
Итоговая модель (`model.joblib` + `model_meta.json`) сохраняется в `models/` и в артефакты лучшего run (`model_artifacts/`), run помечается `selected=true`.

Эксперименты (val, ориентир из эталонного прогона):

| Эксперимент | Данные | Модель | val macro-F1 |
|---|---|---|---:|
| `lr_word_v1` | v1 | LogReg C=4, TF-IDF слова 1–2 | 0.7390 |
| `lr_word_v2` | v2 | то же | 0.7414 |
| **`lr_word_v2_c1`** | v2 | LogReg C=1 | **0.7554** |
| `cnb_word_v2` | v2 | ComplementNB | 0.7217 |
| `lr_word_char_v2` | v2 | LogReg C=4, слова + символьные n-граммы | 0.7429 |

Итог на test для выбранной модели: macro-F1 ≈ 0.754, accuracy ≈ 0.754 (см. [MODEL_CARD.md](MODEL_CARD.md)).
Точные числа в вашем прогоне могут отличаться в 3–4 знаке при другой версии библиотек.

**Получение модели:** (а) обучить (`sentiment.train`), либо (б) скачать из MLflow по идентификатору run:
`uv run python scripts/fetch_model.py --run-id <RUN_ID> --out models`.

## Тесты и качество кода

```bash
uv run pytest --cov            # одна команда: тесты + покрытие (порог 75%)
uv run ruff check . && uv run ruff format --check .
```

Тесты не требуют датасета и внешней инфраструктуры: используют игрушечную модель из `sentiment/toy.py`
(позитивные и негативные проверки `/health`, `/predict`, схема ответа, препроцессинг, конфиг, данные).

## Docker

```bash
docker compose up --build                  # сборка + запуск, сервис на http://localhost:8000
# или вручную:
docker build -t review-sentiment:1.0.0 .
docker run --rm -p 8000:8000 -v "$(pwd)/models:/models:ro" review-sentiment:1.0.0
```

* Базовый образ `python:3.12.7-slim-bookworm`, `uv` 0.11.32 — зафиксированы; зависимости — `uv sync --frozen --no-dev`.
* Приложение работает от пользователя `app` (uid 10001), корневая ФС в compose — read-only.
* `.dockerignore` исключает данные, модели, `.env`, тесты, `.git`.
* Модель **не запекается** в образ, а монтируется как volume `/models` (путь на хосте: `HOST_MODEL_DIR`, по умолчанию `./models`).
  Если файлов модели нет — контейнер завершится с понятным сообщением.
* Встроенный `HEALTHCHECK` опрашивает `/health`.

## Примеры API

Swagger UI: <http://localhost:8000/docs>

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true,"model_version":"lr_word_v2_c1-4ee3dc27"}   (хэш у вас будет свой)

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d @docs/examples/predict_request.json
# {"label":"positive","probabilities":{"negative":0.0006,"neutral":0.0028,"positive":0.9967},"model_version":"..."}

curl -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d @docs/examples/predict_request_invalid.json
# HTTP/1.1 422  {"error":"validation_error","detail":[{"field":"text","message":"Value error, текст отзыва не должен состоять только из пробелов"}]}
```

`model_version` = `<эксперимент>-<первые 8 символов sha256 model.joblib>`; он же записан в MLflow (тег `model_version`) и `model_meta.json`.
Эндпоинт `GET /model-info` возвращает метаданные модели (эксперимент, run id, версия данных, метрики).

## Веб-интерфейс (дополнительный компонент)

`ui/app.py` (Streamlit) **не содержит модели** — он вызывает `POST /predict` и `GET /health` сервиса, показывает класс,
вероятности, версию модели и понятные сообщения об ошибках (422, недоступный API).

```bash
docker compose up --build -d
API_URL=http://localhost:8000 uv run --extra ui streamlit run ui/app.py     # http://localhost:8501
```

## CI (дополнительный компонент)

`.github/workflows/ci.yml`: на pull request в `main`, push в `main` и теги `v*.*.*` (дубли отменяются `concurrency`):
`ruff check` + `ruff format --check` → `pytest` с порогом coverage и отчётами (junit, coverage.xml как artifacts) →
только после успеха — `docker build` (образ с тегом = commit SHA, для тега репозитория — ещё и версия) →
запуск контейнера и `scripts/smoke_test.py` → очистка контейнера. Секретов в pipeline нет.

## Структура репозитория

```
configs/config.yaml        единая конфигурация (data / train / inference)
data/raw/                  исходный датасет (не в Git)
data_manifests/            v1.json, v2.json — идентификаторы и контрольные суммы версий данных (в Git)
src/sentiment/             text · data · models · train · inference · schemas · api · config · toy
tests/                     pytest-тесты
scripts/                   smoke_test.py, fetch_model.py, report_info.py
ui/app.py                  Streamlit-интерфейс
docs/                      architecture.svg, примеры запросов, сценарий демо
Dockerfile, docker-compose.yml, .dockerignore
pyproject.toml, uv.lock, .python-version, .env.example, Makefile
README.md, MODEL_CARD.md, DATASET_CARD.md, REPORT.md
```

## Документы

* [MODEL_CARD.md](MODEL_CARD.md), [DATASET_CARD.md](DATASET_CARD.md)
* [REPORT.md](REPORT.md) — материалы для сдачи (ссылки, tag, SHA, идентификаторы)
* [docs/DEMO.md](docs/DEMO.md) — сценарий демо-видео на 1–3 минуты
