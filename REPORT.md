# Материалы для сдачи

| Что | Значение |
|---|---|
| Репозиторий | https://github.com/blueberry-here/review_sentiment |
| Итоговый tag | `v1.0.0` |
| Полный commit SHA tag | Вычисляется командой: git rev-parse v1.0.0^{commit} |
| Итоговый эксперимент (MLflow) | run id: `94c3cdb15a8349bb8c22490afb1fdd31`, ссылка/адрес UI: локально `http://localhost:5000` |
| Версия модели | `lr_word_v2_c1-12485dd4` (из `/predict`, `models/model_meta.json`) |
| Артефакт модели | MLflow → run `94c3cdb15a8349bb8c22490afb1fdd31` → `model_artifacts/` |
| Версии данных | v1: `v1-97c7a3b4e066`, v2: `v2-e1b6b0b090e8` — см. `data_manifests/*.json` |
| Pipeline CI | [Ссылка на зелёный workflow](https://github.com/blueberry-here/review_sentiment/actions) |
| Демо-видео | https://youtu.be/i9zxRKdx1l4?is=_3L8kV4vVnHYnP6V |


## Как проверить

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

## Соответствие требованиям (самопроверка)

| Требование | Где |
|---|---|
| ≥3 сравнимых эксперимента | 5 run в MLflow, единая методика (train→val), `configs/config.yaml` |
| ≥2 версии данных | `v1`, `v2` + `data_manifests/` |
| Единое правило split, test не для подбора | `DATASET_CARD.md`, `sentiment/data.py:assign_split`, `sentiment/train.py` |
| Сервис, схемы, тесты | `sentiment/api.py`, `schemas.py`, `tests/` |
| Docker | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `scripts/smoke_test.py` |
| Конфигурация и секреты | `configs/config.yaml`, `.env.example`, `sentiment/config.py` |
| Документация | `README.md`, `MODEL_CARD.md`, `DATASET_CARD.md`, `docs/architecture.svg` |
| Доп. 1: CI | `.github/workflows/ci.yml` |
| Доп. 2: UI | `ui/app.py` |
