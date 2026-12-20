# Материалы для сдачи

> Заполните поля после того, как выполнены `git tag v1.0.0`, push и обучение.
> Значения проще всего взять командой `uv run python scripts/report_info.py`.
> Полный commit SHA в этом файле не хранится намеренно: файл входит в сам коммит, на который указывает tag,
> поэтому SHA нельзя вписать в него, не изменив SHA. Указывайте SHA в сопроводительном сообщении при сдаче.

| Что | Значение |
|---|---|
| Репозиторий | `<ссылка>` |
| Итоговый tag | `v1.0.0` |
| Полный commit SHA tag | `git rev-parse v1.0.0^{commit}` → `<вставьте при сдаче>` |
| Итоговый эксперимент (MLflow) | run id: `<mlflow_run_id>`, ссылка/адрес UI: `<http://…>` |
| Версия модели | `<model_version>` (из `/predict`, `models/model_meta.json`) |
| Артефакт модели | MLflow → run `<mlflow_run_id>` → `model_artifacts/` (`scripts/fetch_model.py --run-id …`) |
| Версии данных | v1: `<data_id>`, v2: `<data_id>` — см. `data_manifests/*.json` |
| Pipeline CI | `<ссылка на успешный pipeline>` для commit `<SHA>` |
| Демо-видео | `<ссылка>` (сценарий: docs/DEMO.md) |

## Как проверить (для преподавателя)

```bash
git clone <репозиторий> && cd review-sentiment && git checkout v1.0.0
uv sync --frozen --extra train --group dev
uv run pytest --cov
cp .env.example .env
# положить датасет в data/raw/, затем:
uv run python -m sentiment.data && uv run python -m sentiment.train
docker compose up --build            # в другом терминале:
python scripts/smoke_test.py --url http://localhost:8000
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
