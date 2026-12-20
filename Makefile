# Удобные сокращения. Все команды можно выполнить и вручную — см. README.md.
.PHONY: install lock fmt lint test data train serve mlflow-ui ui docker-build docker-up smoke toy-model report-info

install:            ## окружение строго по uv.lock
	uv sync --frozen --extra train --extra ui --group dev

lock:               ## обновить uv.lock (нужен интернет)
	uv lock

fmt:
	uv run ruff format .
	uv run ruff check --fix .

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest --cov --cov-report=term-missing

data:               ## версии данных v1, v2 + манифесты
	uv run python -m sentiment.data

train:              ## эксперименты MLflow + выбор лучшей модели
	uv run python -m sentiment.train

serve:
	uv run sentiment-serve

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

ui:
	uv run --extra ui streamlit run ui/app.py

docker-build:
	docker build -t review-sentiment:1.0.0 .

docker-up:
	docker compose up --build

smoke:
	uv run python scripts/smoke_test.py --url http://localhost:8000

toy-model:          ## игрушечная модель для проверки сервиса без обучения
	uv run python -m sentiment.toy --out ci_models

report-info:
	uv run python scripts/report_info.py
