# Сценарий демо-видео (1–3 минуты)

Подготовка (до записи): `models/` содержит обученную модель, Docker запущен, сервис остановлен.

1. **Сборка и запуск** (≈40 с): `docker compose up --build` — показать, что образ собирается и контейнер стартует
   (в логах: «Модель загружена: <model_version>»).
2. **/health** (≈10 с): в другом терминале `curl http://localhost:8000/health` → `status: ok`, `model_version`.
3. **Корректный /predict** (≈20 с): `curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @docs/examples/predict_request.json`
   → `label`, `probabilities`, `model_version` (совпадает с `/health` и `models/model_meta.json`).
4. **Ошибочный запрос** (≈20 с): `curl -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @docs/examples/predict_request_invalid.json`
   → HTTP 422 и JSON `validation_error` вместо необработанного исключения.
5. **/docs** (≈10 с): открыть http://localhost:8000/docs в браузере.
6. **Связь с экспериментом** (≈30 с): открыть MLflow UI (`make mlflow-ui`), run с тегом `selected=true`: параметры, метрики, `model_artifacts`, `data_id`, `git_commit`.
7. (бонус) Streamlit UI: `API_URL=http://localhost:8000 uv run --extra ui streamlit run ui/app.py`.
8. Остановка: `docker compose down`.

Автоматический эквивалент шагов 2–4: `python scripts/smoke_test.py --url http://localhost:8000`.
