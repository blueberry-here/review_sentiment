"""HTTP-сервис инференса (FastAPI).

Запуск:  uvicorn sentiment.api:app --host 0.0.0.0 --port 8000
Документация API: /docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .config import InferenceConfig, load_config
from .inference import ModelService
from .schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse

logger = logging.getLogger("sentiment.api")


def _error(status: int, error: str, field: str, message: str) -> JSONResponse:
    body = {"error": error, "detail": [{"field": field, "message": message}]}
    return JSONResponse(status_code=status, content=body)


def create_app(config: InferenceConfig | None = None) -> FastAPI:
    """Фабрика приложения. Без аргумента читает секцию ``inference`` из конфигурации."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = config or load_config(("inference",)).inference
        logging.basicConfig(
            level=cfg.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        app.state.config = cfg
        app.state.service = ModelService.load(cfg.model_dir)  # понятная ошибка, если модели нет
        logger.info("Модель загружена: %s", app.state.service.model_version)
        yield

    app = FastAPI(
        title="Review Sentiment API",
        description="Определение тональности отзывов на товары (negative / neutral / positive).",
        version=__version__,
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        detail = [
            {
                "field": ".".join(str(p) for p in err["loc"] if p != "body") or "body",
                "message": str(err["msg"]),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422, content={"error": "validation_error", "detail": detail}
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", "request", str(exc.detail))

    @app.exception_handler(Exception)
    async def unexpected_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Необработанная ошибка", exc_info=exc)
        return _error(500, "internal_error", "server", "Внутренняя ошибка сервиса")

    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(request: Request):
        service = getattr(request.app.state, "service", None)
        if service is None:
            return JSONResponse(
                status_code=503, content={"status": "unavailable", "model_loaded": False}
            )
        return HealthResponse(status="ok", model_loaded=True, model_version=service.model_version)

    @app.get("/model-info", tags=["service"])
    def model_info(request: Request) -> dict:
        """Метаданные модели: эксперимент, версия данных, метрики."""
        return request.app.state.service.meta

    @app.post(
        "/predict",
        response_model=PredictResponse,
        responses={422: {"model": ErrorResponse, "description": "Некорректный вход"}},
        tags=["inference"],
    )
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        service: ModelService = request.app.state.service
        limit = request.app.state.config.max_text_length
        if len(payload.text) > limit:
            raise HTTPException(
                status_code=422,
                detail=f"текст длиннее {limit} символов (получено {len(payload.text)})",
            )
        prediction = service.predict_one(payload.text)
        logger.info("predict: len=%d label=%s", len(payload.text), prediction.label)
        return PredictResponse(
            label=prediction.label,
            probabilities=prediction.probabilities,
            model_version=service.model_version,
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = load_config(("inference",)).inference
    uvicorn.run("sentiment.api:app", host=cfg.host, port=cfg.port, log_level=cfg.log_level)


if __name__ == "__main__":
    main()
