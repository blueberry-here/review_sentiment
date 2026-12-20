"""Схемы запросов и ответов HTTP-API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{"text": "Отличное платье, село идеально, доставка быстрая!"}]
        },
    )

    text: str = Field(..., min_length=1, description="Текст отзыва на русском языке")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("текст отзыва не должен состоять только из пробелов")
        return value


class PredictResponse(BaseModel):
    label: str = Field(..., description="Предсказанная тональность: negative / neutral / positive")
    probabilities: dict[str, float] = Field(..., description="Оценка вероятности по классам")
    model_version: str = Field(..., description="Идентификатор версии модели")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorResponse(BaseModel):
    error: str
    detail: list[ErrorDetail]
