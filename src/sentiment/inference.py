"""Загрузка модели и предсказание. Не зависит от FastAPI — легко тестируется отдельно."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

MODEL_FILE = "model.joblib"
META_FILE = "model_meta.json"


class ModelLoadError(RuntimeError):
    """Модель не может быть загружена (понятное сообщение для оператора)."""


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict[str, float]


class ModelService:
    """Обёртка над сохранённым пайплайном (нормализация + TF-IDF + классификатор).

    Объект не изменяется после загрузки: предсказания не зависят от предыдущих запросов.
    """

    def __init__(self, pipeline: Any, meta: dict[str, Any]):
        self._pipeline = pipeline
        self.meta = meta
        self.labels: list[str] = [str(c) for c in pipeline.classes_]

    @property
    def model_version(self) -> str:
        return str(self.meta["model_version"])

    @classmethod
    def load(cls, model_dir: Path) -> ModelService:
        model_dir = Path(model_dir)
        model_path, meta_path = model_dir / MODEL_FILE, model_dir / META_FILE
        missing = [p.name for p in (model_path, meta_path) if not p.is_file()]
        if missing:
            raise ModelLoadError(
                f"В {model_dir} нет файлов: {', '.join(missing)}. Обучите модель "
                "(python -m sentiment.train) или скачайте артефакт "
                "(python scripts/fetch_model.py --run-id <ID>) и укажите MODEL_DIR."
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pipeline = joblib.load(model_path)
            meta["model_version"]  # noqa: B018 — проверка обязательного поля
        except Exception as exc:  # noqa: BLE001 — любая ошибка чтения = модель непригодна
            raise ModelLoadError(f"Не удалось загрузить модель из {model_dir}: {exc}") from exc
        return cls(pipeline, meta)

    def _scores(self, texts: list[str]) -> np.ndarray:
        if hasattr(self._pipeline, "predict_proba"):
            return np.asarray(self._pipeline.predict_proba(texts))
        raw = np.asarray(self._pipeline.decision_function(texts))
        exp = np.exp(raw - raw.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, texts: list[str]) -> list[Prediction]:
        scores = self._scores(texts)
        result = []
        for row in scores:
            best = int(np.argmax(row))
            probs = {label: round(float(p), 4) for label, p in zip(self.labels, row, strict=True)}
            result.append(Prediction(label=self.labels[best], probabilities=probs))
        return result

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]
