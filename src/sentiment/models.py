"""Сборка sklearn-пайплайнов по описанию эксперимента из конфигурации."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline


def _tfidf(analyzer: str, spec: dict[str, Any]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=tuple(spec.get("ngram_range", (1, 1))),
        min_df=spec.get("min_df", 1),
        max_features=spec.get("max_features"),
        sublinear_tf=True,
    )


def build_features(features: dict[str, Any]):
    parts = []
    if features.get("word") is not None:
        parts.append(("word", _tfidf("word", features["word"])))
    if features.get("char") is not None:
        parts.append(("char", _tfidf("char_wb", features["char"])))
    if not parts:
        raise ValueError("Нужно задать хотя бы один тип признаков: word или char")
    return parts[0][1] if len(parts) == 1 else FeatureUnion(parts)


def build_classifier(name: str, params: dict[str, Any], seed: int):
    if name == "logreg":
        return LogisticRegression(random_state=seed, **params)
    if name == "complement_nb":
        return ComplementNB(**params)
    raise ValueError(f"Неизвестная модель: {name}")


def build_pipeline(spec: dict[str, Any], seed: int) -> Pipeline:
    """TF-IDF (слова и/или символьные n-граммы) + линейный классификатор."""
    return Pipeline(
        [
            ("tfidf", build_features(spec["features"])),
            ("clf", build_classifier(spec["model"], dict(spec.get("params") or {}), seed)),
        ]
    )
