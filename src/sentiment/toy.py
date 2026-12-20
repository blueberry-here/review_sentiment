"""Крошечная модель на встроенных примерах: для тестов и smoke-проверки в CI.

Использует тот же формат артефакта, что и боевое обучение (``model.joblib`` +
``model_meta.json``), но не требует датасета и не претендует на качество.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from .models import build_pipeline
from .text import TextNormalizer

SAMPLES = [
    ("ужасное качество, ткань рвётся, не рекомендую", "negative"),
    ("товар не пришёл, деньги не вернули", "negative"),
    ("очень плохо сшито, нитки торчат, разочарована", "negative"),
    ("кошмар, размер не подошёл, возврат", "negative"),
    ("размер подошёл, ткань обычная, ничего особенного", "neutral"),
    ("нормально за свои деньги, есть небольшие недочёты", "neutral"),
    ("платье как платье, доставка в срок, цвет чуть темнее", "neutral"),
    ("в целом неплохо, но ожидала большего", "neutral"),
    ("отличное качество, очень довольна, рекомендую", "positive"),
    ("супер, села идеально, быстрая доставка", "positive"),
    ("прекрасное платье, ткань приятная, спасибо продавцу", "positive"),
    ("всё понравилось, цвет как на фото, куплю ещё", "positive"),
]
TOY_SPEC = {
    "name": "toy",
    "model": "logreg",
    "params": {"C": 10.0, "max_iter": 200},
    "features": {"word": {"ngram_range": [1, 2], "min_df": 1}},
}


def build_toy_model(model_dir: Path, version: str = "toy-0001") -> Path:
    texts = [t for t, _ in SAMPLES]
    labels = [y for _, y in SAMPLES]
    pipeline = Pipeline(
        [
            ("normalize", TextNormalizer("v2")),
            ("model", build_pipeline(TOY_SPEC, seed=0)),
        ]
    )
    pipeline.fit(texts, labels)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "model.joblib")
    meta = {
        "model_version": version,
        "experiment": "toy",
        "data_version": "toy",
        "preprocessing": "v2",
        "labels": list(pipeline.classes_),
        "toy": True,
    }
    (model_dir / "model_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return model_dir


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Собрать игрушечную модель для тестов/CI")
    parser.add_argument("--out", default="ci_models")
    print(build_toy_model(Path(parser.parse_args().out)))
