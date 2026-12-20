#!/usr/bin/env python3
"""Скачивает артефакт итоговой модели из MLflow по идентификатору run.

    python scripts/fetch_model.py --run-id <MLFLOW_RUN_ID> [--out models]
Адрес MLflow берётся из MLFLOW_TRACKING_URI (по умолчанию sqlite:///mlflow.db).
Нужны зависимости группы train:  uv sync --extra train
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    downloaded = Path(
        mlflow.artifacts.download_artifacts(run_id=args.run_id, artifact_path="model_artifacts")
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "model_meta.json"):
        shutil.copy2(downloaded / name, out / name)
    print(f"Модель из run {args.run_id} сохранена в {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
