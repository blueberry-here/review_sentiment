"""Обучение и сравнение экспериментов, выбор лучшей модели, сохранение артефакта.

Запуск:  python -m sentiment.train

Методика (одинакова для всех экспериментов):
  * модель обучается на train, метрики считаются на val;
  * лучший эксперимент выбирается по ``train.primary_metric`` на val;
  * test используется один раз — только для выбранной модели.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import sklearn
import yaml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from .config import Config, ConfigError, load_config
from .data import dataset_id, load_manifest, load_split, sha256_file
from .models import build_pipeline
from .text import TextNormalizer

LABELS = ["negative", "neutral", "positive"]


def git_info(root: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": str(bool(run("status", "--porcelain"))),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": "unknown"}


def compute_metrics(y_true, y_pred, prefix: str) -> dict[str, float]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
    per_class = f1_score(y_true, y_pred, average=None, labels=LABELS)
    metrics.update({f"f1_{label}": value for label, value in zip(LABELS, per_class, strict=True)})
    return {f"{prefix}_{name}": float(value) for name, value in metrics.items()}


def flatten(prefix: str, value: Any, out: dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else key, item, out)
    else:
        out[prefix] = value
    return out


def run_experiment(exp: dict[str, Any], config: Config, session: str, git: dict) -> dict[str, Any]:
    cfg, tcfg = config.data, config.train
    version = exp["data_version"]
    manifest = load_manifest(cfg, version)
    train = load_split(cfg, version, "train")
    val = load_split(cfg, version, "val")

    with mlflow.start_run(run_name=exp["name"]) as run:
        mlflow.set_tags(
            {
                "session": session,
                "git_commit": git["commit"],
                "git_dirty": git["dirty"],
                "data_version": version,
                "data_id": dataset_id(manifest),
                "stage": "experiment",
            }
        )
        mlflow.log_params(
            flatten("", {k: v for k, v in exp.items() if k != "name"}, {})
            | {"seed": tcfg.seed, "split_seed": cfg.split_seed, "train_rows": len(train)}
        )
        mlflow.log_dict(manifest, f"data_manifest_{version}.json")
        mlflow.log_dict(config.raw, "config_snapshot.json")

        model = build_pipeline(exp, tcfg.seed)
        started = time.perf_counter()
        model.fit(train["text"], train["label"])
        fit_seconds = time.perf_counter() - started

        metrics = compute_metrics(val["label"], model.predict(val["text"]), "val")
        metrics["fit_seconds"] = fit_seconds
        mlflow.log_metrics(metrics)
        print(
            f"  {exp['name']:<18} data={version} val_f1_macro={metrics['val_f1_macro']:.4f} "
            f"val_acc={metrics['val_accuracy']:.4f} fit={fit_seconds:.0f}s"
        )
    return {
        "exp": exp,
        "run_id": run.info.run_id,
        "metrics": metrics,
        "model": model,
        "manifest": manifest,
    }


def finalize(
    best: dict[str, Any], results: list[dict[str, Any]], config: Config, git: dict
) -> dict:
    """Единственная оценка на test, сохранение модели и метаданных, логирование в MLflow."""
    cfg, tcfg = config.data, config.train
    exp, version = best["exp"], best["exp"]["data_version"]
    test = load_split(cfg, version, "test")
    pred = best["model"].predict(test["text"])
    test_metrics = compute_metrics(test["label"], pred, "test")
    report = classification_report(test["label"], pred, labels=LABELS, digits=4)
    matrix = confusion_matrix(test["label"], pred, labels=LABELS).tolist()

    final = Pipeline([("normalize", TextNormalizer(version)), ("model", best["model"])])
    tcfg.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = tcfg.model_dir / "model.joblib"
    joblib.dump(final, model_path, compress=3)
    model_sha = sha256_file(model_path)
    model_version = f"{exp['name']}-{model_sha[:8]}"

    meta = {
        "model_version": model_version,
        "model_sha256": model_sha,
        "experiment": exp["name"],
        "mlflow_run_id": best["run_id"],
        "mlflow_experiment": tcfg.experiment_name,
        "data_version": version,
        "data_id": dataset_id(best["manifest"]),
        "labels": list(final.classes_),
        "preprocessing": version,
        "selection_metric": f"val_{tcfg.primary_metric}",
        "val_metrics": {k: v for k, v in best["metrics"].items() if k.startswith("val_")},
        "test_metrics": test_metrics,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git["commit"],
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
    }
    meta_path = tcfg.model_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = [
        {
            "experiment": r["exp"]["name"],
            "data_version": r["exp"]["data_version"],
            "run_id": r["run_id"],
            **r["metrics"],
        }
        for r in results
    ]
    tcfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (tcfg.reports_dir / "experiments_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (tcfg.reports_dir / "classification_report_test.txt").write_text(report, encoding="utf-8")

    # Дописываем итоги в run лучшего эксперимента: именно он связан с артефактом модели.
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics(test_metrics)
        mlflow.set_tags({"selected": "true", "model_version": model_version, "stage": "final"})
        mlflow.log_artifact(str(model_path), "model_artifacts")
        mlflow.log_artifact(str(meta_path), "model_artifacts")
        mlflow.log_text(report, "classification_report_test.txt")
        mlflow.log_dict({"labels": LABELS, "matrix": matrix}, "confusion_matrix_test.json")
        mlflow.log_dict(summary, "experiments_summary.json")
        mlflow.log_text(yaml.safe_dump(config.raw, allow_unicode=True), "config.yaml")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Обучение и сравнение экспериментов")
    parser.add_argument("--only", nargs="*", help="запустить только эксперименты с этими именами")
    args = parser.parse_args(argv)
    try:
        config = load_config(("data", "train"))
        experiments = [
            e for e in config.train.experiments if not args.only or e["name"] in args.only
        ]
        if not experiments:
            raise ConfigError(f"Нет экспериментов с именами {args.only}")
    except ConfigError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 2

    mlflow.set_tracking_uri(config.train.tracking_uri)
    mlflow.set_experiment(config.train.experiment_name)
    git = git_info(config.root)
    if git["dirty"] == "True":
        print("Предупреждение: в рабочей директории есть незакоммиченные изменения.")
    session = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    print(f"Сессия {session}, git {git['commit'][:8]}; экспериментов: {len(experiments)}")

    try:
        results = [run_experiment(exp, config, session, git) for exp in experiments]
        metric = f"val_{config.train.primary_metric}"
        best = max(results, key=lambda r: r["metrics"][metric])  # при равенстве — первый
        print(f"Лучший по {metric}: {best['exp']['name']} ({best['metrics'][metric]:.4f})")
        meta = finalize(best, results, config, git)
    except ConfigError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    print(f"Модель сохранена: {config.train.model_dir / 'model.joblib'}")
    print(f"model_version={meta['model_version']}  mlflow_run_id={meta['mlflow_run_id']}")
    print(
        "test: "
        + ", ".join(
            f"{k}={v:.4f}"
            for k, v in meta["test_metrics"].items()
            if k in ("test_f1_macro", "test_accuracy")
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
