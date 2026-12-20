#!/usr/bin/env python3
"""Печатает идентификаторы для раздела «Материалы для сдачи» (REPORT.md)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "n/a"


def main() -> None:
    print("== Git ==")
    print("remote :", git("remote", "get-url", "origin"))
    print("tag    :", git("describe", "--tags", "--exact-match") or "(HEAD без тега)")
    print("commit :", git("rev-parse", "HEAD"))
    print("dirty  :", "да — закоммитьте изменения!" if git("status", "--porcelain") else "нет")
    print("\n== Данные ==")
    for manifest in sorted((ROOT / "data_manifests").glob("*.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        print(
            f"{data['version']}: raw sha256={data['source']['sha256'][:16]}…  "
            f"files={ {k: v[:12] for k, v in data['files_sha256'].items()} }"
        )
    meta_path = ROOT / "models" / "model_meta.json"
    print("\n== Модель ==")
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in (
            "model_version",
            "model_sha256",
            "experiment",
            "mlflow_run_id",
            "data_id",
            "git_commit",
        ):
            print(f"{key:15}: {meta.get(key)}")
        print("test_f1_macro  :", round(meta["test_metrics"]["test_f1_macro"], 4))
    else:
        print("models/model_meta.json не найден — сначала выполните обучение")


if __name__ == "__main__":
    main()
