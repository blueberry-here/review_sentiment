"""Подготовка версий датасета: очистка, дедупликация, детерминированное разбиение, манифесты.

Запуск:  python -m sentiment.data            (обе версии: v1 и v2)
         python -m sentiment.data --version v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from .config import Config, ConfigError, DataConfig, load_config
from .text import NORMALIZERS, dedup_key, get_normalizer

SPLITS = ("train", "val", "test")
DESCRIPTIONS = {
    "v1": "Минимальная очистка: буквальные \\r\\n и лишние пробелы; регистр и пунктуация сохранены.",
    "v2": (
        "Расширенная нормализация: нижний регистр, ё->е, ссылки->url, числа->num, "
        "схлопывание повторов символов (3+ -> 2)."
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assign_split(key: str, cfg: DataConfig) -> str:
    """Единое правило разбиения: выборка определяется хэшем ключа текста + seed.

    Одинаковые по смыслу отзывы всегда попадают в одну выборку (нет утечки через дубликаты),
    а состав выборок не зависит от версии препроцессинга и порядка строк в файле.
    """
    h = hashlib.sha1(f"{cfg.split_seed}:{key}".encode()).hexdigest()[:8]
    point = int(h, 16) / 0xFFFFFFFF
    train, val, _ = cfg.split_fractions
    if point < train:
        return "train"
    return "val" if point < train + val else "test"


def read_raw(cfg: DataConfig) -> pd.DataFrame:
    if not cfg.raw_path.is_file():
        raise ConfigError(
            f"Исходный датасет не найден: {cfg.raw_path}. Положите TSV-файл в data/raw/ "
            "или задайте путь в переменной DATA_RAW_PATH."
        )
    actual = sha256_file(cfg.raw_path)
    if cfg.raw_sha256 and actual != cfg.raw_sha256:
        raise ConfigError(
            f"Контрольная сумма {cfg.raw_path.name} не совпадает с ожидаемой.\n"
            f"  ожидалась: {cfg.raw_sha256}\n  получена:  {actual}\n"
            "Используйте исходный файл или обновите data.raw_sha256 осознанно."
        )
    df = pd.read_csv(cfg.raw_path, sep="\t", dtype=str, keep_default_na=False)
    missing = {"review", "sentiment"} - set(df.columns)
    if missing:
        raise ConfigError(f"В датасете нет колонок {sorted(missing)}; есть {list(df.columns)}")
    df.insert(0, "row_id", range(len(df)))
    return df


def clean_frame(raw: pd.DataFrame, cfg: DataConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Общие шаги для всех версий: метки, пустые тексты, конфликтующие и повторные отзывы."""
    stats = {"raw_rows": len(raw)}
    df = raw.copy()
    df["label"] = df["sentiment"].str.strip().replace(cfg.label_aliases)
    unknown = sorted(set(df["label"]) - {"negative", "neutral", "positive"})
    if unknown:
        raise ConfigError(f"Неизвестные метки в данных: {unknown}")
    df["key"] = df["review"].map(dedup_key)
    before = len(df)
    df = df[df["key"] != ""]
    stats["dropped_empty_text"] = before - len(df)

    labels_per_key = df.groupby("key")["label"].nunique()
    conflicting = set(labels_per_key[labels_per_key > 1].index)
    before = len(df)
    df = df[~df["key"].isin(conflicting)]
    stats["dropped_conflicting_labels"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates("key", keep="first")
    stats["dropped_duplicates"] = before - len(df)
    df = df.assign(split=df["key"].map(lambda k: assign_split(k, cfg)))
    stats["rows_after_cleaning"] = len(df)
    return df, stats


def prepare_version(version: str, cleaned: pd.DataFrame, stats: dict, config: Config) -> dict:
    cfg = config.data
    normalize = get_normalizer(version)
    out_dir = cfg.processed_dir / version
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = cleaned.assign(text=cleaned["review"].map(normalize))
    frame = frame[frame["text"] != ""]

    files, splits = {}, {}
    for split in SPLITS:
        part = frame.loc[frame["split"] == split, ["row_id", "text", "label"]]
        part = part.sort_values("row_id")
        path = out_dir / f"{split}.csv"
        part.to_csv(path, index=False, lineterminator="\n")
        files[f"{split}.csv"] = sha256_file(path)
        splits[split] = {
            "rows": len(part),
            "labels": {k: int(v) for k, v in sorted(part["label"].value_counts().items())},
        }

    manifest = {
        "dataset": "review-sentiment",
        "version": version,
        "description": DESCRIPTIONS[version],
        "source": {
            "description": cfg.raw_source,
            "file": cfg.raw_path.name,
            "sha256": sha256_file(cfg.raw_path),
        },
        "how_obtained": "python -m sentiment.data  (см. README.md, раздел «Данные»)",
        "split_rule": {
            "method": "sha1(f'{seed}:{dedup_key(review)}') -> [0, 1); границы по долям",
            "seed": cfg.split_seed,
            "fractions": dict(zip(SPLITS, cfg.split_fractions, strict=True)),
        },
        "cleaning": stats,
        "splits": splits,
        "files_sha256": files,
    }
    cfg.manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cfg.manifests_dir / f"{version}.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_manifest(cfg: DataConfig, version: str) -> dict:
    path = cfg.manifests_dir / f"{version}.json"
    if not path.is_file():
        raise ConfigError(
            f"Нет манифеста данных {path}. Сначала выполните: python -m sentiment.data"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def dataset_id(manifest: dict) -> str:
    """Короткий идентификатор версии данных: версия + хэш контрольных сумм файлов."""
    blob = json.dumps(manifest["files_sha256"], sort_keys=True).encode()
    return f"{manifest['version']}-{hashlib.sha256(blob).hexdigest()[:12]}"


def load_split(cfg: DataConfig, version: str, split: str) -> pd.DataFrame:
    """Читает выборку и сверяет контрольную сумму файла с манифестом."""
    manifest = load_manifest(cfg, version)
    path = cfg.processed_dir / version / f"{split}.csv"
    if not path.is_file():
        raise ConfigError(f"Нет файла {path}. Сначала выполните: python -m sentiment.data")
    if sha256_file(path) != manifest["files_sha256"][f"{split}.csv"]:
        raise ConfigError(
            f"{path} не совпадает с манифестом {version}.json (файл изменён). "
            "Пересоздайте данные: python -m sentiment.data"
        )
    return pd.read_csv(path, dtype={"text": str}, keep_default_na=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Подготовка версий датасета")
    parser.add_argument("--version", choices=[*sorted(NORMALIZERS), "all"], default="all")
    args = parser.parse_args(argv)
    try:
        config = load_config(("data",))
        cleaned, stats = clean_frame(read_raw(config.data), config.data)
        versions = sorted(NORMALIZERS) if args.version == "all" else [args.version]
        for version in versions:
            manifest = prepare_version(version, cleaned, stats, config)
            sizes = {k: v["rows"] for k, v in manifest["splits"].items()}
            print(f"[{version}] id={dataset_id(manifest)} splits={sizes}")
    except ConfigError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
