"""Загрузка и проверка конфигурации (YAML + переменные окружения)."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

LOG_LEVELS = {"debug", "info", "warning", "error", "critical"}
KNOWN_MODELS = {"logreg", "complement_nb"}


class ConfigError(ValueError):
    """Ошибка конфигурации с понятным сообщением для пользователя."""


@dataclass(frozen=True)
class DataConfig:
    raw_path: Path
    raw_sha256: str
    raw_source: str
    processed_dir: Path
    manifests_dir: Path
    label_aliases: dict[str, str]
    split_seed: int
    split_fractions: tuple[float, float, float]


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    primary_metric: str
    model_dir: Path
    reports_dir: Path
    tracking_uri: str
    experiment_name: str
    experiments: list[dict[str, Any]]


@dataclass(frozen=True)
class InferenceConfig:
    model_dir: Path
    max_text_length: int
    host: str
    port: int
    log_level: str


@dataclass(frozen=True)
class Config:
    root: Path
    raw: dict[str, Any]
    data: DataConfig | None = None
    train: TrainConfig | None = None
    inference: InferenceConfig | None = None


def load_dotenv(path: Path, env: MutableMapping[str, str] | None = None) -> None:
    """Минимальная загрузка ``.env``: уже заданные переменные окружения не затираются."""
    env = os.environ if env is None else env
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        env.setdefault(key.strip(), value.strip().strip("\"'"))


def _find_root() -> Path:
    if os.environ.get("PROJECT_ROOT"):
        return Path(os.environ["PROJECT_ROOT"]).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "config.yaml").is_file():
            return parent
    return Path.cwd()


def _require(section: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in section or section[key] in (None, ""):
        raise ConfigError(f"В конфигурации не задано обязательное значение {where}.{key}")
    return section[key]


def _path(value: str | Path, root: Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (root / p)


def _int(value: Any, name: str, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} должно быть целым числом, получено {value!r}") from None
    if not low <= number <= high:
        raise ConfigError(f"{name} должно быть в диапазоне [{low}, {high}], получено {number}")
    return number


def _parse_data(raw: Mapping[str, Any], root: Path, env: Mapping[str, str]) -> DataConfig:
    sec = raw.get("data") or {}
    split = _require(sec, "split", "data")
    fractions = tuple(float(_require(split, k, "data.split")) for k in ("train", "val", "test"))
    if abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ConfigError(
            f"data.split: доли train/val/test должны быть > 0 и давать 1, а не {fractions}"
        )
    return DataConfig(
        raw_path=_path(env.get("DATA_RAW_PATH") or _require(sec, "raw_path", "data"), root),
        raw_sha256=str(sec.get("raw_sha256") or ""),
        raw_source=str(sec.get("raw_source") or ""),
        processed_dir=_path(_require(sec, "processed_dir", "data"), root),
        manifests_dir=_path(_require(sec, "manifests_dir", "data"), root),
        label_aliases=dict(sec.get("label_aliases") or {}),
        split_seed=_int(_require(split, "seed", "data.split"), "data.split.seed", 0, 2**31 - 1),
        split_fractions=fractions,  # type: ignore[arg-type]
    )


def _parse_train(raw: Mapping[str, Any], root: Path, env: Mapping[str, str]) -> TrainConfig:
    sec = raw.get("train") or {}
    mlflow_cfg = sec.get("mlflow") or {}
    experiments = sec.get("experiments") or []
    if not experiments:
        raise ConfigError("train.experiments: нужен хотя бы один эксперимент")
    names = set()
    for exp in experiments:
        for key in ("name", "data_version", "model", "features"):
            _require(exp, key, "train.experiments[]")
        if exp["name"] in names:
            raise ConfigError(f"train.experiments: имя {exp['name']!r} повторяется")
        names.add(exp["name"])
        if exp["model"] not in KNOWN_MODELS:
            raise ConfigError(
                f"Эксперимент {exp['name']}: неизвестная модель {exp['model']!r}; "
                f"доступны {sorted(KNOWN_MODELS)}"
            )
        if exp["features"].get("word") is None and exp["features"].get("char") is None:
            raise ConfigError(f"Эксперимент {exp['name']}: нужны признаки word и/или char")
    return TrainConfig(
        seed=_int(sec.get("seed", 42), "train.seed", 0, 2**31 - 1),
        primary_metric=str(sec.get("primary_metric", "f1_macro")),
        model_dir=_path(env.get("MODEL_DIR") or _require(sec, "model_dir", "train"), root),
        reports_dir=_path(sec.get("reports_dir", "reports"), root),
        tracking_uri=str(
            env.get("MLFLOW_TRACKING_URI") or _require(mlflow_cfg, "tracking_uri", "train.mlflow")
        ),
        experiment_name=str(
            env.get("MLFLOW_EXPERIMENT_NAME")
            or _require(mlflow_cfg, "experiment_name", "train.mlflow")
        ),
        experiments=list(experiments),
    )


def _parse_inference(raw: Mapping[str, Any], root: Path, env: Mapping[str, str]) -> InferenceConfig:
    sec = raw.get("inference") or {}
    level = str(env.get("LOG_LEVEL") or sec.get("log_level", "info")).lower()
    if level not in LOG_LEVELS:
        raise ConfigError(f"LOG_LEVEL={level!r} недопустим; доступны {sorted(LOG_LEVELS)}")
    return InferenceConfig(
        model_dir=_path(env.get("MODEL_DIR") or _require(sec, "model_dir", "inference"), root),
        max_text_length=_int(
            sec.get("max_text_length", 5000), "inference.max_text_length", 1, 10**6
        ),
        host=str(env.get("API_HOST") or sec.get("host", "0.0.0.0")),
        port=_int(
            env.get("API_PORT") or sec.get("port", 8000), "inference.port / API_PORT", 1, 65535
        ),
        log_level=level,
    )


def load_config(
    sections: tuple[str, ...] = ("data", "train", "inference"),
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Читает YAML, применяет переменные окружения и проверяет запрошенные секции.

    Проверяются только запрошенные секции: сервису инференса не нужны настройки обучения,
    а обучению — настройки HTTP-сервера.
    """
    root = _find_root()
    if env is None:
        load_dotenv(root / ".env")
        env = os.environ
    config_path = Path(path or env.get("SENTIMENT_CONFIG") or root / "configs" / "config.yaml")
    if not config_path.is_file():
        raise ConfigError(
            f"Файл конфигурации не найден: {config_path}. "
            "Задайте путь через переменную SENTIMENT_CONFIG."
        )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    parsers = {"data": _parse_data, "train": _parse_train, "inference": _parse_inference}
    parsed = {}
    for name in sections:
        if name not in parsers:
            raise ConfigError(f"Неизвестная секция конфигурации: {name}")
        parsed[name] = parsers[name](raw, root, env)
    return Config(root=root, raw=raw, **parsed)
