import textwrap

import pytest

from sentiment.config import ConfigError, load_config, load_dotenv

BASE = textwrap.dedent(
    """
    data:
      raw_path: data/raw/x.csv
      processed_dir: data/processed
      manifests_dir: data_manifests
      split: {seed: 1, train: 0.8, val: 0.1, test: 0.1}
    train:
      model_dir: models
      mlflow: {tracking_uri: "sqlite:///a.db", experiment_name: e}
      experiments:
        - {name: a, data_version: v1, model: logreg, features: {word: {}}}
    inference:
      model_dir: models
    """
)


def write(tmp_path, text=BASE):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_sections_and_resolves_relative_paths(tmp_path):
    cfg = load_config(path=write(tmp_path), env={})
    assert cfg.inference.model_dir == cfg.root / "models"
    assert cfg.inference.port == 8000 and cfg.inference.log_level == "info"
    assert cfg.data.split_fractions == (0.8, 0.1, 0.1)


def test_environment_overrides_config(tmp_path):
    env = {
        "MODEL_DIR": "/models",
        "API_PORT": "9000",
        "LOG_LEVEL": "DEBUG",
        "MLFLOW_TRACKING_URI": "http://mlflow:5000",
    }
    cfg = load_config(path=write(tmp_path), env=env)
    assert cfg.inference.model_dir.as_posix().endswith("/models")
    assert cfg.inference.port == 9000 and cfg.inference.log_level == "debug"
    assert cfg.train.tracking_uri == "http://mlflow:5000"


def test_train_and_inference_sections_are_independent(tmp_path):
    only_inference = "inference:\n  model_dir: models\n"
    cfg = load_config(("inference",), path=write(tmp_path, only_inference), env={})
    assert cfg.train is None and cfg.inference is not None


def test_missing_required_value_gives_readable_error(tmp_path):
    with pytest.raises(ConfigError, match=r"inference\.model_dir"):
        load_config(("inference",), path=write(tmp_path, "inference: {port: 8000}"), env={})


@pytest.mark.parametrize("env", [{"API_PORT": "abc"}, {"API_PORT": "70000"}, {"LOG_LEVEL": "loud"}])
def test_invalid_values_are_rejected(tmp_path, env):
    with pytest.raises(ConfigError):
        load_config(("inference",), path=write(tmp_path), env=env)


def test_bad_split_fractions_and_unknown_model(tmp_path):
    bad_split = BASE.replace("test: 0.1", "test: 0.3")
    with pytest.raises(ConfigError, match="split"):
        load_config(("data",), path=write(tmp_path, bad_split), env={})
    bad_model = BASE.replace("model: logreg", "model: magic")
    with pytest.raises(ConfigError, match="неизвестная модель"):
        load_config(("train",), path=write(tmp_path, bad_model), env={})


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="SENTIMENT_CONFIG"):
        load_config(path=tmp_path / "nope.yaml", env={})


def test_dotenv_does_not_override_existing_variables(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("# comment\nA=1\nB='two'\n\nC=3\n", encoding="utf-8")
    env = {"A": "keep"}
    load_dotenv(dotenv, env)
    assert env == {"A": "keep", "B": "two", "C": "3"}
