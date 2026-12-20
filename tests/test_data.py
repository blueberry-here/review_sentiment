import json

import pandas as pd
import pytest

from sentiment.config import ConfigError, DataConfig
from sentiment.data import assign_split, clean_frame, dataset_id, load_split


@pytest.fixture
def data_cfg(tmp_path):
    return DataConfig(
        raw_path=tmp_path / "raw.csv",
        raw_sha256="",
        raw_source="",
        processed_dir=tmp_path / "p",
        manifests_dir=tmp_path / "m",
        label_aliases={"neautral": "neutral"},
        split_seed=42,
        split_fractions=(0.8, 0.1, 0.1),
    )


def make_raw(rows):
    df = pd.DataFrame(rows, columns=["review", "sentiment"])
    df.insert(0, "row_id", range(len(df)))
    return df


def test_clean_frame_fixes_labels_and_drops_bad_rows(data_cfg):
    raw = make_raw(
        [
            ("Хорошо!", "positive"),
            ("хорошо", "positive"),  # дубликат по ключу
            ("Нормально", "neautral"),  # опечатка в метке
            ("Странно", "positive"),
            ("странно!!!", "negative"),  # конфликт меток -> обе строки удаляются
            ("!!! ???", "negative"),  # нет текста
        ]
    )
    df, stats = clean_frame(raw, data_cfg)
    assert sorted(df["label"]) == ["neutral", "positive"]
    assert stats == {
        "raw_rows": 6,
        "dropped_empty_text": 1,
        "dropped_conflicting_labels": 2,
        "dropped_duplicates": 1,
        "rows_after_cleaning": 2,
    }


def test_unknown_label_is_an_error(data_cfg):
    with pytest.raises(ConfigError, match="Неизвестные метки"):
        clean_frame(make_raw([("текст", "angry")]), data_cfg)


def test_split_is_deterministic_and_text_based(data_cfg):
    assert assign_split("очень хорошо", data_cfg) == assign_split("очень хорошо", data_cfg)
    sizes = pd.Series([assign_split(f"отзыв {i}", data_cfg) for i in range(5000)]).value_counts(
        normalize=True
    )
    assert sizes["train"] == pytest.approx(0.8, abs=0.03)
    assert sizes["val"] == pytest.approx(0.1, abs=0.03)
    assert sizes["test"] == pytest.approx(0.1, abs=0.03)


def test_load_split_detects_modified_files(data_cfg):
    (data_cfg.processed_dir / "v1").mkdir(parents=True)
    data_cfg.manifests_dir.mkdir()
    path = data_cfg.processed_dir / "v1" / "train.csv"
    path.write_text("row_id,text,label\n0,хорошо,positive\n", encoding="utf-8")
    from sentiment.data import sha256_file

    manifest = {"version": "v1", "files_sha256": {"train.csv": sha256_file(path)}}
    (data_cfg.manifests_dir / "v1.json").write_text(json.dumps(manifest))
    assert len(load_split(data_cfg, "v1", "train")) == 1
    path.write_text("row_id,text,label\n0,плохо,negative\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="не совпадает с манифестом"):
        load_split(data_cfg, "v1", "train")


def test_dataset_id_depends_on_file_checksums():
    a = {"version": "v2", "files_sha256": {"train.csv": "1"}}
    b = {"version": "v2", "files_sha256": {"train.csv": "2"}}
    assert dataset_id(a).startswith("v2-") and dataset_id(a) != dataset_id(b)
