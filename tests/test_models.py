import pytest

from sentiment.models import build_pipeline


def spec(model="logreg", **features):
    return {"name": "t", "model": model, "params": {}, "features": features or {"word": {}}}


def test_word_only_pipeline_trains_and_predicts():
    texts = ["хорошо", "плохо", "нормально"] * 5
    labels = ["positive", "negative", "neutral"] * 5
    model = build_pipeline(spec(), seed=0).fit(texts, labels)
    assert list(model.predict(["хорошо"])) == ["positive"]


def test_word_char_union_and_nb():
    texts = ["хорошо", "плохо", "нормально"] * 5
    labels = ["positive", "negative", "neutral"] * 5
    features = {"word": {"ngram_range": [1, 2]}, "char": {"ngram_range": [2, 3]}}
    model = build_pipeline(spec("complement_nb", **features), seed=0).fit(texts, labels)
    assert hasattr(model, "predict_proba")


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Неизвестная модель"):
        build_pipeline(spec("svm_magic"), seed=0)
