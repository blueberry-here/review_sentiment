import json

import numpy as np
import pytest

from sentiment.inference import ModelLoadError, ModelService


@pytest.fixture(scope="module")
def service(toy_model_dir):
    return ModelService.load(toy_model_dir)


def test_predict_returns_valid_distribution(service):
    pred = service.predict_one("отличное качество, очень довольна")
    assert pred.label in {"negative", "neutral", "positive"}
    assert set(pred.probabilities) == set(service.labels)
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-3)


def test_predict_known_examples(service):
    assert service.predict_one("ужасное качество, не рекомендую").label == "negative"
    assert service.predict_one("супер, села идеально").label == "positive"


def test_preprocessing_is_part_of_the_artifact(service):
    # Регистр, повторы и пунктуация не должны менять результат: нормализация внутри пайплайна.
    a = service.predict_one("Отличное качество, очень довольна")
    b = service.predict_one("ОТЛИЧНОЕ качество!!!! очень ДОВОЛЬНААА")
    assert a.label == b.label


def test_predictions_do_not_depend_on_previous_requests(service):
    first = service.predict_one("супер, села идеально")
    service.predict_one("кошмар, товар не пришёл")
    service.predict([f"текст {i}" for i in range(20)])
    assert service.predict_one("супер, села идеально") == first


def test_batch_matches_single(service):
    texts = ["очень плохо сшито", "нормально за свои деньги", "всё понравилось"]
    assert service.predict(texts) == [service.predict_one(t) for t in texts]


def test_load_fails_with_readable_message_when_model_missing(tmp_path):
    with pytest.raises(ModelLoadError, match="model.joblib"):
        ModelService.load(tmp_path)


def test_load_fails_on_corrupted_metadata(tmp_path, toy_model_dir):
    import shutil

    shutil.copytree(toy_model_dir, tmp_path / "m")
    (tmp_path / "m" / "model_meta.json").write_text(json.dumps({"no_version": 1}))
    with pytest.raises(ModelLoadError):
        ModelService.load(tmp_path / "m")


def test_softmax_fallback_for_models_without_predict_proba(toy_model_dir):
    class NoProba:
        classes_ = np.array(["a", "b"])

        def decision_function(self, texts):
            return np.array([[2.0, 0.0]] * len(texts))

    svc = ModelService(NoProba(), {"model_version": "x"})
    pred = svc.predict_one("что угодно")
    assert pred.label == "a" and sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
