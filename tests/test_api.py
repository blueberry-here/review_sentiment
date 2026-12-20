import pytest
from fastapi.testclient import TestClient

from sentiment.api import create_app
from sentiment.config import InferenceConfig
from sentiment.inference import ModelLoadError


def make_config(model_dir, max_len=200):
    return InferenceConfig(
        model_dir=model_dir, max_text_length=max_len, host="127.0.0.1", port=8000, log_level="info"
    )


@pytest.fixture(scope="module")
def client(toy_model_dir):
    with TestClient(create_app(make_config(toy_model_dir))) as test_client:
        yield test_client


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {"status": "ok", "model_loaded": True, "model_version": "toy-test"}


def test_predict_success_and_response_schema(client):
    response = client.post("/predict", json={"text": "Отличное платье, всё понравилось!"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"label", "probabilities", "model_version"}
    assert body["label"] == "positive"
    assert body["model_version"] == "toy-test"
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize(
    "payload",
    [{}, {"text": ""}, {"text": "   "}, {"text": 123}, {"text": "ок", "extra": 1}, {"wrong": "x"}],
)
def test_predict_rejects_invalid_input_with_422(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert body["detail"] and {"field", "message"} <= set(body["detail"][0])


def test_predict_rejects_malformed_json(client):
    response = client.post(
        "/predict", content="{не json", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422


def test_predict_rejects_too_long_text(toy_model_dir):
    with TestClient(create_app(make_config(toy_model_dir, max_len=10))) as small:
        response = small.post("/predict", json={"text": "очень длинный отзыв"})
    assert response.status_code == 422
    assert "длиннее 10" in response.json()["detail"][0]["message"]


def test_unknown_route_returns_json_404(client):
    response = client.get("/nope")
    assert response.status_code == 404 and response.json()["error"] == "http_error"


def test_docs_and_openapi_available(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict"} <= set(schema["paths"])


def test_model_info_exposes_metadata(client):
    assert client.get("/model-info").json()["model_version"] == "toy-test"


def test_app_fails_fast_with_readable_error_when_model_missing(tmp_path):
    with pytest.raises(ModelLoadError, match="model.joblib"):
        with TestClient(create_app(make_config(tmp_path))):
            pass
