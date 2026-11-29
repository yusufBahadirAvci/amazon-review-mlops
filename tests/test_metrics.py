import pytest
from prometheus_client import REGISTRY

from app.db import database_is_up
from app.main import app
from app.ml_model import ModelUnavailableError

REVIEWS = ["I love it, great quality.", "It is okay, nothing special.", "It broke after two days."]


def predictions_count(label):
    return REGISTRY.get_sample_value("sentiment_predictions_total", {"label": label})


def model_info(version):
    return REGISTRY.get_sample_value("sentiment_model_info", {"version": version})


def request_count(handler, method="GET", status="200"):
    labels = {"handler": handler, "method": method, "status": status}
    return REGISTRY.get_sample_value("http_requests_total", labels) or 0


def test_metrics_returns_200(api_client):
    response = api_client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    # Every label is visible, even before the first prediction
    for label in ("negative", "neutral", "positive"):
        assert f'sentiment_predictions_total{{label="{label}"}}' in response.text


# The counters are global to the process, so the tests compare before and after
@pytest.mark.parametrize("label", ["negative", "neutral", "positive"])
def test_prediction_increases_label_counter(api_client, model_store, model_settings, label):
    model_store.load(model_settings)
    before = predictions_count(label)

    api_client.post("/api/predict", json={"texts": REVIEWS})

    assert predictions_count(label) == before + 1


def test_counter_unchanged_when_model_is_unavailable(api_client):
    before = predictions_count("positive")

    assert api_client.post("/api/predict", json={"texts": REVIEWS}).status_code == 503

    assert predictions_count("positive") == before


def test_model_version_follows_reload(api_client, model_store, model_settings):
    model_store.load(model_settings)
    assert model_info("1") == 1

    api_client.post("/api/model/reload")

    assert model_info("2") == 1
    assert model_info("1") is None


def test_model_version_kept_after_failed_reload(model_store, model_settings, model_loader):
    model_store.load(model_settings)
    model_loader.fail = True

    with pytest.raises(ModelUnavailableError):
        model_store.load(model_settings)

    assert model_info("1") == 1


def test_requests_are_counted_with_latency(api_client):
    latency = ("http_request_duration_seconds_count", {"handler": "/api/reviews", "method": "GET"})
    count_before = request_count("/api/reviews")
    latency_before = REGISTRY.get_sample_value(*latency) or 0

    api_client.get("/api/reviews")

    assert request_count("/api/reviews") == count_before + 1
    assert REGISTRY.get_sample_value(*latency) == latency_before + 1


def test_error_status_codes_are_counted(api_client):
    before = request_count("/api/predict", "POST", "400")

    api_client.post("/api/predict", json={"texts": []})

    assert request_count("/api/predict", "POST", "400") == before + 1


def test_metrics_and_health_are_not_counted(api_client):
    app.dependency_overrides[database_is_up] = lambda: True
    api_client.get("/health")
    api_client.get("/metrics")

    text = api_client.get("/metrics").text

    assert 'handler="/health"' not in text
    assert 'handler="/metrics"' not in text
