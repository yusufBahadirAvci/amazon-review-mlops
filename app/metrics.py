"""Prometheus metrics: HTTP requests, predictions per label and the loaded model version."""

from collections.abc import Iterable

from fastapi import FastAPI
from prometheus_client import Counter, Gauge
from prometheus_fastapi_instrumentator import Instrumentator

LABELS = ("negative", "neutral", "positive")

PREDICTIONS = Counter(
    "sentiment_predictions_total", "Number of classified texts per predicted label", ["label"]
)
# Start every label at 0, so Prometheus shows it before the first prediction
for _label in LABELS:
    PREDICTIONS.labels(label=_label)

# The value is always 1; the version is in the label
MODEL_INFO = Gauge("sentiment_model_info", "Version of the loaded sentiment model", ["version"])


def record_predictions(labels: Iterable[str]) -> None:
    for label in labels:
        PREDICTIONS.labels(label=label).inc()


def record_model_version(version: str) -> None:
    # Remove the previous version, so only the loaded one is exposed
    MODEL_INFO.clear()
    MODEL_INFO.labels(version=version).set(1)


def setup_metrics(app: FastAPI) -> None:
    """Count requests and expose GET /metrics (process metrics need Linux, e.g. Docker)."""
    Instrumentator(
        should_group_status_codes=False,
        # Regular expressions; Prometheus and the Docker healthcheck call these all the time
        excluded_handlers=["^/metrics$", "^/health$"],
    ).instrument(app).expose(app, include_in_schema=False)
