"""Tests for Ceylin's training code: training/train.py.

Uses a tiny toy dataset; no MLflow server or real data needed.
"""

import pandas as pd
import pytest

from training import train
from training.train import build_pipeline

TOY_TEXTS = {
    "positive": [
        "great product, love it",
        "excellent quality, very happy",
        "works perfectly, highly recommend",
    ],
    "neutral": [
        "it is okay, nothing special",
        "average quality, does the job",
        "fine but not great",
    ],
    "negative": [
        "terrible, broke after a day",
        "awful quality, waste of money",
        "does not work, very disappointed",
    ],
}


def _toy_data():
    rows = [(text, label) for label, texts in TOY_TEXTS.items() for text in texts] * 5
    df = pd.DataFrame(rows, columns=["text", "label"])
    return df[["text"]], df["label"]


@pytest.mark.parametrize("classifier", ["logreg", "linearsvc"])
def test_pipeline_takes_text_column_and_returns_labels(classifier):
    """Project contract: DataFrame with a "text" column in, label strings out."""
    params = {
        "classifier": classifier,
        "C": 1.0,
        "ngram_max": 2,
        "min_df": 1,
        "max_features": 1000,
        "sublinear_tf": True,
    }
    x, y = _toy_data()
    model = build_pipeline(params).fit(x, y)

    new_reviews = pd.DataFrame({"text": ["love it, excellent", "terrible, waste of money"]})
    predictions = list(model.predict(new_reviews))

    assert set(predictions) <= {"negative", "neutral", "positive"}
    assert predictions == ["positive", "negative"]


def test_data_version_reads_md5_from_dvc_file(tmp_path, monkeypatch):
    dvc_file = tmp_path / "amazon_reviews.csv.dvc"
    dvc_file.write_text(
        "outs:\n- md5: abc123\n  size: 10\n  hash: md5\n  path: amazon_reviews.csv\n"
    )
    monkeypatch.setattr(train, "DVC_FILE", dvc_file)
    assert train.data_version() == "abc123"


def test_prepare_crawled_cleans_and_labels_by_stars():
    raw = pd.DataFrame(
        {
            "text": [
                "Great product",
                "  ",
                "n/a",
                "Great product",
                "Already in training data",
                "It is okay",
                None,
            ],
            "rating": [5, 4, 3, 5, 2, 3, 1],
        }
    )
    known = {"Already in training data"}

    crawled = train.prepare_crawled(raw, known)

    # empty, "n/a", duplicate, known and missing texts are removed
    assert crawled["text"].tolist() == ["Great product", "It is okay"]
    assert crawled["label"].tolist() == ["positive", "neutral"]
    assert set(crawled["source"]) == {"crawler"}


def test_add_to_train_changes_only_the_train_split():
    x_train = pd.DataFrame({"text": ["a", "b"]})
    y_train = pd.Series(["positive", "negative"])
    crawled = pd.DataFrame(
        {"text": ["c"], "rating": [3], "label": ["neutral"], "source": ["crawler"]}
    )

    new_x, new_y = train.add_to_train(x_train, y_train, crawled)

    assert new_x["text"].tolist() == ["a", "b", "c"]
    assert new_y.tolist() == ["positive", "negative", "neutral"]


def test_add_to_train_with_no_crawled_reviews_keeps_data():
    x_train = pd.DataFrame({"text": ["a"]})
    y_train = pd.Series(["positive"])
    empty = pd.DataFrame(columns=train.CRAWLED_COLUMNS)

    new_x, new_y = train.add_to_train(x_train, y_train, empty)

    assert new_x is x_train
    assert new_y is y_train


def test_load_crawled_returns_empty_when_database_is_down(monkeypatch):
    def broken_db():
        raise ConnectionError("database is down")

    monkeypatch.setattr(train, "read_crawled_reviews", broken_db)

    crawled = train.load_crawled(set())

    assert crawled.empty
    assert list(crawled.columns) == train.CRAWLED_COLUMNS
