"""Tests for Ceylin's training code: training/train.py,
training/configs/train.yaml and training/profile_training.py.

Uses a tiny toy dataset; no MLflow server or real data needed.
"""

import cProfile

import numpy as np
import optuna
import pandas as pd
import pytest
from omegaconf import OmegaConf

from training import profile_training, train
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


# The search space and settings the code used before they moved to the config.
# If these change, the Optuna search (and the model) changes too.
ORIGINAL_SEARCH = {
    "classifier": ["logreg", "linearsvc"],
    "C": {"low": 0.01, "high": 10.0, "log": True},
    "ngram_max": {"low": 1, "high": 2},
    "min_df": {"low": 1, "high": 5},
    "max_features": [20_000, 50_000, 100_000],
    "sublinear_tf": [True, False],
}


def test_config_keeps_the_original_hyperparameters():
    config = train.load_config()

    assert config.trials == 20
    assert config.sampler_seed == 42
    assert config.token_cache is True
    assert OmegaConf.to_container(config.model) == {
        "logreg_max_iter": 1000,
        "linearsvc_max_iter": 5000,
    }
    assert OmegaConf.to_container(config.search) == ORIGINAL_SEARCH


def test_config_values_can_be_overridden_for_one_run():
    config = train.load_config(["trials=3", "search.C.high=5", "model.logreg_max_iter=2000"])

    assert config.trials == 3
    assert config.search.C.high == 5
    assert config.model.logreg_max_iter == 2000
    # the file itself is not changed
    assert train.load_config().trials == 20


def test_suggest_params_reads_the_search_space_from_the_config():
    search = OmegaConf.to_container(train.load_config().search)
    chosen = {
        "classifier": "linearsvc",
        "C": 0.5,
        "ngram_max": 2,
        "min_df": 3,
        "max_features": 50_000,
        "sublinear_tf": False,
    }

    params = train.suggest_params(optuna.trial.FixedTrial(chosen), search)

    assert params == chosen


@pytest.mark.parametrize(
    ("classifier", "expected_max_iter"), [("logreg", 1000), ("linearsvc", 5000)]
)
def test_build_pipeline_takes_max_iter_from_the_config(classifier, expected_max_iter):
    params = {
        "classifier": classifier,
        "C": 1.0,
        "ngram_max": 1,
        "min_df": 1,
        "max_features": 1000,
        "sublinear_tf": True,
    }

    default = build_pipeline(params)
    custom = build_pipeline(params, {"logreg_max_iter": 7, "linearsvc_max_iter": 7})

    assert default.named_steps["classifier"].max_iter == expected_max_iter
    assert custom.named_steps["classifier"].max_iter == 7


def _dense(matrix):
    """A numpy array from a sparse or dense matrix."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


@pytest.mark.parametrize("ngram_max", [1, 2])
def test_search_pipeline_gives_exactly_the_same_features_as_the_final_pipeline(ngram_max):
    """The token cache of the Optuna search must not change the model."""
    params = {
        "classifier": "logreg",
        "C": 1.0,
        "ngram_max": ngram_max,
        "min_df": 2,
        "max_features": 30,
        "sublinear_tf": True,
    }
    model_config = {"logreg_max_iter": 1000, "linearsvc_max_iter": 5000}
    x, y = _toy_data()
    tokens = train.analyze_texts(x["text"], ngram_max)

    final = build_pipeline(params, model_config).fit(x, y)
    search = train.build_search_pipeline(params, model_config).fit(tokens, y)

    final_tfidf = final.named_steps["features"].named_transformers_["tfidf"]
    assert search.named_steps["tfidf"].vocabulary_ == final_tfidf.vocabulary_
    final_features = _dense(final.named_steps["features"].transform(x))
    search_features = _dense(search.named_steps["tfidf"].transform(tokens))
    assert np.array_equal(final_features, search_features)
    assert list(search.predict(tokens)) == list(final.predict(x))


def test_profile_report_lists_the_slowest_functions(tmp_path, monkeypatch):
    monkeypatch.setattr(profile_training, "REPORTS_DIR", tmp_path)
    profiler = cProfile.Profile()
    profiler.enable()
    sorted(range(10_000), reverse=True)
    profiler.disable()

    report = profile_training.write_report(profiler, elapsed=1.5, n_trials=3)

    text = report.read_text(encoding="utf-8")
    assert text.startswith("Optuna search with 3 trials: 1.5 s wall time")
    assert "by cumulative time" in text
    assert "by own time" in text
    assert report.with_suffix(".prof").exists()
