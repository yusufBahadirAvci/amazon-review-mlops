"""Tests for Ceylin's error analysis: training/error_analysis.py.

Uses a tiny hand-made table; no MLflow, database or real data needed.
"""

import pandas as pd

from training.error_analysis import (
    add_predictions,
    mistake_examples,
    per_group,
    top_mistakes,
)


class FakeModel:
    """Predicts a fixed answer for each text."""

    answers = {
        "good": "positive",
        "fine but slow shipping": "negative",
        "bad": "negative",
        "okay": "neutral",
    }

    def predict(self, df: pd.DataFrame) -> list[str]:
        return [self.answers[text] for text in df["text"]]


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": ["good", "fine but slow shipping", "bad", "okay"],
            "rating": [5, 3, 1, 3],
            "label": ["positive", "neutral", "negative", "neutral"],
            "category": ["Toys", "Toys", "Baby", "Baby"],
        }
    )


def test_add_predictions_marks_correct_and_length():
    df = add_predictions(_frame(), FakeModel())

    assert df["correct"].tolist() == [True, False, True, True]
    assert set(df["length_bucket"]) == {"short (<100)"}


def test_top_mistakes_counts_label_and_prediction_pairs():
    df = add_predictions(_frame(), FakeModel())

    mistakes = top_mistakes(df)

    assert mistakes.to_dict("records") == [
        {
            "label": "neutral",
            "prediction": "negative",
            "count": 1,
            "share_of_errors": 1.0,
        }
    ]


def test_per_group_scores_each_category():
    df = add_predictions(_frame(), FakeModel())

    by_category = per_group(df, "category").set_index("category")

    assert by_category.loc["Baby", "accuracy"] == 1.0
    assert by_category.loc["Toys", "accuracy"] == 0.5
    assert by_category.loc["Toys", "rows"] == 2


def test_mistake_examples_returns_wrong_rows_only():
    df = add_predictions(_frame(), FakeModel())

    examples = mistake_examples(df, per_mistake=5)

    assert examples["text"].tolist() == ["fine but slow shipping"]
    assert list(examples.columns) == [
        "label",
        "prediction",
        "rating",
        "category",
        "text",
    ]
