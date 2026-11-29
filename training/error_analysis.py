"""Error analysis of the production model on the fixed test set.

Answers: where does the model go wrong?
- confusion matrix (which class is mistaken for which)
- most frequent mistakes (true label -> predicted label)
- macro F1 per product category and per review length
- example reviews for each kind of mistake

The test set is rebuilt with the same split as training/train.py
(same seed), so it is exactly the data the production model was scored on.

Outputs (gitignored): training/reports/
- confusion_matrix.png, per_category.csv, per_length.csv, misclassified.csv
They are also logged to the MLflow experiment "error-analysis".

Usage:
    python training/error_analysis.py
"""

import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import classification_report, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train import (  # noqa: E402
    MODEL_NAME,
    PRODUCTION_ALIAS,
    load_dataset,
    split_data,
)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
EXPERIMENT_NAME = "error-analysis"
LABELS = ["negative", "neutral", "positive"]
EXAMPLES_PER_MISTAKE = 15
RANDOM_SEED = 42
LENGTH_BINS = [0, 100, 250, 600, float("inf")]
LENGTH_NAMES = ["short (<100)", "medium (100-249)", "long (250-599)", "very long (600+)"]


def test_frame() -> pd.DataFrame:
    """The test split with its rating and category (same split as training)."""
    df = load_dataset()
    _, _, x_test, _, _, _ = split_data(df)
    return df.loc[x_test.index, ["text", "rating", "label", "category"]].copy()


def add_predictions(df: pd.DataFrame, model) -> pd.DataFrame:
    """Add the model's prediction, a correct flag and a length bucket."""
    df = df.copy()
    df["prediction"] = list(model.predict(df[["text"]]))
    df["correct"] = df["prediction"] == df["label"]
    df["length_bucket"] = pd.cut(
        df["text"].str.len(), bins=LENGTH_BINS, labels=LENGTH_NAMES, right=False
    ).astype(str)
    return df


def per_group(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows, accuracy and macro F1 for each value of a column."""
    rows = []
    for value, group in df.groupby(column):
        rows.append(
            {
                column: value,
                "rows": len(group),
                "accuracy": round(group["correct"].mean(), 3),
                "macro_f1": round(
                    f1_score(
                        group["label"],
                        group["prediction"],
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                    3,
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("macro_f1").reset_index(drop=True)


def top_mistakes(df: pd.DataFrame) -> pd.DataFrame:
    """How often each true label was predicted as each wrong label."""
    wrong = df[~df["correct"]]
    counts = wrong.groupby(["label", "prediction"]).size().reset_index(name="count")
    counts["share_of_errors"] = (counts["count"] / len(wrong)).round(3)
    return counts.sort_values("count", ascending=False).reset_index(drop=True)


def mistake_examples(df: pd.DataFrame, per_mistake: int) -> pd.DataFrame:
    """A few example reviews for every kind of mistake."""
    wrong = df[~df["correct"]]
    samples = [
        group.sample(n=min(len(group), per_mistake), random_state=RANDOM_SEED)
        for _, group in wrong.groupby(["label", "prediction"])
    ]
    if not samples:
        return wrong.head(0)
    columns = ["label", "prediction", "rating", "category", "text"]
    return pd.concat(samples)[columns].reset_index(drop=True)


def save_confusion_plot(df: pd.DataFrame, path: Path) -> None:
    """Confusion matrix picture (rows = true label, columns = prediction)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay.from_predictions(
        df["label"], df["prediction"], labels=LABELS, cmap="Blues", colorbar=False
    )
    display.ax_.set_title("Production model - test set")
    plt.tight_layout()
    display.figure_.savefig(path, dpi=150)
    plt.close(display.figure_)


def main() -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{PRODUCTION_ALIAS}")
    print(f"Production model: version {version.version}")

    df = add_predictions(test_frame(), model)
    macro_f1 = f1_score(df["label"], df["prediction"], average="macro")
    print(f"Test rows: {len(df)}  Macro F1: {macro_f1:.4f}\n")
    print(classification_report(df["label"], df["prediction"]))

    matrix = pd.DataFrame(
        confusion_matrix(df["label"], df["prediction"], labels=LABELS),
        index=[f"true {label}" for label in LABELS],
        columns=[f"pred {label}" for label in LABELS],
    )
    mistakes = top_mistakes(df)
    by_category = per_group(df, "category")
    by_length = per_group(df, "length_bucket")
    examples = mistake_examples(df, EXAMPLES_PER_MISTAKE)

    print("Confusion matrix:")
    print(matrix.to_string(), "\n")
    print("Most frequent mistakes:")
    print(mistakes.to_string(index=False), "\n")
    print("Macro F1 per category (weakest first):")
    print(by_category.to_string(index=False), "\n")
    print("Macro F1 per review length (weakest first):")
    print(by_length.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    gitignore = REPORTS_DIR / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("*\n!.gitignore\n")
    plot_path = REPORTS_DIR / "confusion_matrix.png"
    save_confusion_plot(df, plot_path)
    by_category.to_csv(REPORTS_DIR / "per_category.csv", index=False)
    by_length.to_csv(REPORTS_DIR / "per_length.csv", index=False)
    examples.to_csv(REPORTS_DIR / "misclassified.csv", index=False)

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"production-v{version.version}"):
        mlflow.log_param("model_version", version.version)
        mlflow.log_metric("test_f1_macro", macro_f1)
        mlflow.log_metric("error_rate", round(1 - df["correct"].mean(), 4))
        for path in REPORTS_DIR.glob("*.*"):
            if path.name != ".gitignore":
                mlflow.log_artifact(str(path))

    print(f"\nReports saved to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
