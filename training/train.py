"""Train the sentiment model with Optuna and log it to MLflow.

Steps:
1. Load data/raw/amazon_reviews.csv and split it 70 / 15 / 15
   (train / validation / test), keeping the class balance.
2. Optional (--include-crawled): add the crawler's reviews from the
   PostgreSQL "reviews" table to the TRAIN split only. They are cleaned,
   labeled by their stars (same rule as the training data) and checked with
   Great Expectations. The test split never changes, so the production
   comparison stays fair.
3. Optuna tries different settings (classifier type, C, n-grams, ...)
   and keeps the one with the best macro F1 on the validation set.
   Every trial is logged to MLflow as a nested run.
4. The best settings are retrained on train + validation and scored
   on the untouched test set.
5. The model is registered as "sentiment-model". It gets the
   "production" alias only if it beats the current production model.

Hyperparameters (number of trials, search space, classifier settings) are in
training/configs/train.yaml and loaded with Hydra. The config of each run is
logged to MLflow as config.yaml.

Project contract: the model takes a DataFrame with a "text" column and
returns the label string (negative / neutral / positive). TF-IDF lives
inside the model, so the API needs no extra preprocessing code.

Usage:
    python training/train.py                     # 20 Optuna trials (from the config)
    python training/train.py --trials 3          # quick test run
    python training/train.py --include-crawled   # also learn from crawled reviews
    python training/train.py search.C.high=5     # change a config value for one run
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from hydra import compose, initialize_config_dir
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # lets "python training/train.py" import the project's own modules
    sys.path.insert(0, str(PROJECT_ROOT))

from data.download_data import NA_LIKE_TEXTS, rating_to_label  # noqa: E402
from data.validate_data import validate_reviews  # noqa: E402

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "amazon_reviews.csv"
DVC_FILE = DATA_PATH.parent / (DATA_PATH.name + ".dvc")
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
CONFIG_NAME = "train"
EXPERIMENT_NAME = "sentiment-training"
MODEL_NAME = "sentiment-model"
PRODUCTION_ALIAS = "production"
# Part of the data split, not a hyperparameter: the test set must never change
RANDOM_SEED = 42
CRAWLED_COLUMNS = ["text", "rating", "label", "source"]

logger = logging.getLogger("training.train")


def load_config(overrides: list[str] | None = None) -> DictConfig:
    """Hyperparameters from training/configs/train.yaml, with optional Hydra overrides."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name=CONFIG_NAME, overrides=overrides or [])


def load_dataset() -> pd.DataFrame:
    """The Hugging Face training data (read so that "n/a" stays text)."""
    df = pd.read_csv(DATA_PATH, keep_default_na=False)
    return df[df["text"].str.strip() != ""]


def split_data(df: pd.DataFrame):
    """Split into train / validation / test, keeping the class balance."""
    x, y = df[["text"]], df["label"]
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=RANDOM_SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_SEED
    )
    return x_train, x_val, x_test, y_train, y_val, y_test


def read_crawled_reviews() -> pd.DataFrame:
    """Raw crawled reviews (text, rating) from PostgreSQL."""
    from monitoring.drift_report import load_current_from_db

    return load_current_from_db()


def prepare_crawled(raw: pd.DataFrame, known_texts: set[str]) -> pd.DataFrame:
    """Clean crawled reviews and label them by their stars.

    Drops empty, placeholder ("n/a", ...) and duplicate texts, and texts that
    are already in the training data.
    """
    df = raw.dropna(subset=["text", "rating"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[~df["text"].str.lower().isin(NA_LIKE_TEXTS)]
    df = df.drop_duplicates(subset="text")
    df = df[~df["text"].isin(known_texts)]
    df["rating"] = df["rating"].astype(int)
    df["label"] = df["rating"].apply(rating_to_label)
    df["source"] = "crawler"
    return df[CRAWLED_COLUMNS].reset_index(drop=True)


def load_crawled(known_texts: set[str]) -> pd.DataFrame:
    """Crawled reviews ready for training; empty if the database is unreachable."""
    try:
        raw = read_crawled_reviews()
    except Exception as error:
        logger.warning("Could not read crawled reviews (%s).", error)
        logger.warning("Training continues with the Hugging Face data only.")
        return pd.DataFrame(columns=CRAWLED_COLUMNS)
    return prepare_crawled(raw, known_texts)


def add_to_train(x_train, y_train, crawled: pd.DataFrame):
    """Append crawled reviews to the train split only."""
    if crawled.empty:
        return x_train, y_train
    x_train = pd.concat([x_train, crawled[["text"]]], ignore_index=True)
    y_train = pd.concat([y_train, crawled["label"]], ignore_index=True)
    return x_train, y_train


def data_version() -> str:
    """Read the DVC md5 of the dataset, so each run records which data it used."""
    for line in DVC_FILE.read_text().splitlines():
        if "md5:" in line:
            return line.split("md5:")[1].strip()
    return "unknown"


def build_pipeline(params: dict, model_config: dict | None = None) -> Pipeline:
    """TF-IDF on the "text" column, followed by a linear classifier.

    model_config holds the classifier settings Optuna does not tune (max_iter);
    by default they come from training/configs/train.yaml.
    """
    if model_config is None:
        model_config = OmegaConf.to_container(load_config().model)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, params["ngram_max"]),
        min_df=params["min_df"],
        max_features=params["max_features"],
        sublinear_tf=params["sublinear_tf"],
    )
    features = ColumnTransformer([("tfidf", vectorizer, "text")])
    classifier = build_classifier(params, model_config)
    return Pipeline([("features", features), ("classifier", classifier)])


def build_classifier(params: dict, model_config: dict):
    """LogisticRegression or LinearSVC with the trial's C."""
    if params["classifier"] == "logreg":
        return LogisticRegression(C=params["C"], max_iter=model_config["logreg_max_iter"])
    return LinearSVC(C=params["C"], max_iter=model_config["linearsvc_max_iter"])


def analyze_texts(texts: pd.Series, ngram_max: int) -> list[list[str]]:
    """The tokens of each text, exactly as the TF-IDF step of build_pipeline makes them."""
    analyzer = TfidfVectorizer(ngram_range=(1, ngram_max)).build_analyzer()
    return [analyzer(text) for text in texts]


def _already_analyzed(tokens: list[str]) -> list[str]:
    """TF-IDF analyzer for texts that analyze_texts has already split into tokens."""
    return tokens


def build_search_pipeline(params: dict, model_config: dict) -> Pipeline:
    """Same model as build_pipeline, but for texts already split into tokens.

    Only for the Optuna search: profiling showed that most of the search time went into
    TF-IDF splitting the same reviews into tokens again in every trial. With the tokens
    made once (analyze_texts) the features are exactly the same. The final model is built
    with build_pipeline, because the API sends raw text.
    """
    vectorizer = TfidfVectorizer(
        analyzer=_already_analyzed,
        min_df=params["min_df"],
        max_features=params["max_features"],
        sublinear_tf=params["sublinear_tf"],
    )
    classifier = build_classifier(params, model_config)
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def suggest_params(trial: optuna.Trial, search: dict) -> dict:
    """The settings Optuna is allowed to try (search space from the config)."""
    return {
        "classifier": trial.suggest_categorical("classifier", search["classifier"]),
        "C": trial.suggest_float(
            "C", search["C"]["low"], search["C"]["high"], log=search["C"]["log"]
        ),
        "ngram_max": trial.suggest_int(
            "ngram_max", search["ngram_max"]["low"], search["ngram_max"]["high"]
        ),
        "min_df": trial.suggest_int("min_df", search["min_df"]["low"], search["min_df"]["high"]),
        "max_features": trial.suggest_categorical("max_features", search["max_features"]),
        "sublinear_tf": trial.suggest_categorical("sublinear_tf", search["sublinear_tf"]),
    }


def tune(x_train, y_train, x_val, y_val, n_trials: int, config: DictConfig) -> optuna.Study:
    """Run the Optuna search; each trial becomes a nested MLflow run.

    With config.token_cache, each review is split into tokens once per n-gram setting
    and every trial reuses the tokens (same features, faster search).
    """
    search = OmegaConf.to_container(config.search)
    model_config = OmegaConf.to_container(config.model)
    token_cache: dict[int, tuple[list[list[str]], list[list[str]]]] = {}

    def tokens_for(ngram_max: int) -> tuple[list[list[str]], list[list[str]]]:
        if ngram_max not in token_cache:
            token_cache[ngram_max] = (
                analyze_texts(x_train["text"], ngram_max),
                analyze_texts(x_val["text"], ngram_max),
            )
        return token_cache[ngram_max]

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, search)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            if config.token_cache:
                train_tokens, val_tokens = tokens_for(params["ngram_max"])
                model = build_search_pipeline(params, model_config).fit(train_tokens, y_train)
                predictions = model.predict(val_tokens)
            else:
                model = build_pipeline(params, model_config).fit(x_train, y_train)
                predictions = model.predict(x_val)
            score = f1_score(y_val, predictions, average="macro")
            mlflow.log_params(params)
            mlflow.log_metric("val_f1_macro", score)
        logger.info("Trial %d: val macro F1 = %.4f", trial.number, score)
        return score

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.sampler_seed)
    )
    study.optimize(objective, n_trials=n_trials)
    return study


def production_score(client: MlflowClient) -> float | None:
    """Test macro F1 of the current production model, or None if there is none."""
    try:
        version = client.get_model_version_by_alias(MODEL_NAME, PRODUCTION_ALIAS)
    except MlflowException:
        return None
    return client.get_run(version.run_id).data.metrics.get("test_f1_macro")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials", type=int, default=None, help="number of Optuna trials (default: config)"
    )
    parser.add_argument("--include-crawled", action="store_true")
    parser.add_argument(
        "overrides", nargs="*", help="Hydra overrides for the config, e.g. search.C.high=5"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.overrides)
    n_trials = args.trials if args.trials is not None else config.trials

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = load_dataset()
    x_train, x_val, x_test, y_train, y_val, y_test = split_data(df)

    crawled = pd.DataFrame(columns=CRAWLED_COLUMNS)
    if args.include_crawled:
        crawled = load_crawled(set(df["text"]))
        logger.info("Crawled reviews added to the train split: %d", len(crawled))
        if not crawled.empty:
            combined = pd.concat(
                [df[["text", "rating", "label"]], crawled[["text", "rating", "label"]]]
            )
            if not validate_reviews(combined):
                logger.error("Crawled reviews failed validation. Training stopped.")
                sys.exit(1)
            x_train, y_train = add_to_train(x_train, y_train, crawled)

    logger.info("Train: %d  Validation: %d  Test: %d", len(x_train), len(x_val), len(x_test))
    logger.info("Running %d Optuna trials (MLflow: %s)", n_trials, tracking_uri)

    with mlflow.start_run(run_name="optuna-search"):
        study = tune(x_train, y_train, x_val, y_val, n_trials, config)
        best_params = study.best_params
        logger.info("Best validation macro F1: %.4f", study.best_value)
        logger.info("Best settings: %s", best_params)

        x_full = pd.concat([x_train, x_val])
        y_full = pd.concat([y_train, y_val])
        model_config = OmegaConf.to_container(config.model)
        model = build_pipeline(best_params, model_config).fit(x_full, y_full)
        predictions = model.predict(x_test)

        test_f1 = f1_score(y_test, predictions, average="macro")
        test_accuracy = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions)
        logger.info("Test macro F1: %.4f  Test accuracy: %.4f", test_f1, test_accuracy)
        logger.info("Classification report:\n%s", report)

        mlflow.log_params(best_params)
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "train_rows": len(x_full),
                "data_md5": data_version(),
                "include_crawled": args.include_crawled,
                "crawled_rows": len(crawled),
            }
        )
        mlflow.log_metrics(
            {
                "best_val_f1_macro": study.best_value,
                "test_f1_macro": test_f1,
                "test_accuracy": test_accuracy,
            }
        )
        mlflow.log_text(report, "classification_report.txt")
        mlflow.log_text(OmegaConf.to_yaml(config), "config.yaml")

        sample = x_test.head(5)
        model_info = mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=x_test.head(3),
        )

    registered = mlflow.register_model(model_info.model_uri, MODEL_NAME)
    client = MlflowClient()
    current = production_score(client)
    if current is None or test_f1 > current:
        client.set_registered_model_alias(MODEL_NAME, PRODUCTION_ALIAS, registered.version)
        logger.info("Version %s is now '%s'.", registered.version, PRODUCTION_ALIAS)
    else:
        logger.info(
            "Version %s registered, but production stays (production F1 %.4f >= new F1 %.4f).",
            registered.version,
            current,
            test_f1,
        )


if __name__ == "__main__":
    main()
