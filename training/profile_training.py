"""Profile the Optuna search of training/train.py with cProfile (Module 4).

Runs the same steps as train.py up to the search (load the data, split it,
run the Optuna trials) under cProfile. The trial runs are logged to a
temporary local MLflow store that is deleted afterwards, so no MLflow server
is needed, the model registry is not touched and no model is registered.

Output (gitignored): training/reports/
- profile_<time>.prof  full cProfile data (open with pstats or snakeviz)
- profile_<time>.txt   the slowest functions: by cumulative time and by own time

Usage:
    python training/profile_training.py                 # 3 trials
    python training/profile_training.py --trials 5
    python training/profile_training.py search.min_df.low=2   # Hydra overrides work too
"""

import argparse
import cProfile
import io
import logging
import pstats
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import mlflow
import optuna

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    # lets "python training/profile_training.py" import the project's own modules
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train import load_config, load_dataset, split_data, tune  # noqa: E402

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
DEFAULT_TRIALS = 3
TOP_CUMULATIVE = 25
TOP_OWN_TIME = 15

logger = logging.getLogger("training.profile")


def profile_search(n_trials: int, overrides: list[str]) -> tuple[cProfile.Profile, float]:
    """Run data loading, split and the Optuna search under cProfile."""
    config = load_config(overrides)
    profiler = cProfile.Profile()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        mlflow.set_tracking_uri(Path(tmp).as_uri())
        mlflow.set_experiment("profiling")
        start = time.perf_counter()
        profiler.enable()
        df = load_dataset()
        x_train, x_val, _, y_train, y_val, _ = split_data(df)
        with mlflow.start_run(run_name="profile"):
            tune(x_train, y_train, x_val, y_val, n_trials, config)
        profiler.disable()
        elapsed = time.perf_counter() - start
    return profiler, elapsed


def write_report(profiler: cProfile.Profile, elapsed: float, n_trials: int) -> Path:
    """Save the raw profile and a readable text report; return the text report's path."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profiler.dump_stats(REPORTS_DIR / f"profile_{stamp}.prof")

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stream.write(f"Optuna search with {n_trials} trials: {elapsed:.1f} s wall time\n\n")
    stream.write("=== Slowest functions by cumulative time (including what they call) ===\n")
    stats.sort_stats("cumulative").print_stats(TOP_CUMULATIVE)
    stream.write("=== Slowest functions by own time (excluding what they call) ===\n")
    stats.sort_stats("tottime").print_stats(TOP_OWN_TIME)

    report = REPORTS_DIR / f"profile_{stamp}.txt"
    report.write_text(stream.getvalue(), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "overrides", nargs="*", help="Hydra overrides for the config, e.g. search.C.high=5"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    logger.info("Profiling %d Optuna trials (temporary MLflow store, no registry)", args.trials)

    profiler, elapsed = profile_search(args.trials, args.overrides)
    report = write_report(profiler, elapsed, args.trials)

    print(report.read_text(encoding="utf-8"))
    logger.info("Wall time: %.1f s. Report: %s", elapsed, report.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
