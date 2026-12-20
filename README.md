# Amazon Review Sentiment - MLOps Project

An end-to-end MLOps system that classifies English Amazon product reviews as negative, neutral or positive. It covers the full life cycle of a model: versioned data, training, deployment as an API, monitoring and automatic retraining. The goal is to notice when new reviews differ from the training data, and to replace the production model only when a new one is better.

## Architecture

```mermaid
flowchart TD
    amazon["Amazon page (live URL or saved HTML)"] --> crawler["Crawler"]
    crawler --> db[("PostgreSQL: reviews")]
    hf["Hugging Face dataset"] --> csv["Training CSV (DVC)"]

    subgraph retrain ["Auto-retrain pipeline"]
        drift["Drift check (Evidently)"] -->|drift detected| validation["Data validation (Great Expectations)"]
        validation -->|valid| training["Training (scikit-learn, Optuna)"]
    end

    scheduler["Local scheduler"] -->|daily by default| drift
    db -->|current reviews| drift
    csv -->|reference data| drift
    csv --> validation
    csv --> training
    training --> registry["MLflow Model Registry"]
    registry -->|production version changed| reload["POST /api/model/reload"]
    reload --> predict["POST /api/predict"]
    client["Client"] --> predict
    prometheus["Prometheus"] -->|every 15 s| metrics["GET /metrics"]

    subgraph api ["FastAPI"]
        reload
        predict
        metrics
    end
```

The crawler, which is part of the FastAPI app, stores reviews in PostgreSQL. A local scheduler regularly starts the retrain pipeline, which compares the stored reviews with the training data. If it finds drift, it validates the training data and trains a new model. The new version gets the `production` alias in MLflow only if its test macro F1 is strictly higher than that of the current production model. In that case, the pipeline asks the API to reload the model. Prometheus collects metrics from the API.

The scheduler runs on the local machine, because a GitHub Actions cron job could not reach our local MLflow and PostgreSQL.

## Tech stack

| Tool | What we use it for |
|---|---|
| Python 3.12 | Programming language |
| FastAPI, Uvicorn | Web API |
| requests, BeautifulSoup, lxml | Crawler |
| PostgreSQL 15, SQLAlchemy | Storing crawled reviews |
| DVC, DagsHub | Dataset versioning and remote storage |
| Great Expectations | Data validation |
| scikit-learn | Model (TF-IDF with LogisticRegression or LinearSVC) |
| Optuna | Hyperparameter tuning |
| MLflow 2.22.4 | Experiment tracking and model registry |
| Evidently | Drift report |
| Prometheus | API and model metrics |
| Docker, Docker Compose | Running all services |
| GitHub Actions, ghcr.io | CI/CD and image registry |
| pytest, ruff, pre-commit | Tests and code quality |

## Repository structure

| Path | Content |
|---|---|
| `app/` | FastAPI app: API, model loading, metrics, database models |
| `app/crawler/` | Review crawler and HTML parser |
| `data/` | Dataset download and validation; `data/raw/` holds the DVC file |
| `training/` | Model training with Optuna and MLflow |
| `monitoring/` | Drift report, retrain pipeline and scheduler |
| `tests/` | Tests, which need no running MLflow, PostgreSQL or internet connection |
| `.github/workflows/` | CI/CD workflow |
| `docker-compose.yml`, `Dockerfile` | Services and API image |
| `prometheus.yml` | Prometheus configuration |
| `prometheus-alerts.yml`, `prometheus-alerts.test.yml` | Prometheus alert rules and their promtool tests |
| `requirements.txt` | All packages with pinned versions |
| `requirements-api.txt` | Packages for the API image (versions come from `requirements.txt`) |

## Quick start

**Prerequisites:** Python 3.12, Docker Desktop and Git. The commands below work in Git Bash.

1. Clone the repository and install the packages:

   ```bash
   git clone https://github.com/yusufBahadirAvci/amazon-review-mlops.git
   cd amazon-review-mlops
   python -m venv .venv
   source .venv/Scripts/activate   # Linux and macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Create `.env` and fill in your own database name, user and password. Change `POSTGRES_PORT` if port 5432 is already in use.

   ```bash
   cp .env.example .env
   ```

3. Get the data with **one** of these options:

   ```bash
   # Option A: the versioned dataset. You need access to our DagsHub repository
   # and your own token, set with "dvc remote modify dagshub --local ..."
   dvc pull

   # Option B: build the dataset from Hugging Face
   python data/download_data.py
   ```

4. Start all services:

   ```bash
   docker compose up -d --build
   ```

5. Only the first time: train a model and load it into the API. Until then, `/api/predict` answers 503.

   ```bash
   python training/train.py
   curl -X POST http://localhost:8000/api/model/reload
   ```

| Service | URL |
|---|---|
| API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |

> **Warning:** never run `docker compose down -v`. It deletes the database, MLflow and Prometheus volumes. Use `docker compose stop` instead.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Classify 1 to 100 texts |
| `POST /api/model/reload` | Load the current production model |
| `GET /health` | State of the database and the model |
| `GET /metrics` | Prometheus metrics |
| `POST /api/crawler/url` | Crawl a live Amazon page |
| `POST /api/crawler/html` | Import a saved Amazon page |
| `GET /api/reviews` | List stored reviews (filters: `source`, `marketplace`, `limit`) |
| `GET /` | Demo page: analyze the reviews of one Amazon product page in the browser |
| `POST /api/analyze` | Crawl a live Amazon page, classify its reviews and compare them with the stars |
| `POST /api/analyze/html` | Same analysis for an uploaded saved Amazon page |

Errors raised by the app have the form `{"error": "...", "hint": "..."}`. Invalid input returns 400. The examples below show responses from our running system, so the model version can differ on your machine.

**Predict.** Each text can have up to 5000 characters and must not be blank. Without a loaded model, the endpoint returns 503.

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it, great quality.", "It broke after two days."]}'
```

```json
{"predictions": ["positive", "negative"], "model_version": "3"}
```

**Reload the model.** The API loads the model with the alias `production` at startup. This endpoint loads it again without a restart. If the reload fails, the old model keeps working.

```bash
curl -X POST http://localhost:8000/api/model/reload
```

```json
{"model_version": "3", "previous_version": "3"}
```

**Health.** Returns 503 if the database is down.

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "database": "up", "model": "loaded", "model_version": "3"}
```

## Crawler

The crawler reads the reviews on one Amazon page and stores them in the PostgreSQL table `reviews`. It has two modes:

- **Live mode** downloads the page:

  ```bash
  curl -X POST http://localhost:8000/api/crawler/url \
    -H "Content-Type: application/json" \
    -d '{"url": "https://www.amazon.com/product-reviews/B0EXAMPLE1"}'
  ```

  `B0EXAMPLE1` is a placeholder; use a real product ID.

- **HTML file mode** reads a page that you saved in your browser (up to 5 MB). `source_url` is optional:

  ```bash
  curl -X POST http://localhost:8000/api/crawler/html \
    -F "file=@reviews.html" \
    -F "source_url=https://www.amazon.com/product-reviews/B0EXAMPLE1"
  ```

**English only.** The supported marketplaces are amazon.com, amazon.co.uk, amazon.ca, amazon.com.au and amazon.in. Other URLs are rejected with 400. Translated reviews and reviews from other countries are skipped.

**No anti-bot evasion.** The crawler identifies itself honestly in its user agent, waits 2 seconds before each request and does not try to bypass captchas or blocks. If Amazon blocks a request, the API returns 503 and suggests the HTML file mode.

Reviews without text or a valid rating are skipped, and so are duplicates. One run processes at most 100 reviews. Reviewer names are not stored.

Duplicates are found with a hash of the product ID and the review text. So always upload a saved page together with its product URL (`source_url`, or the URL field on the demo page): without it the product ID is empty, and if the same page is uploaded again later with the URL, its reviews are stored a second time.

## Docker

| Service | Image | Port | Data volume |
|---|---|---|---|
| `postgres-db` | `postgres:15-alpine` | 5432 (set with `POSTGRES_PORT`) | `postgres_data` |
| `mlflow-server` | `ghcr.io/mlflow/mlflow:v2.22.4` | 5000 | `mlflow_data` |
| `api` | built from `Dockerfile` | 8000 | none |
| `prometheus` | `prom/prometheus:v3.16.0` | 9090 | `prometheus_data` |

All services share the network `mlops-network`. The API waits for a healthy database and retries for up to 60 seconds if MLflow is not ready yet. If MLflow stays unavailable, the API still starts.

The API image is built in two stages, both based on `python:3.12-slim`:

1. **Builder:** installs `requirements-api.txt` into a virtual environment, with `requirements.txt` as version constraints. The main model packages therefore have the same versions as in training.
2. **Runtime:** contains only this virtual environment and `app/`, and runs as a non-root user.

## CI/CD

GitHub Actions ([ci.yml](.github/workflows/ci.yml)) runs on every pull request and every push to `main`:

1. **Test job:** `ruff check`, `ruff format --check`, the pre-commit hooks and `pytest`.
2. **Docker job:** builds the API image if the test job passed.

On pushes to `main`, the image is also pushed to the GitHub Container Registry as `ghcr.io/yusufbahadiravci/amazon-review-mlops`, tagged with `latest` and the commit SHA.

The same hooks and tests run locally with `pre-commit run --all-files`. Run `pre-commit install` once to start them on every commit.

## Load testing

[`tests/locustfile.py`](tests/locustfile.py) is a [Locust](https://locust.io/) load test. Each simulated user sends 1-5 short reviews to `POST /api/predict` (5 of 6 requests) or calls `GET /health` (1 of 6), and waits 0.5-2 seconds between requests. A prediction counts as failed if the status is not 200 or the number of labels does not match the number of texts. It is not collected by pytest and needs the running API.

```bash
docker compose up -d
locust -f tests/locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 1m \
    --csv monitoring/reports/loadtest --html monitoring/reports/loadtest.html
```

Result on 20 Dec 2026 (API in Docker on a laptop, production model version 3, 20 users for 1 minute):

| Endpoint | Requests | Failures | Median | p95 | p99 | Max |
|---|---|---|---|---|---|---|
| `POST /api/predict` | 740 | 0 | 56 ms | 67 ms | 78 ms | 336 ms |
| `GET /health` | 145 | 0 | 9 ms | 24 ms | 52 ms | 57 ms |
| **All** | **885** | **0** | 55 ms | 66 ms | 78 ms | 336 ms |

About 15 requests per second with no failures. The slowest request (336 ms) was one of the first; after that the predictions took about 60 ms, far below the 1-second threshold of the `HighLatency` alert. The request rate is set by the users' waiting time, so this test shows the behavior under a realistic load, not the maximum capacity of the API.

## Monitoring with Prometheus

The API exposes its metrics at `GET /metrics`, and Prometheus collects them every 15 seconds. The state of the connection is shown at http://localhost:9090/targets.

| Metric | Meaning |
|---|---|
| `sentiment_predictions_total{label}` | Number of classified texts per predicted label |
| `sentiment_model_info{version}` | Version of the loaded model (the value is always 1) |
| `http_requests_total{handler, method, status}` | Number of requests |
| `http_request_duration_seconds` | Request latency per endpoint |
| `process_resident_memory_bytes`, `process_cpu_seconds_total` | RAM and CPU of the API (Linux only, so use Docker) |

Requests to `/metrics` and `/health` are not counted. Example queries:

```promql
# Predictions per label in the last hour (also correct after an API restart)
sum by (label) (increase(sentiment_predictions_total[1h]))

# Loaded model version
sentiment_model_info

# Requests per second by endpoint and status code
sum by (handler, status) (rate(http_requests_total[5m]))

# 95th percentile latency (NaN if there were no requests)
histogram_quantile(0.95, sum by (le) (rate(http_request_duration_highr_seconds_bucket[5m])))

# CPU usage (1 = one full core)
rate(process_cpu_seconds_total{job="api"}[5m])
```

**Alerts.** Prometheus checks the rules in [`prometheus-alerts.yml`](prometheus-alerts.yml) every 15 seconds and shows them at http://localhost:9090/alerts:

| Alert | Fires when | Severity |
|---|---|---|
| `ApiDown` | Prometheus cannot scrape the API for 1 minute | critical |
| `ModelNotLoaded` | the API is up but has had no model for 2 minutes (`/api/predict` answers 503) | warning |
| `HighErrorRate` | more than 5% of the requests return a 5xx status for 5 minutes (SLO-style threshold) | warning |
| `HighLatency` | the 95th percentile response time is above 1 second for 5 minutes | warning |

The rules have unit tests in [`prometheus-alerts.test.yml`](prometheus-alerts.test.yml), one case where each alert fires and one where it stays quiet. Run them, and check the configuration, with `promtool` from the Prometheus image:

```bash
docker run --rm -v "${PWD}:/work" -w /work --entrypoint promtool prom/prometheus:v3.16.0 test rules prometheus-alerts.test.yml
docker run --rm -v "${PWD}:/work" -w /work --entrypoint promtool prom/prometheus:v3.16.0 check config prometheus.yml
```

Checked live on 20 Dec 2026: with `docker compose stop api`, `ApiDown` fired after about a minute; after `docker compose start api` it resolved, and `ModelNotLoaded` stayed quiet because the API loaded the production model. The alerts are shown in Prometheus only; sending them to e-mail or chat would need Alertmanager, which we did not add.

## Data and validation

**Training data.** 30,000 English Amazon reviews from the Hugging Face dataset [McAuley-Lab/Amazon-Reviews-2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), built by `data/download_data.py`:

- 10 product categories: All_Beauty, Amazon_Fashion, Appliances, Baby_Products, Cell_Phones_and_Accessories, Electronics, Home_and_Kitchen, Office_Products, Sports_and_Outdoors, Toys_and_Games.
- Labels come from the star rating (same rule as the crawler): 1-2 = negative, 3 = neutral, 4-5 = positive.
- Balanced: 1,000 reviews per class per category (10,000 per class), sampled from the first 100,000 reviews of each category with `RANDOM_SEED = 42`. The files are streamed, not fully downloaded.
- Cleaning: empty texts, duplicates and placeholder texts like "n/a", "null", "none" are removed.
- Columns: `text, rating, label, category, source`.

> We first looked at `Cleanlab/amazon-reviews`, but it has no star ratings and no neutral class, so it could not support our 3-class contract.

**Versioning with DVC.** `data/raw/amazon_reviews.csv` is not stored in Git. Git only stores `data/raw/amazon_reviews.csv.dvc`, which holds the file's md5. The data itself is pushed to a DagsHub remote (`dagshub`). Every training run logs this md5 to MLflow as `data_md5`, so each model can be traced back to the exact data it was trained on.

```bash
# get the data (DagsHub collaborators; credentials stay in .dvc/config.local)
dvc remote modify dagshub --local auth basic
dvc remote modify dagshub --local user <dagshub_username>
dvc remote modify dagshub --local password <dagshub_token>
dvc pull

# or rebuild it from Hugging Face (same file, same md5)
python data/download_data.py
```

**Validation with Great Expectations.** `data/validate_data.py` runs 10 checks before training:

| Check | Rule |
|---|---|
| Columns exist | `text`, `rating`, `label` |
| No missing values | in `text`, `rating`, `label` |
| Text not empty | length >= 1 |
| Rating range | 1 to 5 |
| Label set | `negative`, `neutral`, `positive` |
| Size | at least 1,000 rows |

The script exits with code 0 if every check passes and 1 otherwise, so the retrain pipeline stops on broken data. These checks caught a real bug: one review whose text was literally "n/a", which pandas reads as a missing value. That is why the CSV is always read with `keep_default_na=False`.

## Model training and MLflow

`training/train.py` trains the sentiment model:

1. **Split:** 70% train / 15% validation / 15% test, stratified, seed 42 (21,000 / 4,500 / 4,500 reviews).
2. **Model:** a scikit-learn `Pipeline` with TF-IDF on the `text` column and a linear classifier (LogisticRegression or LinearSVC). Preprocessing is part of the model, so the API sends raw text.
3. **Tuning:** Optuna (TPE sampler, 20 trials by default, `--trials N`) maximizes the validation macro F1. Search space: classifier, `C` (0.01-10, log scale), n-grams (1-2), `min_df` (1-5), `max_features` (20k / 50k / 100k), `sublinear_tf`.
4. **Final model:** the best settings are retrained on train + validation and scored once on the untouched test set.

**Configuration with Hydra.** The hyperparameters (number of trials, Optuna sampler seed, search space and the classifier settings Optuna does not tune) are in [`training/configs/train.yaml`](training/configs/train.yaml), loaded with Hydra's compose API. Any value can be changed for one run with Hydra's override syntax, without editing the file (`python training/train.py search.C.high=5`). `--trials` and `--include-crawled` work as before. The data split (70/15/15, seed 42) stays in the code on purpose: the test set must never change, because the promotion rule compares models on it.

**MLflow tracking.** Experiment `sentiment-training`: one parent run `optuna-search`, one nested run per trial. Logged: parameters, `data_md5`, `n_trials`, `train_rows`, `include_crawled`, `crawled_rows`, `best_val_f1_macro`, `test_f1_macro`, `test_accuracy`, `classification_report.txt`, the config of the run (`config.yaml`) and the model with its input signature.

**Model registry and promotion.** Every run registers a new version of `sentiment-model`. The alias `production` moves to the new version **only if its test macro F1 is strictly higher** than the current production version's, so a weaker model never replaces a better one automatically. The API loads `models:/sentiment-model@production`.

**Current production model (version 3):**

| Class | F1 |
|---|---|
| negative | 0.69 |
| neutral | 0.59 |
| positive | 0.82 |
| **macro avg** | **0.70** (accuracy 0.70) |

Neutral is the hardest class: 3-star reviews often mix praise and complaints ("good, but shipping was slow").

**Improvement experiments (29 Nov 2026).** The error analysis (`python training/error_analysis.py`, MLflow experiment `error-analysis`) showed that 89% of the 1,345 test errors involve the neutral class, mostly neutral ↔ negative, and that long reviews are harder (macro F1 0.704 under 100 characters, 0.668 over 600). We then extended the Optuna search with word 3-grams and character n-grams (`char_wb`, 2-5). The best trial used character n-grams, but its test macro F1 was 0.6985 against 0.7001 for the production model, so it was registered as version 9 and not promoted. Because it brought no gain and made training slower, we kept the simpler word-only model. Part of the neutral errors is label noise (labels come from stars, and many 3-star reviews read clearly positive or negative). A clear improvement would probably need a model that understands meaning, such as sentence embeddings, which would change the API contract and make the Docker image much bigger.

```bash
python training/train.py                     # 20 Optuna trials
python training/train.py --trials 3          # quick run
python training/train.py --include-crawled   # also learn from crawled reviews
python training/train.py --trials 3 search.C.high=5   # change a config value for one run
```

**Profiling.** `training/profile_training.py` runs data loading, the split and the Optuna search under `cProfile` and writes the slowest functions (by cumulative and by own time) to `training/reports/profile_<time>.txt`, plus the raw `.prof` file. The trials are logged to a temporary local MLflow store, so it needs no MLflow server and registers no model.

The profile showed that more than half of the search time went into TF-IDF splitting the same reviews into tokens again in every trial (scikit-learn's `_count_vocab` / `_analyze`: 510,000 calls in 20 trials for 25,500 reviews). The search now splits each review once per n-gram setting and reuses the tokens in every trial (`token_cache: true` in the config). The features, and so the model, are exactly the same (checked by a test); the final model is still trained on raw text. Measured with 20 trials on the same laptop:

| | Before (`token_cache=false`) | After (`token_cache=true`) |
|---|---|---|
| Optuna search, 20 trials | 80.8 s | 69.1 s (14.5% faster) |
| TF-IDF token counting (`_count_vocab`, cumulative) | 44.4 s | 23.5 s |

Most of the remaining time is the classifiers themselves (LinearSVC and LogisticRegression, about 10 s each in total).

```bash
python training/profile_training.py             # 3 trials
python training/profile_training.py --trials 20 token_cache=false   # the old way, to compare
```

## Drift detection and auto-retrain

**Drift report.** `monitoring/drift_report.py` uses Evidently to compare the training data (reference, 5,000 random rows) with current reviews:

| Column | Role | Why |
|---|---|---|
| `text_length`, `word_count` | **trigger** | How people write, i.e. the model's input. If it changes, retraining makes sense. |
| `rating`, `prediction` | info | Always differ, because the training data is balanced on purpose while real reviews are mostly positive. Reported, but they do not trigger retraining. |

- `--source db` reads the crawled reviews from the PostgreSQL `reviews` table. It needs at least 50 rows; with fewer it stops without a report, because drift on a handful of reviews is misleading.
- `--source sample` uses Amazon categories the model has never seen (Video_Games, Pet_Supplies), to test the report before the crawler has enough data.
- Output: an HTML report and a JSON summary (`drift_detected`, per-column scores) in `monitoring/reports/`, also logged to the MLflow experiment `drift-monitoring`.

**Auto-retrain pipeline.** `monitoring/retrain_pipeline.py` connects all steps:

```
drift_report.py → drift_detected? → validate_data.py → train.py → production changed? → POST /api/model/reload
     (no: stop)                    (invalid: stop)                 (no: stop, API untouched)
```

Exit codes: `0` finished or nothing to do, `1` invalid data, `2` a step failed (drift report, training or API reload). `--force` skips the drift check.

**Scheduler.** `monitoring/scheduler.py` runs the pipeline every `--interval-minutes` (default 1440 = daily). It runs on the same machine as the Docker services on purpose: a GitHub Actions cron runs in the cloud and cannot reach our local MLflow and PostgreSQL. Every run is appended to `monitoring/reports/scheduler_history.jsonl` (start time, duration, exit code, result).

```bash
python monitoring/drift_report.py --source sample
python monitoring/retrain_pipeline.py --source sample --trials 3
python monitoring/scheduler.py --once --source sample --trials 3   # one demo run
python monitoring/scheduler.py                                     # every 24 h
```

> **Retraining with crawled data:** `retrain_pipeline.py` runs `train.py --include-crawled`. Crawled reviews from the `reviews` table are cleaned, labeled by their stars, checked with Great Expectations and added to the **train split only**. The validation and test splits never change, so the comparison with the production model stays fair. MLflow logs `include_crawled` and `crawled_rows`. With only a few crawled reviews the score barely changes (2 reviews → 21,002 train rows); the effect grows as the crawler collects more data.

## Demo screenshots

End-to-end test on 29 Nov 2026, with all services running locally (`docker compose up -d --build`).

**1. API is up and the production model is loaded** (`GET /health`)

![health](docs/screenshots/01-health.png)

**2. Crawler (saved HTML fallback):** 3 reviews found, 1 new saved, 1 duplicate and 1 empty review skipped

![crawler](docs/screenshots/02-crawler-html.png)

**3. Crawled reviews stored in PostgreSQL** (`GET /api/reviews`)

![reviews](docs/screenshots/03-reviews.png)

**4. Predictions from the production model** (`POST /api/predict`): neutral (3 stars), positive (4 stars), negative

![predict](docs/screenshots/04-predict.png)

**5. Drift check:** both trigger columns drifted, `drift_detected = True`

![drift terminal](docs/screenshots/05-drift-terminal.png)

**6. Evidently drift report**

![drift report](docs/screenshots/06-drift-report.png)

**7. Scheduler runs the retrain pipeline:** version 7 (F1 0.68) is registered but not promoted, production stays at version 3, no API reload

![scheduler retrain](docs/screenshots/07-scheduler-retrain.png)

**8. Scheduler history** (one JSON line per run)

![scheduler history](docs/screenshots/08-scheduler-history.png)

**9-10. Model reload without restarting the API:** production moved to version 7 and back to 3 (`POST /api/model/reload`)

![reload 3 to 7](docs/screenshots/09-reload-3-to-7.png)
![reload 7 to 3](docs/screenshots/10-reload-7-to-3.png)

**11. MLflow model registry:** `sentiment-model`, alias `production` → version 3

![mlflow](docs/screenshots/14-mlflow-model.png)

**12-13. Prometheus:** the API target is UP, API memory usage over time

![prometheus targets](docs/screenshots/11-prometheus-targets.png)
![prometheus ram](docs/screenshots/13-prometheus-ram.png)

**14. CI on GitHub Actions:** tests and Docker build pass on a pull request

![ci](docs/screenshots/12-ci-green.png)

### End-to-end test on the presentation laptop (20 Dec 2026)

We ran the whole loop again on the laptop used for the presentation, this time with real crawled reviews:

1. **Crawling:** the live request to amazon.ca was blocked with a captcha, and the API answered with the hint to upload the saved page. With the saved-page mode we added 4 product pages, so the `reviews` table has 61 reviews.
2. **API:** `/api/predict`, input validation (400), `/api/model/reload` and the Prometheus counters all worked.
3. **Drift** (`drift_report.py --source db`): 5,000 training reviews against the 61 crawled ones. `text_length` (0.77) and `word_count` (0.70) were above the 0.1 threshold, so drift was detected. 74% of the crawled reviews were predicted positive.
4. **Auto-retrain** (`scheduler.py --once --source db --trials 3`): drift, then validation, then training with the 61 crawled reviews added to the train split (25,561 rows). Version 11 (test macro F1 0.6765) was registered but not promoted, production stayed at version 3 and the API was not reloaded. The run took 92.8 s and was written to the scheduler history.

Two saved pages were first uploaded with a wrong or empty URL. We corrected the product information of those 15 reviews and removed 11 duplicates (see the duplicate note in the Crawler section).

## Results

Results of the current production model on the test set (15% of the 30,000 reviews):

| Class | F1 |
|---|---|
| Positive | 0.82 |
| Negative | 0.69 |
| Neutral | 0.59 |
| **Macro average** | **0.70** |

**Known limitations**

- **Balanced training data:** the training data has the same number of reviews per class, but real reviews are mostly positive (about 66%). The results above may therefore differ on real reviews.
- **Neutral is the hardest class:** it has the lowest F1 (0.59).
- **Few crawled reviews so far:** when retraining, crawled reviews are added to the train split, but there are only 61 of them next to about 25,500 training rows, so they barely change the model yet.
- **Live crawling can be blocked:** in this case, only the HTML file mode works. On the presentation laptop the live request was blocked, so the demo uses saved pages.
- **Duplicate check depends on the product URL:** a saved page uploaded without its URL gets no product ID, and uploading it again with the URL stores the same reviews twice. The product URL is inside the saved page, so the crawler could read it from there.

## Team and workflow

| Person | Responsible for |
|---|---|
| Bahadır | API, crawler, PostgreSQL models, Docker, CI/CD, Prometheus |
| Ceylin | Data, validation, training, MLflow models, drift report, retrain pipeline and scheduler |
| Together | End-to-end test, README, report and presentation |

- Nobody pushes directly to `main`. Every task gets its own branch from an up-to-date `main`.
- Before a pull request, `main` is merged into the branch (no rebase) and the tests are run.
- Pull requests are merged with "Create a merge commit" (no squash, no rebase).
- Each person changes only their own folders. Changes to shared files are announced first.
- After a merge, the branch is not used again.
