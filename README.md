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

Errors raised by the app have the form `{"error": "...", "hint": "..."}`. Invalid input returns 400. The examples below show responses from our running system, so the model version can differ on your machine.

**Predict.** Each text can have up to 5000 characters and must not be blank. Without a loaded model, the endpoint returns 503.

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it, great quality.", "It broke after two days."]}'
```

```json
{"predictions": ["positive", "negative"], "model_version": "2"}
```

**Reload the model.** The API loads the model with the alias `production` at startup. This endpoint loads it again without a restart. If the reload fails, the old model keeps working.

```bash
curl -X POST http://localhost:8000/api/model/reload
```

```json
{"model_version": "2", "previous_version": "2"}
```

**Health.** Returns 503 if the database is down.

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "database": "up", "model": "loaded", "model_version": "2"}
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

## Data and validation

TODO (Ceylin)

## Model training and MLflow

TODO (Ceylin)

## Drift detection and auto-retrain

TODO (Ceylin)

## Demo screenshots

TODO (Ceylin)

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
- **Crawled reviews are not training data:** they are used for drift detection only. Retraining uses the same versioned CSV file until that file is updated.
- **Live crawling can be blocked:** in this case, only the HTML file mode works.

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
