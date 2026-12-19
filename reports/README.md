# Project report: 1413211011 MLOps and AI Systems Engineering

Copy this file (and this whole `reports/` folder) into your own project repository at
`<your-repo>/reports/README.md`, and fill it out as your project progresses. Replace each
`--- answer here ---` placeholder with your actual answer; don't rename headings or remove
questions, since this file may be scraped/validated automatically.

For any question asking for a screenshot, save the image under `reports/figures/` and reference it as:

```markdown
![description](figures/<image>.png)
```

## Overall project checklist

This checklist is *exhaustive*: nobody is expected to check every box. See the module-tagged
checklist on the [Projects page](../pages/projects.md) for the full list; this is a condensed version
for quick reference while filling out the report.

* [x] Repository set up with Git, branching strategy, CI, pre-commit, Docker, Hydra (M2-M3, M5, Sprint A)
* [x] Debugging, profiling, and logging used during development (M4)
* [ ] Model trained on Google Cloud, deployed end-to-end (M6, M7)
* [x] Monitoring instrumented on the deployed application (M8)
* [x] Experiments tracked / hyperparameters searched (M4, M10)
* [x] Report filled out and submitted (Sprint B)

## Group information

### Question 1: Group members

> List the group number and the student/member ID for each team member.

- Ceylin Küçük, 240504021
- Yusuf Bahadır Avcı, 240504901

### Question 2: Third-party frameworks

> Did you use any open-source frameworks or packages not covered in the course? Which ones, and how
> did they help?
>
> _Recommended length: 0-200 words._

- **MLflow** (instead of W&B): experiment tracking and the Model Registry. Every training run is logged, every model is registered as a version of `sentiment-model`, and the API loads the version with the alias `production`.
- **scikit-learn** (instead of PyTorch): the model is a TF-IDF + linear classifier pipeline. It is small, trains on a laptop CPU in about a minute and keeps the preprocessing inside the model.
- **Great Expectations**: 10 checks on the training data before every training run.
- **Docker Compose**: runs PostgreSQL, the MLflow server, the API and Prometheus together.
- **DagsHub**: remote storage for DVC (the course used Google Drive).
- **PostgreSQL and SQLAlchemy**: store the reviews collected by the crawler.
- **BeautifulSoup** (with requests): parses the Amazon review pages in the crawler.
- **prometheus-fastapi-instrumentator**: request count and latency metrics for FastAPI with one call.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

All packages are pinned to exact versions in `requirements.txt` (Python 3.12). The file has one section per person, and each of us adds packages only to our own section, which avoids merge conflicts. The API image installs only `requirements-api.txt`, a list without versions that is always installed with `-c requirements.txt`, so the API and training use exactly the same versions. This matters for the model: `numpy`, `scipy` and `cloudpickle` are pinned to the versions the production model was trained with, because a pickled scikit-learn model should be loaded with the same versions it was saved with. MLflow is pinned to the server version (2.22.4) and pandas to 2.2.3, because MLflow 2.x does not support pandas 3. We used pip and a virtual environment instead of uv.

A new team member runs:

```bash
git clone https://github.com/yusufBahadirAvci/amazon-review-mlops.git
cd amazon-review-mlops
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env          # fill in the database name, user and password
dvc pull                      # needs DagsHub access; or: python data/download_data.py
docker compose up -d --build
```

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

We did not use a cookiecutter template. The project started in Java/Spring Boot, and when we moved to Python we created the structure by hand, with one folder per stage of the pipeline and a clear owner for each folder:

- `app/` (Yusuf): FastAPI application, model loading, metrics, database models; `app/crawler/` for the crawler.
- `data/` (Ceylin): dataset download, Great Expectations validation, the DVC file in `data/raw/`.
- `training/` (Ceylin): training with Optuna and MLflow, the Hydra config in `training/configs/`, error analysis and profiling.
- `monitoring/` (Ceylin): Evidently drift report, auto-retrain pipeline and scheduler.
- `tests/`: tests for all parts; each person writes their own test files.
- Root: `Dockerfile`, `docker-compose.yml`, `prometheus.yml` and the alert rules, `requirements*.txt`, `pyproject.toml` (ruff and pytest settings), `.pre-commit-config.yaml`, `.github/workflows/`.

We also added `PROJECT_CONTEXT.md` (decisions, the contract between our parts and the current status) and `CLAUDE.md` (rules for the AI coding assistant). Compared with the cookiecutter template we have no `notebooks/` or `models/` folder: we work in scripts, and models are stored in MLflow.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

Yes. Nobody pushed to `main` directly. Every task got its own short-lived branch from an up-to-date `main` (`feature/...`, `fix/...`, `docs/...`, `chore/...`), and every change reached `main` through a pull request: 26 pull requests (#1-#26) from October to December 2026. Before opening a PR we merged `main` into the branch (no rebase), ran the tests, and the other person reviewed it. PRs were merged with "Create a merge commit", and a merged branch was not used again. We did not use separate `dev` and `release` branches; with two people and short branches, `main` protected by CI was enough.

We divided the work by pipeline stage. Ceylin: data, validation, training, MLflow, drift detection, auto-retrain and scheduler. Yusuf: API, crawler, database models, Docker, CI/CD and Prometheus metrics. Each person changed only their own folders; shared files (`requirements.txt`, `docker-compose.yml`, `PROJECT_CONTEXT.md`) were announced before a change. The interface between our parts (label rule, model name and alias, model input and output, the `reviews` table) was written down in `PROJECT_CONTEXT.md` first, so both of us could work in parallel.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

CI runs on GitHub Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) on every pull request and on every push to `main`. It has two jobs:

1. **test**: installs `requirements.txt` (with the pip cache), then runs `ruff check` (linting), `ruff format --check` (formatting), all pre-commit hooks (trailing whitespace, end of file, mixed line endings, YAML and XML syntax, merge conflict markers, large files) and `pytest`. There are 176 tests. They need no running MLflow, PostgreSQL or internet connection: the model, the database (in-memory SQLite) and Amazon pages (saved HTML fixtures) are replaced by fakes.
2. **docker**: runs only if the test job passed, and builds the API image with the GitHub Actions build cache. On a push to `main` it also pushes the image to the GitHub Container Registry as `ghcr.io/yusufbahadiravci/amazon-review-mlops`, tagged `latest` and with the commit SHA.

CI runs on one OS (Ubuntu) and one Python version (3.12). That is the same environment as the API image (`python:3.12-slim`), so a green CI run tests the code in the environment it actually runs in; we did not need a matrix because the project only runs in that image and in our Python 3.12 virtual environments.

Locally, the same checks run before every commit through pre-commit (ruff, ruff format, the file checks and pytest), so problems are usually caught before a push. The Prometheus alert rules have their own unit tests, run with `promtool` from the Prometheus image.

Example run (merge of PR #25, both jobs green): https://github.com/yusufBahadirAvci/amazon-review-mlops/actions/runs/50551448847

![CI on a pull request: tests and Docker build pass](figures/ci-green.png)

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

Docker runs the whole system. `docker-compose.yml` starts four services on one network: `postgres-db` (PostgreSQL 15, crawled reviews), `mlflow-server` (MLflow 2.22.4 tracking server and Model Registry), `api` (our FastAPI image) and `prometheus` (metrics and alerts). Data is kept in named volumes, so it survives restarts.

The API image ([Dockerfile](https://github.com/yusufBahadirAvci/amazon-review-mlops/blob/main/Dockerfile)) is a multi-stage build on `python:3.12-slim`: the first stage installs `requirements-api.txt` into a virtual environment, the second copies only that environment and `app/`, and runs uvicorn as a non-root user. The image has no training, data or test packages. CI builds it on every PR and pushes it to ghcr.io on `main`.

```bash
cp .env.example .env              # database settings
docker compose up -d --build      # API at http://localhost:8000, MLflow :5000, Prometheus :9090
docker compose stop api           # stop one service (we never use "down -v", it deletes the volumes)
```

Docker is also used to run `promtool` for the alert rule tests, so nobody has to install Prometheus locally.

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

- **Data:** the training CSV is versioned with DVC. Every training run logs its DVC md5 to MLflow as `data_md5`, so each model can be traced to the exact data. `data/download_data.py` rebuilds the same file (same md5) from Hugging Face with a fixed seed.
- **Config:** the hyperparameters (number of trials, Optuna sampler seed, search space, classifier settings) are in `training/configs/train.yaml`, loaded with Hydra. Values can be overridden for one run (`python training/train.py search.C.high=5`), and the config of every run is logged to MLflow as `config.yaml`.
- **Seeds:** the train/validation/test split uses seed 42 and is kept in the code on purpose, so the test set never changes and models are compared on the same data. The Optuna TPE sampler also uses seed 42.
- **Logged values:** MLflow logs the best parameters, every trial as a nested run, the number of trials, the number of training rows, whether crawled reviews were used, the metrics and the classification report.
- **Versions:** all packages are pinned; the API image uses the same versions as training.

As a check, a 3-trial run in December gave exactly the same test macro F1 (0.6795) as the 3-trial run in October.

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

No. Everything runs locally with Docker Compose. We chose this because the full system (database, MLflow, API, Prometheus) fits on one laptop, the model trains on a CPU in about a minute, and we wanted to spend the time on the MLOps parts we could finish and test properly, instead of on billing and credit setup.

With Google Cloud we would have used:

- **Cloud Storage** as the DVC remote (instead of DagsHub) and as the MLflow artifact store.
- **Artifact Registry** for the API image (instead of ghcr.io), built by **Cloud Build**.
- **Cloud Run** to deploy the API, and **Cloud SQL** for the PostgreSQL `reviews` table.
- **Cloud Scheduler** with a Cloud Run job for the daily auto-retrain. Today the scheduler runs on the same machine as the services, because a scheduled GitHub Actions job could not reach our local MLflow and PostgreSQL; in the cloud this restriction disappears.
- **Cloud Monitoring** for the alerts, with a notification channel.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

We did not use Google Cloud services. We used these hosted services for the same jobs:

- **GitHub Actions** (in place of Cloud Build): runs linting, formatting, the pre-commit hooks and the tests on every pull request, and builds the Docker image.
- **GitHub Container Registry, ghcr.io** (in place of Artifact Registry): stores the API image, pushed by CI on every merge to `main` and tagged `latest` and with the commit SHA.
- **DagsHub** (in place of Cloud Storage): remote storage for the DVC-versioned training data (`dvc push` / `dvc pull`). The DagsHub credentials are stored only in the local, uncommitted DVC config (`.dvc/config.local`). Without access, the same file (same md5) can be rebuilt from Hugging Face with `python data/download_data.py`.
- **GitHub**: code, pull requests and reviews.

Training, the MLflow server, the database, the API and Prometheus run in Docker on our own machines.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

No, the model is trained locally. The model is a scikit-learn pipeline (TF-IDF and LinearSVC or LogisticRegression) on 30,000 reviews. The full Optuna search with 20 trials takes about 70 seconds on a laptop CPU (measured with our profiling script), and no GPU is needed, so cloud training would not have made it faster.

Training is also connected to services that run locally: it logs to our MLflow server and, when it retrains, reads the crawled reviews from our PostgreSQL database. Moving training to the cloud would have meant moving MLflow and the database too (see Question 9). The training is ready for that step: it reads the MLflow address from the `MLFLOW_TRACKING_URI` environment variable, the data comes from DVC, and all settings are in the Hydra config, so the same command would run on a cloud VM or in a container job.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

We did not use Google Cloud; these are the equivalent hosted resources we used.

The API image in the GitHub Container Registry (equivalent of Artifact Registry):

![API image in the GitHub Container Registry](figures/ghcr-image.png)

The DVC-versioned training data in the DagsHub remote (equivalent of a Cloud Storage bucket). DagsHub is only the DVC storage and the code is on GitHub, so the data does not show up as files on the DagsHub page; `dvc status --cloud` compares the local data with the remote and confirms that they are the same:

![DVC: the training data in the DagsHub remote is in sync](figures/dagshub-data.png)

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

**Profiling.** We ran the Optuna search under `cProfile` with `training/profile_training.py`, which writes the slowest functions by cumulative and by own time. More than half of the time went into scikit-learn's TF-IDF tokenizer (`_count_vocab` / `_analyze`): 510,000 calls in 20 trials, because every trial split the same 25,500 reviews into tokens again. We now split each review once per n-gram setting and reuse the tokens in every trial. A test checks that the vocabulary, the TF-IDF values and the predictions stay exactly the same, and the final model is still trained on raw text. Measured with 20 trials: the search went from 80.8 s to 69.1 s (14.5% faster), and the tokenizer time from 44.4 s to 23.5 s. The old way can still be run with `token_cache=false` for comparison.

**Logging.** Training uses the `logging` module and logs every trial's validation F1, the best settings, the test report and whether the new version became `production`. Everything is also logged to MLflow.

**Bug.** Great Expectations caught a review whose text was literally "n/a", which pandas reads as a missing value. We now always read the CSV with `keep_default_na=False`.

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

Yes, with FastAPI. At startup the API loads the model with the alias `production` from the MLflow Model Registry (`models:/sentiment-model@production`). If MLflow is not reachable the API still starts, and the prediction endpoint returns 503 until a model is loaded.

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` | Classify 1-100 review texts (each at most 5,000 characters) as negative, neutral or positive |
| `POST /api/model/reload` | Load the current production model without a restart; a failed reload keeps the old model. Called by the auto-retrain pipeline. |
| `GET /health` | State of the database and the model, with the loaded model version |
| `GET /metrics` | Prometheus metrics |
| `POST /api/crawler/url`, `POST /api/crawler/html` | Crawl a live Amazon page or import a saved one; reviews go to PostgreSQL |
| `GET /api/reviews` | List stored reviews |
| `GET /`, `POST /api/analyze`, `POST /api/analyze/html` | Demo page: classify all reviews of one product page and show where stars and predicted sentiment disagree |

Input is validated with Pydantic, and errors have the form `{"error": "...", "hint": "..."}`. The preprocessing is inside the model, so the API sends raw text. FastAPI also generates the API documentation at `/docs`.

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

We deployed it locally with Docker Compose, together with PostgreSQL, MLflow and Prometheus (`docker compose up -d --build`). The image is built and pushed to ghcr.io by CI on every merge to `main`, so it is ready for a cloud service, but we did not deploy it to the cloud (see Question 9).

The API is invoked over HTTP:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it, great quality.", "It broke after two days."]}'
# {"predictions": ["positive", "negative"], "model_version": "3"}

curl http://localhost:8000/health
# {"status": "ok", "database": "up", "model": "loaded", "model_version": "3"}
```

It can also be used in the browser: the demo page at http://localhost:8000 takes an Amazon product URL (or a saved product page), and the interactive documentation is at http://localhost:8000/docs. When the auto-retrain pipeline promotes a new model, it calls `POST /api/model/reload`, so the API switches models without a restart.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

Both. **Functional tests** use pytest and FastAPI's `TestClient`. The project has 176 tests in total, and all of them pass locally and in CI.

The API tests (`test_api.py`, `test_predict.py`, `test_analyze.py`, `test_health.py`, `test_metrics.py`) cover: valid predictions and the response format; input validation (empty list, more than 100 texts, blank or too long texts return 400); 503 when no model is loaded; model reload, including a failed reload that keeps the old model; the health endpoint with the database up and down; the Prometheus metrics (prediction counter per label, model version); and the demo analysis. The crawler tests run on saved Amazon pages, including a captcha page. The model is replaced by a fake that behaves like the MLflow model and the database by an in-memory SQLite, so the tests need no services and take about 13 seconds.

The other parts have their own tests: training (including a test that the profiling speed-up does not change the features), drift detection, the auto-retrain pipeline and the scheduler. The Prometheus alert rules are tested with `promtool`.

**Load test** with Locust (`tests/locustfile.py`): 20 simulated users for 1 minute against the API in Docker. Each user sends 1-5 reviews to `/api/predict` (5 of 6 requests) or calls `/health`, with 0.5-2 seconds between requests; a prediction fails if the status is not 200 or the number of labels is wrong.

| Endpoint | Requests | Failures | Median | p95 | p99 | Max |
|---|---|---|---|---|---|---|
| `POST /api/predict` | 740 | 0 | 56 ms | 67 ms | 78 ms | 336 ms |
| `GET /health` | 145 | 0 | 9 ms | 24 ms | 52 ms | 57 ms |

About 15 requests per second with no failures; after the first requests, predictions took about 60 ms, far below the 1-second `HighLatency` alert threshold. The rate is limited by the users' waiting time, so this shows a realistic load, not the maximum capacity.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Yes, on two levels.

**System metrics and alerts (Prometheus).** Prometheus scrapes the API's `/metrics` every 15 seconds: requests per endpoint and status code, latency, CPU and memory, the number of predictions per label (`sentiment_predictions_total`) and the loaded model version (`sentiment_model_info`). Four alert rules are checked every 15 seconds: `ApiDown`, `ModelNotLoaded`, `HighErrorRate` (more than 5% of requests return 5xx for 5 minutes, an SLO-style threshold) and `HighLatency` (95th percentile above 1 second). The rules have promtool unit tests, and we checked them live: after stopping the API, `ApiDown` fired within about a minute and resolved after a restart. Alerts are shown in Prometheus; notifications would need Alertmanager, which we did not add.

**Data drift (Evidently).** A daily scheduler compares the crawled reviews with the training data. Only input features (text length, word count) trigger retraining, because the balanced training data always differs from real reviews in stars and predictions. On drift, the data is validated and a new model is trained; it replaces production only if its test F1 is higher, and the API reloads it.

Without this, the model would silently get worse as reviews change, and outages would go unnoticed.

![Prometheus: ApiDown firing while the API was stopped](figures/prometheus-alert-firing.png)

![Evidently drift report](figures/drift-report.png)

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

Both: Optuna for the hyperparameter search and MLflow for tracking. Optuna's TPE sampler tries 20 settings per run (classifier LogisticRegression or LinearSVC, `C` from 0.01 to 10 on a log scale, word 1-grams or 1-2-grams, `min_df` 1-5, `max_features` 20k/50k/100k, `sublinear_tf`) and maximizes the validation macro F1. The search space is in the Hydra config.

In MLflow, each training run is one parent run (`optuna-search`) with one nested run per trial, in the experiment `sentiment-training`. The parent run logs the best parameters, the DVC data version, the config, the test metrics, the classification report and the model. Every run registers a new version of `sentiment-model`; the alias `production` moves only if the new test macro F1 is strictly higher. The current production model is version 3: TF-IDF (1-2-grams, `min_df` 2, 20,000 features, sublinear TF) with LinearSVC (`C` = 0.12), test macro F1 0.7001 and accuracy 0.701 (F1 per class: positive 0.82, negative 0.69, neutral 0.59). Later versions, for example version 9 with character n-grams (F1 0.6985), were registered but not promoted. We also tracked the error analysis and the drift reports in their own MLflow experiments.

![MLflow: the sentiment-training experiment with the Optuna trials as nested runs](figures/mlflow-experiments.png)

![MLflow: one optuna-search run per training, each registering a version of sentiment-model (v1-v10)](figures/mlflow-model-versions.png)

![MLflow Model Registry: sentiment-model, alias production on version 3](figures/mlflow-model-registry.png)

## Overall discussion

### Question 19: Architecture diagram

> Include a diagram of your overall system architecture and explain the steps in it.
>
> _Recommended length: 200-400 words + diagram._

```mermaid
flowchart TD
    hf["Hugging Face dataset"] --> csv["Training CSV (DVC, DagsHub)"]
    amazon["Amazon page (live URL or saved HTML)"] --> crawler["Crawler"]
    crawler --> db[("PostgreSQL: reviews")]

    subgraph retrain ["Auto-retrain pipeline"]
        drift["Drift check (Evidently)"] -->|drift detected| validation["Data validation (Great Expectations)"]
        validation -->|valid| training["Training (scikit-learn, Optuna, Hydra config)"]
    end

    scheduler["Local scheduler (daily)"] --> drift
    db -->|current reviews| drift
    csv -->|reference data| drift
    csv --> validation
    csv --> training
    db -->|crawled reviews, train split only| training
    training --> registry["MLflow tracking and Model Registry"]
    registry -->|production version changed| reload["POST /api/model/reload"]

    subgraph api ["FastAPI (Docker)"]
        reload
        predict["POST /api/predict, demo page"]
        metrics["GET /metrics"]
    end

    client["User / client"] --> predict
    prometheus["Prometheus + alert rules"] -->|every 15 s| metrics
    github["GitHub: PR -> CI (ruff, pre-commit, pytest) -> Docker build"] --> ghcr["ghcr.io image"]
```

1. **Data.** `data/download_data.py` builds a balanced training set of 30,000 English reviews (10 categories) from the Hugging Face dataset McAuley-Lab/Amazon-Reviews-2023. Labels come from the stars (1-2 negative, 3 neutral, 4-5 positive). The CSV is versioned with DVC and stored on DagsHub; Great Expectations validates it before training.
2. **Training.** `training/train.py` reads its hyperparameters from the Hydra config, runs an Optuna search, logs everything to MLflow and registers the model. The alias `production` moves only to a better model.
3. **Serving.** The FastAPI app in Docker loads the production model from the registry and serves predictions and a demo page.
4. **New data.** The crawler stores reviews from English Amazon pages in PostgreSQL.
5. **Monitoring and retraining.** A local scheduler runs the retrain pipeline daily: Evidently compares the crawled reviews with the training data; on drift the data is validated, a model is trained (crawled reviews are added to the train split only, so the test set stays the same) and, if production changed, the API reloads the model. Prometheus collects the API metrics and evaluates the alert rules.
6. **CI/CD.** Every change goes through a pull request; GitHub Actions runs linting, formatting, pre-commit and the tests, builds the image and pushes it to ghcr.io on `main`.

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

**Library versions between training and serving.** The API image installed newer versions of `numpy`, `scipy` and `cloudpickle` than the ones the model was trained with, although a pickled scikit-learn model should be loaded with the same versions. We pinned them to the training versions and made the API image take all versions from `requirements.txt` with `-c`. MLflow caused a similar problem: client and server versions had to match, and MLflow 2.x does not support pandas 3. We upgraded client and server together to 2.22.4 (first in a separate environment), migrated the MLflow database and pinned pandas to 2.2.3. MLflow artifacts were also a problem at first: with `--default-artifact-root`, the training script tried to write the model files to a path on our own machine instead of sending them to the server. With `--artifacts-destination` the server receives and stores the artifacts in its volume.

**Amazon blocks automated requests.** Live crawling often returns a captcha. We decided not to bypass it: the crawler identifies itself honestly and waits between requests, and when it is blocked the API suggests the second mode, importing a page saved in the browser. The demo page supports both.

**Drift always detected.** The training data is balanced, while real reviews are about 66% positive, so the star and prediction distributions always differed and every check reported drift. We changed the trigger to input features only (text length and word count) and report the other columns as information.

**The neutral class.** Neutral has the lowest F1 (0.59). The error analysis showed that 89% of the errors involve neutral, partly because labels come from stars and many 3-star reviews read clearly positive or negative. Character n-grams did not help (0.6985 against 0.7001), so we kept the simpler model and documented sentence embeddings as the next step.

**Local scheduling.** A scheduled GitHub Actions job could not reach our local MLflow and PostgreSQL, so the scheduler runs on the same machine as the services and writes a history file as evidence.

**Small data problems.** A review whose text was "n/a" became a missing value in pandas; Great Expectations caught it. On Windows, Smart App Control blocked some pre-commit executables; we skip only those hooks locally, and CI runs all of them.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

**Ceylin Küçük:** dataset download and DVC with DagsHub, Great Expectations validation, training with Optuna and MLflow, the Model Registry and promotion rule, the Hydra config, profiling and logging of the training, error analysis and model experiments, the Evidently drift report, the auto-retrain pipeline and scheduler, the Prometheus alert rules, and the README sections on data, model and monitoring.

**Yusuf Bahadır Avcı:** the move from Java to Python, the FastAPI application, the crawler (live and saved-page modes, English marketplaces only), the database models, `/api/predict` and model reload, the Dockerfile and Docker Compose service for the API, GitHub Actions CI/CD with ghcr.io, Prometheus metrics, the demo page, and the first README.

**Together:** the end-to-end test, reviewing each other's pull requests, the README, this report and the presentation.

**Generative AI:** we used Claude Code (Anthropic) as a coding assistant in PyCharm. The rules it had to follow are in `CLAUDE.md` (folder ownership, Git workflow, which commands it must never run), and `PROJECT_CONTEXT.md` gave it the project's decisions. We used it to write code and tests, find bugs and draft documentation. Every change still went through a pull request, the tests and the other person's review, and we checked the numbers in the documentation against our own runs.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

- **Web crawler** for English Amazon pages, with a saved-page mode when Amazon blocks requests. It provides real, current reviews for drift detection and retraining.
- **Demo page** (frontend at `GET /`): paste a product URL or upload a saved page, and it shows the share of positive, neutral and negative reviews, the model version, and the reviews where the stars and the predicted sentiment disagree.
- **Automatic retraining with a safe promotion rule:** drift check, data validation, training with the crawled reviews, and promotion only if the new model is better, followed by an API reload without downtime.
- **Data validation** with Great Expectations before every training run.
- **Error analysis** (confusion matrix, F1 per category and review length, misclassified examples) logged to MLflow.
- **Tested alert rules:** promtool unit tests for every Prometheus alert.
