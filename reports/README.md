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

We used some tools that were not in the course:

- MLflow instead of W&B, for experiment tracking and the model registry.
- scikit-learn instead of PyTorch. TF-IDF + a linear model trains fast on a laptop.
- Great Expectations to check the data before training.
- DagsHub as our DVC remote and Docker Compose to run all services.
- PostgreSQL, SQLAlchemy and BeautifulSoup for the crawler.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

All packages are pinned in `requirements.txt` and we use Python 3.12 with a normal venv. The API image installs `requirements-api.txt` with `-c requirements.txt`, so the API uses the same numpy, scipy and cloudpickle versions the model was trained with. We pinned mlflow to the server version (2.22.4) and pandas to 2.2.3, because MLflow 2 doesnt work with pandas 3. A new team member runs:

```bash
git clone https://github.com/yusufBahadirAvci/amazon-review-mlops.git && cd amazon-review-mlops
python -m venv .venv && source .venv/Scripts/activate && pip install -r requirements.txt
cp .env.example .env && dvc pull    # or: python data/download_data.py
docker compose up -d --build
```

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

We didnt use a template. The project started in Java and when we moved to Python we made one folder for each part of the pipeline, each with an owner: `app/` (Yusuf, FastAPI and crawler), `data/` and `training/` (Ceylin), `monitoring/` (Ceylin, drift and retraining) and `tests/` (everyone). We added `PROJECT_CONTEXT.md` for our decisions and `CLAUDE.md` with rules for the AI assistant. There is no `models/` folder because the models are saved in MLflow.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

Yes. Nobody pushed to `main` directly. Every task had its own branch (`feature/...`, `fix/...`, `docs/...`) and was merged with a pull request after the other person reviewed it. For two people short feature branches were enough. Ceylin did the data, training, MLflow, drift and retraining. Yusuf did the API, crawler, Docker, CI/CD and the Prometheus metrics. In `PROJECT_CONTEXT.md` we wrote how our parts connect (label rule, model name, input and output), so we could work at the same time.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

We use GitHub Actions ([ci.yml](../.github/workflows/ci.yml)) on every pull request and every push to main. It has two jobs.

The `test` job runs `ruff check`, `ruff format --check`, all pre-commit hooks and `pytest`. Our 176 tests need no MLflow, PostgreSQL or internet, because the model, the database and the Amazon pages are fakes.

The `docker` job runs only if the tests pass and builds the API image. After a merge to main it pushes it to ghcr.io with the tags `latest` and the commit SHA.

We only test on Ubuntu with Python 3.12, the same as our API image, so CI tests the environment the app runs in. Locally, pre-commit runs the same checks before every commit.

Example run (merge of PR #25): https://github.com/yusufBahadirAvci/amazon-review-mlops/actions/runs/50551448847

![CI on a pull request: tests and Docker build pass](figures/ci-green.png)

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

Docker Compose starts 4 services: `postgres-db` for the crawled reviews, `mlflow-server` for tracking and the registry, `api` (FastAPI) and `prometheus`. The data is kept in volumes. Our [Dockerfile](https://github.com/yusufBahadirAvci/amazon-review-mlops/blob/main/Dockerfile) has two stages. The first installs the API packages into a venv. The second copies only this venv and `app/` and runs uvicorn as a non-root user, so no training or test packages are in the image.

```bash
docker compose up -d --build   # API :8000, MLflow :5000, Prometheus :9090
docker compose stop api        # never "down -v", it deletes the volumes
```

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

- The data is versioned with DVC and every run saves the DVC md5 in MLflow.
- The hyperparameters are in `training/configs/train.yaml`, loaded with Hydra, and every run saves its config in MLflow.
- The data split and Optuna use seed 42, so the test set is always the same.
- MLflow saves all parameters, every trial, the metrics and the classification report. All package versions are pinned.

To check it we ran 3 trials again in December and got the same test F1 as in October (0.6795).

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

No. Everything runs locally with Docker Compose. Our model trains on a laptop CPU in about a minute, so we spent our time on the other MLOps parts. With Google Cloud we would use Cloud Storage for the DVC data and MLflow artifacts, Artifact Registry and Cloud Build for the image, Cloud Run for the API, Cloud SQL for PostgreSQL and Cloud Scheduler for retraining. Now the scheduler runs on our computer, because GitHub Actions cant reach our local services.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

We didnt use Google Cloud, but we used hosted services that do similar jobs:

- GitHub Actions instead of Cloud Build: runs the tests and builds the image.
- ghcr.io instead of Artifact Registry: stores the API image, CI pushes a new one after every merge.
- DagsHub instead of Cloud Storage: stores the DVC data. The login is only in `.dvc/config.local`, which is not committed.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

No, we trained locally. TF-IDF with LinearSVC or LogisticRegression on 30,000 reviews needs no GPU, and the Optuna search with 20 trials takes about 70 seconds on a laptop. But the code is ready. The MLflow address comes from `MLFLOW_TRACKING_URI`, the data from DVC and the settings from Hydra, so the same command would work on a cloud machine.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

We didnt use Google Cloud, so here are the services we used instead. The first screenshot is our API image in ghcr.io (like Artifact Registry). The second one shows that our data in DagsHub (like a Cloud Storage bucket) is in sync with our computer.

![API image in the GitHub Container Registry](figures/ghcr-image.png)

![DVC: the training data in the DagsHub remote is in sync](figures/dagshub-data.png)

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

Profiling: we ran the Optuna search with cProfile. More than half of the time was in the TF-IDF tokenizer, because every trial tokenized the same 25,500 reviews again. Now every review is tokenized once and all trials reuse it, with a test that the results did not change. The search went from 80.8 s to 69.1 s, about 14.5% faster.

Logging: `train.py` logs the F1 of each trial and the test results. Bug: Great Expectations found a review "n/a" that pandas read as empty. Now we read the CSV with `keep_default_na=False`.

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

Yes, with FastAPI. At startup it loads the model with the alias production from the MLflow registry. If MLflow is down the API still starts, but `/api/predict` returns 503 until a model is loaded. Inputs are checked with Pydantic.

| Endpoint | What it does |
|---|---|
| `POST /api/predict` | classifies 1-100 reviews as negative, neutral or positive |
| `POST /api/model/reload` | loads the new production model without a restart |
| `GET /health`, `GET /metrics` | status of the database and model, Prometheus metrics |
| `POST /api/crawler/url`, `/api/crawler/html` | crawls a live or a saved Amazon page |

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

We deployed it locally with Docker Compose. CI pushes the image to ghcr.io after every merge, so it could go to a cloud service, but we didnt do that. You call it like this:

```bash
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" \
  -d '{"texts": ["I love it, great quality.", "It broke after two days."]}'
# {"predictions": ["positive", "negative"], "model_version": "3"}
```

After retraining, the pipeline calls `/api/model/reload`, so the API changes the model without a restart.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

Yes, both. Functional: pytest with FastAPI's TestClient, 176 tests, all pass in about 13 seconds. They check predictions, wrong inputs (400), 503 without a model, model reload, health and metrics.

Load test: Locust with 20 users for 1 minute:

| Endpoint | Requests | Failures | Median | p95 |
|---|---|---|---|---|
| `POST /api/predict` | 740 | 0 | 56 ms | 67 ms |
| `GET /health` | 145 | 0 | 9 ms | 24 ms |

No failures, about 15 requests per second and far below the 1 second limit of our HighLatency alert.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Yes. Prometheus scrapes `/metrics` every 15 seconds: requests, response times, CPU and memory, predictions per label and the model version. We have 4 alert rules: `ApiDown`, `ModelNotLoaded`, `HighErrorRate` (over 5% failures for 5 minutes) and `HighLatency` (p95 over 1 second). When we stopped the API, `ApiDown` fired after about a minute.

For data drift we use Evidently. Every day the scheduler compares the crawled reviews with the training data. If there is drift a new model is trained, and it goes to production only if its F1 is higher. In our test with 61 crawled reviews drift was found (0.77 and 0.70), version 11 was trained but was worse, so version 3 stayed. Without monitoring the model could slowly get worse or the API could be down and we wouldnt notice.

![Prometheus: ApiDown firing while the API was stopped](figures/prometheus-alert-firing.png)

![Evidently drift report](figures/drift-report.png)

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

We used both. Optuna tries 20 settings in each run (LogisticRegression or LinearSVC, `C`, n-grams, `min_df`, `max_features`, `sublinear_tf`) and picks the best validation F1. MLflow saves each training as a run and every trial as a nested run. Every run registers a version of `sentiment-model`, but the production alias moves only if test F1 is better. Production is version 3: TF-IDF + LinearSVC, macro F1 0.70 (positive 0.82, negative 0.69, neutral 0.59). Version 9 got 0.6985 so it wasnt promoted.

![MLflow: the sentiment-training experiment with the Optuna trials as nested runs](figures/mlflow-experiments.png)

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

1. Data: 30,000 Amazon reviews with labels from the stars (1-2 negative, 3 neutral, 4-5 positive), versioned with DVC and checked with Great Expectations.
2. Training: `train.py` runs Optuna with the Hydra config, logs to MLflow and registers the model. Only a better model becomes production.
3. Serving: FastAPI in Docker loads the production model and returns predictions.
4. New data: the crawler saves reviews from Amazon pages in PostgreSQL.
5. Monitoring and retraining: every day Evidently checks for drift and a new model is trained. Crawled reviews go only to the train split, so the test set stays the same. If production changes, the API reloads it. Prometheus checks the alerts.
6. CI/CD: every change is a pull request. GitHub Actions runs the tests and pushes the image to ghcr.io.

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

Library versions: the API image installed newer numpy, scipy and cloudpickle than the model was trained with. We pinned them and the API now takes its versions from `requirements.txt`. MLflow 2 also doesnt work with pandas 3, so we pinned mlflow 2.22.4 and pandas 2.2.3.

Amazon blocking the crawler: we didnt bypass the captcha. Instead you can save the page in the browser and upload it.

Drift was always detected: our training data is balanced but real reviews are about 66% positive, so every check said drift. Now only text length and word count can trigger retraining.

The neutral class: neutral has the lowest F1 (0.59) and 89% of the errors involve it, because many 3 star reviews sound positive or negative. Character n-grams didnt help.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

Ceylin Küçük: data and DVC, Great Expectations, training with Optuna and MLflow, the registry and promotion rule, Hydra, profiling, error analysis, drift, the retrain pipeline and scheduler, the alerts and the load test.

Yusuf Bahadır Avcı: moving from Java to Python, the FastAPI app, the crawler and database models, model reload, the Dockerfile, GitHub Actions and ghcr.io, the metrics and the demo page.

Together: the end-to-end test, reviews, the README, this report and the presentation.

AI tools: we used Claude Code in PyCharm with rules in `CLAUDE.md`. It helped us write code, tests and documents. Every change still went through a pull request, the tests and a review.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

- A crawler for Amazon pages and a demo page with the share of each sentiment.
- Automatic retraining that replaces the model only if it is better and reloads the API without downtime.
- Error analysis in MLflow and tests for our alert rules.
