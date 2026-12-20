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

- MLflow instead of W&B, for tracking experiments and for the model registry. The API loads the model with the "production" alias from there.
- scikit-learn instead of PyTorch. Our model is TF-IDF + a linear classifier so it trains fast on a normal laptop.
- Great Expectations to check the data before training.
- Docker Compose to run all our services together.
- DagsHub as our DVC remote (the course used Google Drive).
- PostgreSQL and SQLAlchemy to save the reviews from the crawler, and BeautifulSoup to read the Amazon pages.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

All packages are pinned in `requirements.txt`. We use Python 3.12 with a normal venv (we didnt use uv). Every person has their own section in the file so we dont get merge conflicts.

The API image only installs `requirements-api.txt` but always with `-c requirements.txt`, so training and the API use the same versions. This was important for us because numpy, scipy and cloudpickle have to be the same versions the model was trained with. We also pinned mlflow to the server version (2.22.4) and pandas to 2.2.3 because MLflow 2 doesnt work with pandas 3.

A new team member can do this:

```bash
git clone https://github.com/yusufBahadirAvci/amazon-review-mlops.git
cd amazon-review-mlops
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env          # write your own database name, user and password
dvc pull                      # needs DagsHub access, or: python data/download_data.py
docker compose up -d --build
```

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

We didnt use a cookiecutter template. Our project first started in Java/Spring Boot and when we moved to Python we made the folders ourselves. There is one folder for each part of the pipeline and every folder has an owner:

- `app/` (Yusuf): the FastAPI app and the crawler
- `data/` (Ceylin): downloading and validating the data
- `training/` (Ceylin): training, the Hydra config, error analysis and profiling
- `monitoring/` (Ceylin): drift report, retrain pipeline and scheduler
- `tests/`: the tests, everyone writes their own test files

We also added `PROJECT_CONTEXT.md` where we wrote our decisions and how our parts connect, and `CLAUDE.md` with rules for the AI assistant. We dont have `notebooks/` or `models/` folders because we only use scripts and the models are saved in MLflow.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

Yes. Nobody pushed to `main` directly. For every task we opened a new branch from main (like `feature/...`, `fix/...`, `docs/...`) and merged it with a pull request after the other person reviewed it. In total we had 26 pull requests from October to December. Before opening a PR we merged main into the branch and ran the tests. We didnt use dev or release branches, for two people short feature branches were enough.

We split the work by the parts of the pipeline. Ceylin did the data, training, MLflow, drift and retraining. Yusuf did the API, crawler, Docker, CI/CD and the Prometheus metrics. At the start we wrote down in `PROJECT_CONTEXT.md` how our parts connect (label rule, model name, model input and output) so we could both work at the same time.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

We use GitHub Actions ([ci.yml](../.github/workflows/ci.yml)). It runs on every pull request and every push to main and it has two jobs.

The first job is `test`. It installs `requirements.txt` and then runs `ruff check`, `ruff format --check`, all the pre-commit hooks and `pytest`. We have 176 tests and they dont need MLflow, PostgreSQL or internet, because we replace the model, the database and the Amazon pages with fakes (a fake model, SQLite in memory and saved HTML pages).

The second job is `docker`. It only runs if the tests pass and it builds the API image. When something is merged into main it also pushes the image to ghcr.io with the tags `latest` and the commit SHA.

We only test on Ubuntu with Python 3.12. We think this is enough because our API image is also Linux with Python 3.12, so CI tests the same environment the app runs in.

On our own computers pre-commit runs the same checks before every commit (ruff, formatting, some file checks and pytest), so most problems are found before we push. The Prometheus alert rules are tested separately with promtool.

Example run (merge of PR #25): https://github.com/yusufBahadirAvci/amazon-review-mlops/actions/runs/50551448847

![CI on a pull request: tests and Docker build pass](figures/ci-green.png)

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

We run the whole system with Docker Compose. It starts 4 services: `postgres-db` for the crawled reviews, `mlflow-server` for tracking and the model registry, `api` (our FastAPI app) and `prometheus`. The data is kept in volumes so nothing gets lost when we restart.

Our [Dockerfile](https://github.com/yusufBahadirAvci/amazon-review-mlops/blob/main/Dockerfile) has two stages. The first stage installs the API packages into a venv. The second stage only copies this venv and the `app/` folder and runs uvicorn as a non-root user, so there are no training or test packages in the image.

```bash
cp .env.example .env
docker compose up -d --build      # API on localhost:8000, MLflow on :5000, Prometheus on :9090
docker compose stop api           # we never use "down -v" because it deletes the volumes
```

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

- The training data is versioned with DVC and every training run saves the DVC md5 in MLflow, so we know which data was used for each model.
- The hyperparameters are in `training/configs/train.yaml` and loaded with Hydra. Every run saves its config in MLflow as `config.yaml`. You can change a value for one run, for example `python training/train.py search.C.high=5`.
- The data split uses seed 42 and we kept it in the code on purpose, so the test set is always the same. Optuna also uses seed 42.
- MLflow saves all parameters, every Optuna trial, the metrics and the classification report.
- All package versions are pinned.

To check it we ran 3 trials again in December and got the same test F1 as in October (0.6795).

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

No, we didnt. Everything runs locally with Docker Compose. Our model is small and trains on a laptop CPU in about a minute, so we decided to spend our time on the other MLOps parts instead of setting up billing and credits.

If we used Google Cloud we would use Cloud Storage for the DVC data and the MLflow artifacts, Artifact Registry and Cloud Build for the Docker image, Cloud Run for the API, Cloud SQL for PostgreSQL and Cloud Scheduler for the daily retraining. Right now the scheduler runs on our own computer because a GitHub Actions cron job cant reach our local MLflow and database. In the cloud this problem would go away.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

We didnt use Google Cloud services. But we used some other hosted services that do similar jobs:

- GitHub Actions instead of Cloud Build: runs the tests and builds the Docker image.
- GitHub Container Registry (ghcr.io) instead of Artifact Registry: stores the API image. CI pushes a new image after every merge to main.
- DagsHub instead of Cloud Storage: stores our training data for DVC. The login details are only in the local DVC config (`.dvc/config.local`) which is not committed. If someone doesnt have access they can make the same file with `python data/download_data.py`.

Training, MLflow, the database, the API and Prometheus all run in Docker on our own computers.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

No, we trained locally. The model is TF-IDF with LinearSVC or LogisticRegression on 30,000 reviews. The whole Optuna search with 20 trials takes around 70 seconds on a laptop CPU and doesnt need a GPU, so the cloud wouldnt make it much faster.

Training also uses our local MLflow server and the PostgreSQL database (for the crawled reviews), so we would have to move those to the cloud too. But the training code is ready for it. The MLflow address comes from the `MLFLOW_TRACKING_URI` environment variable, the data comes from DVC and the settings are in the Hydra config, so the same command would work on a cloud machine.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

We didnt use Google Cloud, so here are the services we used instead.

Our API image in ghcr.io (similar to Artifact Registry):

![API image in the GitHub Container Registry](figures/ghcr-image.png)

Our training data in DagsHub (similar to a Cloud Storage bucket). DagsHub is only our DVC storage and the code is on GitHub, so the data isnt shown as files on the DagsHub page. `dvc status --cloud` shows that the data on our computer and in DagsHub is the same:

![DVC: the training data in the DagsHub remote is in sync](figures/dagshub-data.png)

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

Profiling: We ran the Optuna search with cProfile (`training/profile_training.py`). More than half of the time was in the TF-IDF tokenizer of scikit-learn. The reason was that every trial split the same 25,500 reviews into tokens again (510,000 calls in 20 trials). We changed it so every review is tokenized only once for each n-gram setting and all trials reuse the tokens. A test checks that the features and predictions are exactly the same as before. With 20 trials the search went from 80.8 s to 69.1 s, about 14.5% faster.

Logging: `train.py` uses the logging module and logs the F1 of each trial, the best settings and the test results.

Bug: Great Expectations found a review with the text "n/a", pandas read it as an empty value. Now we always read the CSV with `keep_default_na=False`.

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

Yes, we used FastAPI. When the API starts it loads the model with the alias production from the MLflow model registry. If MLflow is down the API still starts but `/api/predict` returns 503 until a model is loaded.

| Endpoint | What it does |
|---|---|
| `POST /api/predict` | classifies 1-100 reviews as negative, neutral or positive |
| `POST /api/model/reload` | loads the new production model without a restart |
| `GET /health` | status of the database and the model |
| `GET /metrics` | Prometheus metrics |
| `POST /api/crawler/url`, `/api/crawler/html` | crawls a live or a saved Amazon page |
| `GET /` | demo page |

The inputs are checked with Pydantic and FastAPI also makes a docs page at `/docs` automatically.

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

We deployed it locally with Docker Compose, together with PostgreSQL, MLflow and Prometheus. CI builds the image and pushes it to ghcr.io after every merge, so it could be deployed to a cloud service, but we didnt do that.

You can call it with curl:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I love it, great quality.", "It broke after two days."]}'
# {"predictions": ["positive", "negative"], "model_version": "3"}
```

There is also a demo page at http://localhost:8000 where you paste an Amazon product link and see the results. When the retrain pipeline makes a new production model it calls `/api/model/reload`, so the API changes the model without restarting.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

Yes, we did both.

Functional tests: we use pytest with FastAPI's TestClient. We have 176 tests and all of them pass. The API tests check normal predictions, wrong inputs (empty list, more than 100 texts, empty or too long texts give 400), 503 when there is no model, model reload (also when it fails), the health endpoint and the Prometheus metrics. The model and the database are fakes so all tests run in about 13 seconds.

Load test: we used Locust (`tests/locustfile.py`) with 20 users for 1 minute. Each user sends 1-5 reviews to `/api/predict` or calls `/health`.

| Endpoint | Requests | Failures | Median | p95 |
|---|---|---|---|---|
| `POST /api/predict` | 740 | 0 | 56 ms | 67 ms |
| `GET /health` | 145 | 0 | 9 ms | 24 ms |

There were no failures and around 15 requests per second. After the first few requests the predictions took about 60 ms, much lower than the 1 second limit of our HighLatency alert.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Yes. Prometheus collects metrics from `/metrics` every 15 seconds: number of requests, response times, CPU and memory, predictions per label and the loaded model version. We also have 4 alert rules: `ApiDown`, `ModelNotLoaded`, `HighErrorRate` (more than 5% of requests fail for 5 minutes) and `HighLatency` (95% of requests slower than 1 second). We tested them with promtool and also live, when we stopped the API `ApiDown` fired after about a minute.

For data drift we use Evidently. Every day the scheduler compares the crawled reviews with the training data. If there is drift the data is validated and a new model is trained, and it only goes to production if its F1 is higher. We tested this on the presentation laptop with 61 real crawled reviews. Drift was found (text length 0.77, word count 0.70), a new model (version 11) was trained with the crawled reviews but its F1 was lower, so version 3 stayed in production.

Without monitoring the model could slowly get worse and we wouldnt notice, and we also wouldnt know when the API is down.

![Prometheus: ApiDown firing while the API was stopped](figures/prometheus-alert-firing.png)

![Evidently drift report](figures/drift-report.png)

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

We used both. Optuna tries 20 settings in each run (LogisticRegression or LinearSVC, `C`, n-grams, `min_df`, `max_features`, `sublinear_tf`) and picks the one with the best validation F1. MLflow saves each training as one run and every Optuna trial as a nested run, together with the parameters, the data version, the config, the metrics and the model.

Every run registers a new version of `sentiment-model`, but the production alias only moves if the test F1 is better. Our production model is version 3: TF-IDF with LinearSVC, test macro F1 0.70 (positive 0.82, negative 0.69, neutral 0.59). For example version 9 with character n-grams got 0.6985 so it wasnt promoted.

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

How it works:

1. Data: we take 30,000 English reviews from the Hugging Face dataset McAuley-Lab/Amazon-Reviews-2023. The labels come from the stars (1-2 negative, 3 neutral, 4-5 positive). The data is versioned with DVC and checked with Great Expectations.
2. Training: `train.py` reads the Hydra config, runs Optuna, logs everything to MLflow and registers the model. Only a better model becomes production.
3. Serving: the FastAPI app runs in Docker, loads the production model and returns predictions.
4. New data: the crawler saves reviews from Amazon pages in PostgreSQL.
5. Monitoring and retraining: every day the scheduler runs the retrain pipeline. Evidently checks for drift, then the data is validated and a new model is trained. The crawled reviews are only added to the train split so the test set stays the same. If the production model changes the API reloads it. Prometheus collects the API metrics and checks the alert rules.
6. CI/CD: every change goes through a pull request. GitHub Actions runs the checks and the tests, builds the image and pushes it to ghcr.io.

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

Library versions: the API image installed newer versions of numpy, scipy and cloudpickle than the ones the model was trained with. We pinned them and made the API take its versions from `requirements.txt`. We had a similar problem with MLflow, the client and server versions have to match and MLflow 2 doesnt work with pandas 3. So we upgraded both to 2.22.4 and pinned pandas. At first MLflow also tried to save the model files on our own computer instead of on the server, we fixed it with `--artifacts-destination`.

Amazon blocking the crawler: Amazon often shows a captcha. We decided not to bypass it. Instead you can save the page in the browser and upload it.

Drift was always detected: our training data is balanced but real reviews are about 66% positive, so the stars and predictions were always different and every check said drift. Now only text length and word count can trigger retraining.

The neutral class: neutral has the lowest F1 (0.59). 89% of the errors involve neutral, because many 3 star reviews actually sound positive or negative. We tried character n-grams but it didnt help.

Scheduling: a GitHub Actions cron job couldnt reach our local services, so the scheduler runs on our own computer.

Duplicate reviews: the duplicate check uses the product ID and the text. When we uploaded a saved page without its URL and then again with the URL, the same reviews were saved twice. We removed the duplicates and now we always upload saved pages with their URL.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

Ceylin Küçük: data download and DVC, Great Expectations, training with Optuna and MLflow, the model registry and promotion rule, the Hydra config, profiling, error analysis, the Evidently drift report, the retrain pipeline and scheduler, the Prometheus alerts, the load test and the README parts about data, model and monitoring.

Yusuf Bahadır Avcı: moving the project from Java to Python, the FastAPI app, the crawler, the database models, `/api/predict` and model reload, the Dockerfile and the api service, GitHub Actions and ghcr.io, the Prometheus metrics, the demo page and the first README.

Together: the end-to-end test, reviewing each others pull requests, the README, this report and the presentation.

AI tools: we used Claude Code in PyCharm as a coding assistant. We wrote rules for it in `CLAUDE.md` (for example which folders belong to who and which commands it should never run). We used it to write code and tests, find bugs, write documentation and help with this report. Every change still went through a pull request, the tests and a review from the other person.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

- A web crawler for English Amazon pages, with a mode for saved pages when Amazon blocks us.
- A demo page where you paste a product link and see the share of positive, neutral and negative reviews, and the reviews where the stars dont match the predicted sentiment.
- Automatic retraining that only replaces the model if the new one is better, and reloads the API without downtime.
- Data validation with Great Expectations before training.
- Error analysis (confusion matrix, F1 by category and by review length) saved in MLflow.
- Unit tests for our Prometheus alert rules.
