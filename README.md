# ML Model Scoring, Monitoring and Re-deployment System

**An automated monitoring loop for a deployed ML model.** It ingests new data, checks whether the production model has drifted, and if so retrains, re-scores and re-deploys it. It then runs diagnostics (latency, data integrity, dependency staleness) and serves everything through a Flask API. A cron job runs the whole loop.

[![CI](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/ci.yml/badge.svg)](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/ci.yml)
[![Secret scan](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/BorchaniSalma/Risk-Assessment-System/actions/workflows/gitleaks.yml)
[![codecov](https://codecov.io/gh/BorchaniSalma/Risk-Assessment-System/branch/master/graph/badge.svg)](https://codecov.io/gh/BorchaniSalma/Risk-Assessment-System)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)

The model predicts customer churn (`Exited`) from bank-customer data with a logistic regression. The project is about the **lifecycle around the model**, not the model itself.

> Built as the capstone project of the Udacity **Machine Learning DevOps Engineer** Nanodegree, starting from Udacity's starter template.

## Contents

1. [Lifecycle](#lifecycle)
2. [Features](#features)
3. [Tech stack](#tech-stack)
4. [Results](#results)
5. [How to run](#how-to-run)
6. [API](#api)
7. [Project structure](#project-structure)
8. [What I'd do next](#what-id-do-next)

## Lifecycle

```mermaid
flowchart LR
    cron([cron, every 10 min]) --> check{New CSV files<br/>in sourcedata/?}
    check -- no --> stop1([stop])
    check -- yes --> ingest[Ingest<br/>merge, deduplicate, encode]
    ingest --> drift{Deployed model<br/>scores lower on<br/>the new data?}
    drift -- no --> stop2([keep deployed model])
    drift -- yes --> train[Retrain]
    train --> score[Score<br/>F1 on test data]
    score --> deploy[Re-deploy<br/>model, score, ingested files]
    deploy --> diagnose[Diagnose<br/>latency, missing data,<br/>outdated packages]
    diagnose --> report[Report<br/>confusion matrix, API calls]
```

| Step | Script | Output |
|---|---|---|
| Ingest | `ingestion.py` | `ingesteddata/finaldata.csv`, `ingesteddata/ingestedfiles.txt` |
| Train | `training.py` | `practicemodels/bettertrainedmodel.pkl` |
| Score | `scoring.py` | `practicemodels/latestscore.txt` (F1 on `testdata/`) |
| Deploy | `deployment.py` | copies the model, score and ingested-file list to `production_deployment/` |
| Diagnose | `diagnostics.py` | predictions, summary statistics, missing-data %, step timings, outdated packages |
| Report | `reporting.py` | `practicemodels/confusionmatrix.png` (deployed model on test data) |
| Orchestrate | `fullprocess.py` | runs the loop above |

The folders are set in [`config.json`](config.json).

## Features

- **New-data detection:** compares the files in `sourcedata/` with the list of files the deployed model was trained on.
- **Drift detection:** scores the deployed model on the newly ingested data. If its F1 score is lower than the deployed score, it retrains and re-deploys.
- **Consistent preprocessing:** a single module ([`preprocessing.py`](preprocessing.py)) handles cleaning, category encoding and feature selection. Training, scoring, diagnostics and the API all use it, so they always see the same features.
- **Diagnostics:**
  - how long the ingestion and training steps take;
  - summary statistics and the share of missing values per column;
  - outdated dependencies.
- **Flask API** for predictions, the deployed score, summary statistics and diagnostics.
- **Scheduling** with cron ([`cronjob.txt`](cronjob.txt)).
- **Tests and CI:** a pytest suite with coverage (uploaded to Codecov) and a GitHub Actions workflow running ruff and pytest. gitleaks scans every push for secrets, and Dependabot keeps `uv.lock` and the actions up to date.
- **Developer setup:** dependencies locked with uv, pre-commit hooks (ruff, uv-lock, gitleaks) and a dev container.

## Tech stack

| Area | Tools |
|---|---|
| Data and model | pandas, scikit-learn (logistic regression) |
| API | Flask, gunicorn |
| Reporting | matplotlib, seaborn |
| Scheduling | cron |
| Quality | uv, ruff, pre-commit, pytest + coverage, Codecov, gitleaks, Dependabot, GitHub Actions |

## Results

<!-- TODO(Salma): retrain with the fixed preprocessing (see "How to run", step 2), then add here:
- the F1 score from practicemodels/latestscore.txt
- the confusion matrix: ![Confusion matrix](practicemodels/confusionmatrix.png)
The committed model and score predate the encoding fix, so their numbers are not representative. -->

## How to run

**Requirements:** Python 3.12 and a Unix-like system for cron (Linux, macOS or WSL).

### 1. Install

```bash
git clone https://github.com/BorchaniSalma/Risk-Assessment-System.git
cd Risk-Assessment-System
uv sync                          # creates .venv from uv.lock (installs Python 3.12 if needed)
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pre-commit install               # ruff, uv-lock and gitleaks before each commit
pytest -q --cov
```

No uv? `pip install -r requirements.txt pytest` also works: `requirements.txt` is exported from `uv.lock`. You can also open the folder in VS Code and choose **Reopen in Container**.

### 2. Train and deploy a first model

`ingestion.py` reads new data from `sourcedata/`. Start with the practice data:

```bash
cp practicedata/*.csv sourcedata/
python ingestion.py      # -> ingesteddata/finaldata.csv
python training.py       # -> practicemodels/bettertrainedmodel.pkl
python scoring.py        # -> practicemodels/latestscore.txt
python deployment.py     # -> production_deployment/
python reporting.py      # -> practicemodels/confusionmatrix.png
python diagnostics.py    # prints the diagnostics
```

### 3. Start the API

```bash
python app.py            # http://localhost:5000
python apicalls.py       # in a second terminal; writes practicemodels/apireturns.txt
```

### 4. Run the monitoring loop

Drop a new CSV file with the same columns into `sourcedata/`, then run:

```bash
python fullprocess.py
```

It stops if there is no new data, or if the deployed model does not score worse on it. Otherwise it retrains, re-deploys and reports.

### 5. Schedule it with cron

1. In [`cronjob.txt`](cronjob.txt), replace `/path/to/Risk-Assessment-System` with the absolute path of your clone. If you use a virtual environment, use its `python` instead of `python3`.
2. Run `crontab -e` and paste the line.
3. The loop then runs every 10 minutes and appends its output to `fullprocess.log`.

## API

| Method | Endpoint | Returns |
|---|---|---|
| POST | `/prediction` with `{"file_name": "testdata/testdata.csv"}` | Predictions of the deployed model for that file |
| GET | `/scoring` | F1 score of the deployed model |
| GET | `/summarystats` | Mean, median and standard deviation of each numeric column |
| GET | `/diagnostics` | Missing-data %, step timings and outdated packages |

`/diagnostics` re-runs ingestion and training to time them, so it takes a few seconds.

```bash
curl -X POST -H "Content-Type: application/json" \
     -d '{"file_name": "testdata/testdata.csv"}' localhost:5000/prediction
curl localhost:5000/scoring
```

## Project structure

```
.
├── config.json              Folder settings
├── pyproject.toml, uv.lock  Dependencies (uv), pytest, coverage and ruff settings
├── preprocessing.py         Shared cleaning, encoding and feature selection
├── ingestion.py             Merge new CSV files
├── training.py              Train the logistic regression
├── scoring.py               F1 score of a model on a dataset
├── deployment.py            Copy model, score and file list to production
├── diagnostics.py           Latency, data integrity and dependency checks
├── reporting.py             Confusion matrix
├── fullprocess.py           Monitoring loop (new data -> drift -> re-deploy)
├── app.py, wsgi.py          Flask API
├── apicalls.py              Calls every endpoint and saves the responses
├── cronjob.txt              Cron schedule
├── sourcedata/              New data arrives here
├── practicedata/            Training data (train1.csv, train2.csv)
├── testdata/                Test data for scoring
├── ingesteddata/            Merged, cleaned data
├── practicemodels/          Latest trained model, score and report
├── production_deployment/   Deployed model, score and ingested-file list
└── tests/                   pytest suite
```

## What I'd do next

- **Drift reports:** replace the F1 comparison with Evidently AI data-drift and model-quality reports.
- **Model registry:** track models in the MLflow Model Registry with staging and production stages, instead of copying pickle files.
- **Orchestration:** schedule the loop with Prefect or Dagster instead of cron, to get retries, logs and a UI.
- **Serving:** serve the model with FastAPI in Docker.
- **Explanations:** add SHAP explanations for individual predictions.

## License

[MIT](LICENSE) © Salma Borchani. The project structure follows the starter template of the Udacity Machine Learning DevOps Engineer Nanodegree.
