# Visa Intelligence — End-to-End Machine Learning & MLOps Platform

Historical classification of US employment-visa petitions, with a reproducible training pipeline, drift checks, a JSON API, and a container image that can be published to AWS.

Maintainer: Kiran Kumar Reddy.

The original project is [entbappy/MLOPs-Production-Ready-Machine-Learning-Project](https://github.com/entbappy/MLOPs-Production-Ready-Machine-Learning-Project) by Bappy Ahmed, released under the MIT license. This repository keeps that problem, dataset, and pipeline shape. The engineering changes are listed under [What changed in this version](#what-changed-in-this-version). The upstream notebook's accuracy figure is not a result of this version.

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![License MIT](https://img.shields.io/badge/license-MIT-lightgrey)
![CI](https://img.shields.io/badge/workflow-CI-2088FF)

The CI badge names the workflow in `.github/workflows/ci.yml`. It is not a claim that a particular commit has passed on GitHub.

## Overview

EasyVisa petitions in the public Kaggle extract are labeled `Certified` or `Denied`. The training job learns a classifier for that historical label. The API and the web form return the same two labels. Class 0 is Certified. Class 1 is Denied.

The application is an educational demonstration. It does not provide immigration or legal advice, an official decision, or a guaranteed visa outcome.

## Business problem

Employers file employment-based visa petitions with a set of attributes: where the employee is from, their education and experience, whether the job is full time, the employer's size and age, the work region, and the prevailing wage and its unit. The historical outcome is recorded as `case_status`.

The project objective is to train, evaluate, and serve a classifier for that outcome, and to keep training and serving on the same feature transformations. It is not an objective of this project to recommend or automate a real filing.

## Dataset

The file `notebooks/Visadataset.csv` is the EasyVisa table published on Kaggle: <https://www.kaggle.com/datasets/moro23/easyvisa-dataset>.

It has 25,480 rows and 12 columns. In this copy there are no nulls and no duplicate case ids. The classes are imbalanced: 17,018 Certified and 8,462 Denied. Thirty-three employee counts are negative. Wages are stored in mixed units. The table has no applicant identifier beyond `case_id`, no decision date, and no narrative from the petition. Column definitions are in [docs/data_dictionary.md](docs/data_dictionary.md).

## Features

- MongoDB export with a timeout and retries, plus a CSV path for local runs.
- Schema checks, duplicate-id checks, unknown-category checks, and an Evidently drift report.
- A shared feature function for training, evaluation, and prediction.
- Seeded, stratified splitting and training-only `SMOTEENN`.
- Grid search over k-nearest neighbors and a random forest, configured in `config/model.yaml`.
- F1 comparison against the current production model, with a configurable improvement threshold.
- Local model promotion, with an optional S3 upload.
- A form and JSON prediction API, a health check, and a readiness check.
- Pytest coverage of the pipeline and the API without cloud credentials. The local run on Python 3.11.0 was 45 passed, 0 failed, 80.04% combined statement and branch coverage of `us_visa` and `app`.
- A Python 3.11 image, Compose for the API and MongoDB, and separate CI and manual CD workflows.

## Technology

Python 3.11, pandas, scikit-learn, imbalanced-learn, Evidently 0.4, PyMongo, boto3, FastAPI, Jinja2, Docker, and GitHub Actions.

`neuro_mf` and `from_root` are not dependencies. The model search reads the original YAML schema inside this repository.

## Architecture

```mermaid
flowchart TB
  subgraph sources [Data]
    CSV[EasyVisa CSV]
    Mongo[(MongoDB visa_data)]
  end

  subgraph training [Training pipeline]
    Ingest[Ingestion and split]
    Validate[Validation and drift]
    Transform[Features and SMOTEENN]
    Search[Model search]
    Compare[Promotion check]
  end

  subgraph registry [Artifacts]
    Disk[Local model file]
    S3[(S3 bucket when set)]
  end

  subgraph serving [Serving]
    UI[Prediction form]
    API[FastAPI]
  end

  CSV --> Ingest
  Mongo --> Ingest
  Ingest --> Validate --> Transform --> Search --> Compare
  Compare --> Disk
  Compare --> S3
  UI --> API
  API --> Disk
  API --> S3
```

## Data flow

```mermaid
flowchart LR
  Raw[Raw petition row] --> Age[company_age]
  Age --> Drop[Drop case_id and year established]
  Drop --> Encode[Fit column transformer on train]
  Encode --> Sample[SMOTEENN on train only]
  Sample --> Model[Selected classifier]
  Encode --> Holdout[Unchanged test rows]
  Holdout --> Metrics[Accuracy precision recall F1 ROC-AUC]
  Model --> Artifact[USvisaModel artifact]
```

## Training pipeline

`python scripts/train.py` runs the stages in order.

1. **Ingestion.** `DATA_SOURCE=mongodb` reads `DATABASE_NAME` and `COLLECTION_NAME`. `DATA_SOURCE=csv` reads `DATASET_PATH`. The split is 80/20, stratified on `case_status`, seed 42.
2. **Validation.** Column names, missing values, duplicate `case_id`, and categories outside `config/schema.yaml` fail the run. Evidently's data-drift preset compares the train and test frames after `case_id` is removed. A drift flag is stored in the report and stops the run only when `FAIL_ON_DATA_DRIFT=true`.
3. **Transformation.** `company_age` is the reference year minus `yr_of_estab`. The column transformer is fit on training features. `SMOTEENN` then balances the training matrix. The test matrix is only transformed.
4. **Training.** `config/model.yaml` lists `KNeighborsClassifier` and `RandomForestClassifier` with the original small grids. Cross-validated accuracy must reach `MODEL_EXPECTED_SCORE` (default 0.6).
5. **Evaluation.** Both the new artifact and the S3 model, if a bucket is configured and an object is present, are scored with F1 on the engineered test frame. Denied is the positive class. The metadata file also stores accuracy, precision, recall, ROC-AUC, and the confusion matrix when those values can be computed.
6. **Promotion.** With no production model, an accepted training run is copied to `LOCAL_MODEL_PATH`. With a production model, test F1 must improve by at least `MODEL_ACCEPTANCE_THRESHOLD` (default 0.02). The S3 upload runs only when `MODEL_BUCKET_NAME` is set.

```mermaid
flowchart TD
  A[Start] --> B[Ingest]
  B --> C{Schema valid?}
  C -->|no| X[Stop and write failure report]
  C -->|yes| D[Drift report]
  D --> E{Fail on drift?}
  E -->|yes and drift| X
  E -->|no| F[Transform train and test]
  F --> G[Resample train]
  G --> H[Grid search]
  H --> I{CV accuracy at least 0.6?}
  I -->|no| X
  I -->|yes| J[Score unresampled test]
  J --> K{Promote?}
  K -->|yes| L[Local file and optional S3]
  K -->|no| M[Keep current production model]
```

## Prediction

```mermaid
flowchart TD
  Request[Form or JSON body] --> Check[Validate categories and ranges]
  Check -->|invalid| Unprocessable[422 and field messages]
  Check -->|valid| Resolve{Local artifact?}
  Resolve -->|yes| Score[Preprocessor and estimator]
  Resolve -->|no bucket| Unavailable[503 model not ready]
  Resolve -->|bucket set| S3[Load S3 object]
  S3 --> Score
  Score --> Label[Certified or Denied]
  Label --> Response[JSON or result card]
```

The form posts to `POST /`. JSON clients use `POST /api/v1/predict` or `POST /predict`. A class probability is returned only when the loaded estimator implements `predict_proba`. The UI calls that value the predicted-class probability and says it is not a chance of an official outcome.

## Repository layout

```text
app.py                         FastAPI application
config/schema.yaml             Columns, encoders, allowed categories
config/model.yaml              Candidate estimators and grids
us_visa/components             Ingestion through promotion
us_visa/pipeline               Training run and prediction helpers
us_visa/features.py            Shared feature construction
templates/usvisa.html          Prediction form
static/css/style.css           Form layout
notebooks/Visadataset.csv      EasyVisa extract
tests/                         Unit and integration tests
docs/                          Architecture, deployment, data dictionary, model card
.github/workflows/ci.yml       Lint, tests, image build
.github/workflows/cd.yml       Manual ECR publish
```

`us_visa/pipline` remains as a deprecated import path so older commands that used the misspelled package still resolve.

## Installation

Requirements: Python 3.11 and the packages in `requirements.txt`. Development tools are in `requirements-dev.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env
```

Use `source .venv/bin/activate` and `cp .env.example .env` on macOS or Linux.

## Environment

| Variable | Purpose | Default |
| --- | --- | --- |
| `DATA_SOURCE` | `mongodb` or `csv` | `mongodb` |
| `DATASET_PATH` | CSV used when the source is `csv` | `notebooks/Visadataset.csv` |
| `MONGODB_URL` | MongoDB URI | unset |
| `DATABASE_NAME` | Database | `US_VISA` |
| `COLLECTION_NAME` | Collection | `visa_data` |
| `MODEL_BUCKET_NAME` | S3 bucket; empty disables S3 | empty |
| `MODEL_S3_KEY` | Object key | `model.pkl` |
| `LOCAL_MODEL_PATH` | Served artifact | `artifact/production/model.pkl` |
| `AWS_REGION` | Region for boto3 | `us-east-1` |
| `AWS_ACCESS_KEY_ID` | Optional explicit key | unset |
| `AWS_SECRET_ACCESS_KEY` | Optional explicit secret | unset |
| `MODEL_EXPECTED_SCORE` | Minimum cross-validated accuracy | `0.6` |
| `MODEL_ACCEPTANCE_THRESHOLD` | Minimum F1 gain to replace a model | `0.02` |
| `FAIL_ON_DATA_DRIFT` | Block training when drift is flagged | `false` |
| `REFERENCE_YEAR` | Year used to derive company age | current year |
| `RANDOM_STATE` | Split, sampler, and forest seed | `42` |
| `APP_HOST` / `APP_PORT` | Bind address | `0.0.0.0` / `8080` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `TRAINING_API_TOKEN` | Enables `POST /train` | unset |
| `CORS_ORIGINS` | Allowed browser origins | localhost on port 8080 |

Do not put real passwords or access keys in a tracked file.

## Local execution

Score the bundled CSV without MongoDB:

```bash
set DATA_SOURCE=csv
set MODEL_BUCKET_NAME=
python scripts\train.py
python app.py
```

Training writes `artifact/latest_pipeline_summary.yaml` and a `training_metadata.yaml` next to the model. Those files are gitignored. The full k-nearest-neighbor grid on the full table is slow because each fit scores a large neighbor search. That cost is the configured search, not an extra model.

Load MongoDB from the CSV when you want the database path:

```bash
set MONGODB_URL=mongodb://localhost:27017
python scripts\import_csv_to_mongo.py
set DATA_SOURCE=mongodb
python scripts\train.py
```

## API

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Process is up. |
| `GET` | `/ready` | 200 when a model loads, otherwise 503. |
| `GET` | `/` | Prediction form. |
| `POST` | `/` | Form submission. Returns HTML. |
| `POST` | `/predict` | JSON prediction. |
| `POST` | `/api/v1/predict` | Same JSON contract. |
| `GET` | `/api/v1/model-info` | Labels, features, and whether a model is loaded. |
| `POST` | `/train` | Disabled with 403 unless a training token is configured. |

OpenAPI is served at `/docs`.

Example:

```bash
curl -s http://127.0.0.1:8080/api/v1/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"continent\":\"Asia\",\"education_of_employee\":\"Doctorate\",\"has_job_experience\":\"Y\",\"requires_job_training\":\"N\",\"no_of_employees\":250,\"region_of_employment\":\"West\",\"prevailing_wage\":85000,\"unit_of_wage\":\"Year\",\"full_time_position\":\"Y\",\"company_age\":18}"
```

A response has this shape. `label` is either `Certified` or `Denied`. `predicted_class_probability` is a number from the loaded estimator when it implements `predict_proba`, and `null` when it does not. This document does not include a measured EasyVisa score.

```json
{
  "label": "Certified",
  "prediction": 0,
  "predicted_class_probability": null,
  "disclaimer": "This application is an educational machine learning demonstration. It does not provide immigration or legal advice, official decisions, or guaranteed visa outcomes."
}
```

Invalid categories return 422. A missing model returns 503. Unexpected server errors return 500 with a short message and no traceback.

## Docker

```bash
docker compose up --build
```

The API container listens on port 8080 and MongoDB on port 27017. The image uses `python:3.11-slim-bookworm`, installs `requirements.txt`, and runs as a non-root user. This workspace did not have a Docker daemon, so the image was not built locally. The CI workflow builds it.

## Tests

```bash
pytest --cov=us_visa --cov=app --cov-report=term-missing
ruff check .
mypy us_visa
```

The suite uses synthetic frames and fakes for MongoDB and the classifier. It does not read production credentials. A full EasyVisa training run is a separate command, and its metrics belong in the generated metadata file rather than in this document until that command has been executed.

## CI/CD

```mermaid
flowchart LR
  Push[Push or pull request] --> CI[CI workflow]
  CI --> Lint[Ruff]
  CI --> Test[Pytest]
  CI --> Types[mypy]
  CI --> Image[Docker build]
  Manual[Manual dispatch] --> CD[CD workflow]
  CD --> ECR[Push image to your ECR]
  CD --> Optional[Optional EC2 restart]
```

CI does not use AWS credentials. CD is `workflow_dispatch` only. It assumes an IAM role through GitHub OIDC, pushes to the ECR repository named by `ECR_REPOSITORY`, and restarts an instance only when the `deploy_to_ec2` input is true. Details and the permission set are in [docs/deployment.md](docs/deployment.md).

## AWS deployment

Provision ECR, and optionally EC2, an instance profile, and an S3 bucket, in your own account. Store `AWS_ROLE_ARN`, `AWS_REGION`, and `ECR_REPOSITORY` in a GitHub `production` environment. Keep the runtime `.env` on the instance. The deployment document lists a narrower IAM set than the upstream instructions, which attached full EC2 and ECR policies.

This project does not deploy to the original author's account.

## Security

Secrets stay in the environment. Model loading uses dill and is limited to the configured artifact. Prediction logs store the label and probability, not the wage or the headcount. See [SECURITY.md](SECURITY.md).

The upstream README published an AWS account ID. It has been removed from the working tree. History still contains it. Rotate credentials that belonged to that account and do not reuse its repositories.

## Model limitations

Read [docs/model_card.md](docs/model_card.md) before citing a metric.

- The label is a historical class, not a decision.
- Education is ordinal-encoded alphabetically.
- Wage units are not normalized.
- Employee count and company age are both power-transformed and standard-scaled.
- Class balance in the source table is uneven, and group rates differ. The model can repeat those patterns.
- `company_age` depends on the reference year used at training time.

## Further work

- Calibrate probabilities and record the calibration method.
- Replace the alphabetical education codes with an explicit order, and retrain.
- Express wage in one unit before scaling.
- Add a scheduled drift comparison between recent prediction logs and the training frame.
- Split the k-nearest-neighbor search onto a smaller sample or an approximate index so a full run is cheaper.

## License

MIT. Copyright 2024 Bappy Ahmed. Copyright 2026 Kiran Kumar Reddy. See [LICENSE](LICENSE).
