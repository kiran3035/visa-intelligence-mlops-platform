# Implementation report

Maintainer: Kiran Kumar Reddy.

Date of this validation: 1 December 2026.

Branch: `refactor/visa-intelligence`.

Base commit: `b4ea345` (`Update README.md`, Bappy Ahmed, shallow clone of <https://github.com/entbappy/MLOPs-Production-Ready-Machine-Learning-Project>).

The working tree is uncommitted. Nothing was pushed.

## Project overview

Visa Intelligence is the EasyVisa classification workflow from the upstream repository, rebuilt as a maintainable MLOps application. It still predicts `case_status` for a historical US employment-visa petition. Certified is class 0 and Denied is class 1. The pipeline still ingests data, validates it, transforms it, searches the same two candidate families, evaluates them, and can promote a model for the FastAPI form and JSON API. MongoDB, Evidently drift reports, optional S3, Docker, and GitHub Actions remain part of the design.

The model is a historical classifier. It does not issue a visa decision.

## Original versus improved implementation

| Area | Upstream | This repository |
| --- | --- | --- |
| Displayed label | The form treated class 1 as an approval. | Class 0 is Certified and class 1 is Denied, matching `TargetValueMapping`. |
| Resampling | `SMOTEENN` was fit on the train and test matrices. | `SMOTEENN` is fit on the training matrix only. Test metrics use the unresampled split. |
| Promotion | The configured F1 gain was not applied to the decision. | A first model can be promoted. A later model is promoted only when test F1 improves by `MODEL_ACCEPTANCE_THRESHOLD` (default 0.02). |
| Model search | `neuro_mf` read `config/model.yaml`. | `us_visa/utils/model_factory.py` reads the same YAML. Candidates remain k-nearest neighbors and a random forest. |
| Drift | An older Evidently profile API. | Evidently 0.4 `Report` with `DataDriftPreset`. `case_id` is excluded. Drift fails the run only when `FAIL_ON_DATA_DRIFT=true`. |
| Configuration | A bucket name and cloud account details were in source and the README. | Bucket, MongoDB, AWS region, ports, thresholds, and the training token come from the environment. Empty `MODEL_BUCKET_NAME` keeps the model local. |
| Training API | A public training route. | `POST /train` requires `TRAINING_API_TOKEN` and `X-Training-Token`. `python scripts/train.py` is the supported command. |
| Interface | The original form. | Visa Intelligence form with field help, validation, a loading state, a result card, and an educational disclaimer. |
| Tests and CI | One AWS-oriented workflow. | Pytest without cloud credentials, Ruff, mypy, a credential-free CI workflow, and a manual CD workflow. |

Two behaviors were left in place because changing them would change the feature space: the column transformer both power-transforms and standard-scales `no_of_employees` and `company_age`, and education is encoded alphabetically by `OrdinalEncoder`. Wages are not converted across Hour, Week, Month, and Year. Negative employee counts remain in training data. The prediction form rejects a headcount below 1.

No EasyVisa accuracy figure is published here. The upstream notebook figure that came from a resampled test set is not repeated as a result. The only training execution in this validation was the synthetic integration test and a temporary local smoke artifact used to exercise the form. That artifact was deleted and was not a published evaluation.

## Files modified

- `.dockerignore`, `Dockerfile`: Python 3.11 slim image, non-root user, health check, smaller build context.
- `.gitignore`: secrets, virtual environments, logs, coverage output, and `artifact/`.
- `LICENSE`: 2026 copyright for Kiran Kumar Reddy added beside the 2024 Bappy Ahmed notice.
- `README.md`: portfolio document, four Mermaid diagrams, and the measured test result.
- `app.py`: health, readiness, model info, form, JSON prediction, and a gated training route.
- `config/model.yaml`: same candidate grids, with `verbose: 0`, `n_jobs: 1`, and `random_state: 42` on the forest.
- `config/schema.yaml`: original columns plus `domain_values` used by validation and the API.
- `demo.py`, `template.py`: call the `pipeline` package. `template.py` no longer points new projects at the misspelled package.
- `requirements.txt`, `setup.py`: pinned production dependencies, package metadata for this maintainer, version 1.0.0.
- `static/css/style.css`, `templates/usvisa.html`: Visa Intelligence interface.
- `notebooks/mongodb_demo.ipynb`: connection string comes from the environment.
- `us_visa` components, entities, configuration, storage, logger, exception, and utils: typed, logged, and split so training and prediction share `engineer_features`.

## Files added

- `.env.example`
- `.github/workflows/ci.yml`
- `.github/workflows/cd.yml`
- `.pre-commit-config.yaml`
- `CHANGELOG.md`
- `CONTRIBUTING.md`
- `SECURITY.md`
- `docker-compose.yml`
- `pyproject.toml`
- `requirements-dev.txt`
- `docs/architecture.md`
- `docs/data_dictionary.md`
- `docs/deployment.md`
- `docs/model_card.md`
- `docs/refactoring-plan.md`
- `docs/implementation-report.md`
- `notebooks/exploratory_data_analysis.ipynb`
- `notebooks/model_experimentation.ipynb`
- `notebooks/data_drift_demo.ipynb`
- `scripts/train.py`
- `scripts/import_csv_to_mongo.py`
- `tests/conftest.py`
- `tests/synthetic_data.py`
- `tests/unit/test_domain_and_promotion.py`
- `tests/unit/test_features_and_validation.py`
- `tests/unit/test_ingestion_and_validation.py`
- `tests/unit/test_model_factory_and_loader.py`
- `tests/unit/test_repository_hygiene.py`
- `tests/unit/test_storage.py`
- `tests/integration/test_api.py`
- `tests/integration/test_training_pipeline.py`
- `us_visa/compat.py`
- `us_visa/domain.py`
- `us_visa/features.py`
- `us_visa/entity/model_resolver.py`
- `us_visa/pipeline/__init__.py`
- `us_visa/pipeline/prediction_pipeline.py`
- `us_visa/pipeline/training_pipeline.py`
- `us_visa/utils/metrics.py`
- `us_visa/utils/model_factory.py`

`us_visa/pipline` remains as a deprecation shim so older imports still resolve.

## Files removed

- `.github/workflows/aws.yaml`: it authenticated to the original owner's deployment path. CI and a manually dispatched CD workflow replace it. CD does not run on push.
- `notebooks/1_EDA_US_visa.ipynb` and `notebooks/2_Feature_Engineering_and_Model_Training.ipynb`: replaced by the two organized notebooks. Saved outputs and the resampled-test accuracy claim were not carried forward.
- `notebooks/data_drift_demo_evidently.ipynb`: replaced by `notebooks/data_drift_demo.ipynb`, which uses the current Evidently report API and has no saved execution output.
- `notebooks/boston_data_drift_report.html`: a Boston-housing drift page that was unrelated to EasyVisa.

`notebooks/Visadataset.csv` was moved from `notebook/` and kept.

## Architecture improvements

Configuration is read when it is needed, not frozen at import. The prediction package loads Evidently only when a drift report is requested, so the API process does not import the monitoring stack. Model resolution prefers a local artifact and uses S3 only when a bucket is configured. The training pipeline writes `artifact/latest_pipeline_summary.yaml` and, on failure, `artifact/latest_failure.yaml`. Those directories are gitignored.

## Machine learning improvements

Ingestion can read the CSV or MongoDB. MongoDB uses a timeout, retries, and TLS certificates only for `mongodb+srv` URLs. Validation checks the schema, missing values, duplicate `case_id` values, and unexpected categories. Negative employee counts are reported and do not fail the run. The split is stratified on `case_status` with `RANDOM_STATE` defaulting to 42. Evaluation scores the candidate and the current production model on the same engineered, unresampled test frame. Training metadata is written beside the model. Prediction logs store the label, class id, and probability only.

## Testing results

Commands that completed successfully on Python 3.11.0 in `.venv`:

- `ruff check .`
- `mypy us_visa app.py` — 38 source files, no issues.
- `python -m compileall` on `us_visa`, `app.py`, `scripts`, and `demo.py`.
- `pytest --cov=us_visa --cov=app --cov-fail-under=80`

Final pytest run after the dependency bumps:

- 45 passed
- 0 failed
- 2 warnings (Starlette `anyio` deprecation, Evidently importing `LinAlgError` from `scipy.linalg.basic`)
- Coverage of `us_visa` and `app`: 1,596 statements, 277 missed, 258 branches, 71 partial branches, **80.04%** combined coverage.

The integration test trains a small random forest on 240 synthetic rows. It checks validation, promotion, and that the test matrix has 48 rows. It is not an EasyVisa score.

API smoke against a temporary local artifact, then deleted:

- `GET /health` returned `{"status":"ok"}`.
- `GET /ready` returned ready, source `local`, estimator `RandomForestClassifier`.
- `GET /api/v1/model-info` returned labels 0 Certified and 1 Denied, the feature list, and the disclaimer. It did not return a bucket name or a filesystem path.
- `POST /api/v1/predict` returned class 1, label Denied, and a predicted-class probability produced by that temporary forest. That probability is not a project metric.
- The browser form at `http://127.0.0.1:8765/` submitted the same inputs, showed Denied and class 1, showed the probability as the estimator's class probability, and showed the educational disclaimer. At a narrow viewport the form stacks in one column. The temporary model file was removed after this check.

YAML parse succeeded for `ci.yml`, `cd.yml`, `config/schema.yaml`, `config/model.yaml`, and `docker-compose.yml`.

## Security improvements

The working tree no longer contains the upstream AWS account identifier, the former bucket name, or an AWS access-key prefix. A repository test fails if those identifiers return as contiguous strings. `.env.example` has placeholders only.

Git history was not rewritten. `git show b4ea345:README.md` still contains the AWS account identifier, and `b4ea345:us_visa/constants/__init__.py` still contains the former bucket name. Treat both as public. Rotate credentials that belonged to that account. Do not deploy this project back onto that account.

`pip-audit -r requirements.txt` on 1 December 2026:

- Before the bump: 24 findings in pymongo 4.10.1, Jinja2 3.1.4, python-multipart 0.0.17, certifi 2024.8.30, python-dotenv 1.0.1, and Starlette 0.41.3.
- After the bump: 7 findings, all in Starlette 0.41.3. The direct pins are now pymongo 4.18.3, Jinja2 3.1.6, python-multipart 0.0.31, certifi 2026.10.18, and python-dotenv 1.2.2.
- FastAPI 0.115.6 requires `starlette<0.42`, so the Starlette advisories are still present. CI leaves `pip-audit` as `continue-on-error` for that reason.

Dill loading is limited to the configured artifact. API errors do not include tracebacks or paths. Prediction logs omit wage and headcount.

## Deployment status

Validated locally:

- Application startup with uvicorn on `127.0.0.1:8765`.
- Health, readiness, model info, JSON prediction, and the HTML form.
- Workflow YAML syntax.

Not validated:

- Docker. `docker` is not installed on this machine. The image is built in CI and was not built here.
- `docker compose`. Same reason.
- AWS authentication, ECR push, and EC2 deployment. `cd.yml` is `workflow_dispatch` only and was not run. It expects `AWS_ROLE_ARN` and does not target the original owner's account.
- A full EasyVisa grid search. `config/model.yaml` still searches the original k-nearest-neighbors and random-forest grids. That run was not executed, so no full-dataset metric is reported.
- MongoDB against a live server. Tests mock the client. Compose can start MongoDB when Docker is available.

## Remaining limitations

- Python 3.11.0 raises `KeyError: ~TResult` while importing Evidently. `us_visa/compat.py` patches that alias only on 3.11.0. GitHub Actions uses `setup-python` 3.11, which is newer than 3.11.0 and should not need the patch.
- Starlette 0.41.3 advisories remain until FastAPI is upgraded.
- Education order is alphabetical. Wage units are mixed. The overlapping numeric transforms are unchanged.
- The displayed class for a given input can differ from the old form because the old form inverted the label. The integer encoding itself was not inverted.
- Reported test metrics will differ from the upstream notebook because the test set is no longer resampled.
- The clone is shallow (`git rev-parse --is-shallow-repository` is `true`).
- No production model artifact is committed.

## GitHub publishing instructions

Create an empty GitHub repository named `visa-intelligence-mlops-platform`. Do not initialize it with a README, license, or commit, because this directory already has history.

Review the diff, then commit on this branch. From the repository root in PowerShell:

```powershell
git add -A
git commit -m "Refactor EasyVisa MLOps project for portfolio publication."
git remote rename origin upstream
git remote add origin https://github.com/<your-account>/visa-intelligence-mlops-platform.git
git push -u origin refactor/visa-intelligence
```

Replace `<your-account>` with the GitHub account that should own the portfolio repository. Push the branch you want to publish. Do not push to `upstream`. Do not force-push. Do not rewrite history to erase the account identifier. If you want the commits that the shallow clone omitted, run `git fetch --unshallow upstream` before the push.

Suggested repository description:

An end-to-end machine learning and MLOps platform for historical US visa application classification, featuring automated data pipelines, model evaluation, drift monitoring, API-based inference, Docker containerization, and AWS CI/CD deployment.
