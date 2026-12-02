# Refactoring plan

Baseline recorded before implementation, from the upstream snapshot
`b4ea345e26354899f334622f8bc7c517b661c6fb` (Bappy Ahmed, 16 September 2024).

This repository was cloned from
[entbappy/MLOPs-Production-Ready-Machine-Learning-Project](https://github.com/entbappy/MLOPs-Production-Ready-Machine-Learning-Project)
because the local workspace was empty. The business problem is unchanged:
classify historical US employment-visa petition outcomes (`case_status`:
Certified or Denied) from the public EasyVisa table.

## What the original system does

1. `DataIngestion` exports the MongoDB collection `visa_data` in database `US_VISA` and writes an 80/20 train-test split.
2. `DataValidation` checks column count and column presence, then runs Evidently `0.2.8` `DataDriftProfileSection`. Drift is reported and does not, by itself, stop training.
3. `DataTransformation` builds `company_age` as the current calendar year minus `yr_of_estab`, drops `case_id` and `yr_of_estab`, encodes categoricals, power-transforms and scales numeric columns, then applies `SMOTEENN` to both the training and test matrices.
4. `ModelTrainer` uses `neuro_mf` plus `config/model.yaml` to grid-search `KNeighborsClassifier` and `RandomForestClassifier`. The acceptance gate is cross-validated accuracy of 0.6. The saved object is an `USvisaModel` (preprocessor plus estimator) serialized with `dill`.
5. `ModelEvaluation` compares the new model's F1 score with an S3 model. The configured 0.02 change threshold is never read.
6. `ModelPusher` uploads the accepted model to a bucket name that was hardcoded in source.
7. FastAPI serves a Jinja form, a public `GET /train` route, and a form `POST /` prediction.

Target encoding in `TargetValueMapping` and in the experimentation notebook is `Certified = 0`, `Denied = 1`.

## Baseline defects that change the implementation

These are defects, not cosmetic edits. Each one has a technical reason.

| Area | Finding | Decision |
| --- | --- | --- |
| Prediction display | `app.py` treats class `1` as "Visa-approved". Class `1` is Denied. | Show Certified for `0` and Denied for `1`. |
| Evaluation leakage | `SMOTEENN` is fit again on the test matrix, so reported F1/accuracy describe a resampled test set. The upstream notebook's closing accuracy claim comes from that procedure. | Resample training rows only. Score the untouched test split. Do not republish the notebook figure. |
| Incomparable promotion | The trainer F1 is computed on resampled arrays. The production F1 is computed by running the raw test frame through the saved pipeline. | Score the saved model and the production model on the same engineered test frame. |
| Unused promotion threshold | `MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE` is defined as `0.02` and ignored. | Require at least that F1 improvement before replacing a production model. The first model, when none is deployed, can still be promoted after the trainer gate. |
| Identifier drift | Drift includes `case_id`, which is unique per row, so the drift flag is not meaningful. | Drop `case_id` from the drift frame only. |
| Split reproducibility | `train_test_split` has no seed and is not stratified. | Seed `42` and stratify on `case_status`. |
| Serving crash on new categories | Encoders use default `handle_unknown`, which raises at prediction time. | `OneHotEncoder(handle_unknown="ignore")` and `OrdinalEncoder(handle_unknown="use_encoded_value")`. Known categories keep the same codes. |
| Serialization mismatch | Local save uses `dill`. S3 load uses `pickle.loads`. | Load with `dill` from configured artifact locations only. |
| Hardcoded cloud target | A fixed production bucket, region `us-east-1`, and an AWS account ID in `README.md`. | Environment variables. Empty bucket means "do not call S3". |
| Public training route | `GET /train` runs the full pipeline with no authentication and returns the exception text. | Disabled unless `TRAINING_API_TOKEN` is set. CLI training remains the supported path. |
| Form constraints | Employee, wage, and company-age widgets exclude a large part of the real EasyVisa range. | Validate against the observed feature semantics. |
| Dependency stack | Unpinned requirements, Python 3.8 image, Evidently `0.2.8` profile API, `from_root`, and `neuro_mf`. | Python 3.11. Evidently `0.4.40` Report API. An internal model factory that reads the same YAML schema. |
| Tests and CI | No tests. The only workflow deploys on every push to `main` with long-lived AWS keys and a self-hosted runner. | Pytest, Ruff, a credential-free CI workflow, and a manually dispatched deployment workflow. |
| Logging | A new log file is created at import through `from_root`, and the log directory is created relative to the working directory. | Project-root rotating log, configurable level. |

## Preserved on purpose

- Dataset, target, and the Certified/Denied meaning.
- MongoDB database and collection defaults (`US_VISA`, `visa_data`).
- Ingestion, validation, transformation, training, evaluation, push, and prediction stages.
- Candidate algorithms and the small grid in `config/model.yaml`.
- ColumnTransformer design, including power-transforming `no_of_employees` and `company_age` and also standard-scaling those columns. That overlap is inherited and documented, not silently "cleaned up", because it changes the feature space.
- Alphabetical ordinal codes for education. The original encoder infers sorted categories, which are not a true education ranking. Changing the order would change every model trained from this code, so the behavior is documented as a limitation instead of being quietly replaced.
- Wage values are not converted across Hour, Week, Month, and Year. Normalizing them would change the feature and is left as a documented limitation.
- Negative `no_of_employees` rows (33 in the source file) stay in training. The prediction form rejects new negative counts.
- Drift detection still reports and, by default, does not block training.
- MIT license and the original copyright notice.

## Implementation sequence

1. Configuration, logging, exceptions, and feature engineering shared by training and inference.
2. Pipeline components, local model promotion, and S3 as an explicit option.
3. API, form, and interface.
4. Dependencies, tests, Docker, and workflows.
5. Documentation, security scan of the working tree, and an executed test run.

No metric in the documentation is copied from the upstream notebook. Metrics appear only after a command in this workspace produces them.
