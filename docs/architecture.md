# Architecture

Visa Intelligence classifies a historical EasyVisa petition as `Certified` or `Denied`. The package name remains `us_visa`. Training and inference are separate processes that share one feature function and one saved artifact.

## Components

| Module | Responsibility |
| --- | --- |
| `us_visa.components.data_ingestion` | Read MongoDB, or a CSV when `DATA_SOURCE=csv`, and write a seeded stratified split. |
| `us_visa.components.data_validation` | Check the schema, duplicates, missing values, and unknown categories. Write an Evidently drift report. |
| `us_visa.components.data_transformation` | Derive `company_age`, fit the column transformer on training rows, and resample those rows with `SMOTEENN`. |
| `us_visa.components.model_trainer` | Grid-search the estimators in `config/model.yaml` and save the preprocessor with the selected estimator. |
| `us_visa.components.model_evaluation` | Score the new model and the production model on the same unresampled test frame. |
| `us_visa.components.model_pusher` | Copy an accepted model to `LOCAL_MODEL_PATH` and upload it when `MODEL_BUCKET_NAME` is set. |
| `app.py` | Serve the form and the JSON API. It does not train unless a training token is configured. |

`us_visa.features.engineer_features` is the only place that derives `company_age` and encodes `case_status`. Training, evaluation, and prediction all call it.

## Model artifact

The saved object is `USvisaModel`. It holds the fitted `ColumnTransformer` and the fitted estimator. `dill` writes and reads that object. S3, when used, stores the same bytes. The API prefers the local file and does not open S3 when that file exists.

Class ids are fixed:

| Label | Class id |
| --- | --- |
| Certified | 0 |
| Denied | 1 |

Denied is the positive class for precision, recall, F1, and ROC-AUC.

## Promotion

The trainer rejects a run whose best cross-validated accuracy is below `MODEL_EXPECTED_SCORE` (default 0.6). Evaluation then applies `MODEL_ACCEPTANCE_THRESHOLD` (default 0.02):

- No production model: the trained model may be promoted.
- A production model exists: promote only when test F1 improves by at least the threshold.

Drift is written to the validation report. It blocks training only when `FAIL_ON_DATA_DRIFT=true`.

## Runtime views

```mermaid
flowchart LR
  subgraph train [Training process]
    Mongo[(MongoDB or CSV)] --> Ingest[Data ingestion]
    Ingest --> Validate[Schema and Evidently drift]
    Validate --> Transform[Preprocessor and SMOTEENN]
    Transform --> Train[Grid search]
    Train --> Evaluate[F1 comparison]
    Evaluate --> Local[Local model file]
    Evaluate --> S3[(S3 when configured)]
  end

  subgraph serve [API process]
    Form[HTML form] --> API[FastAPI]
    Client[JSON client] --> API
    API --> Resolver[Model resolver]
    Resolver --> Local
    Resolver --> S3
  end
```

The original stage diagrams in `flowcharts/` are kept as the upstream pictures of ingestion, validation, transformation, training, evaluation, and the model push.
