"""Runtime configuration.

Values are read when a function is called so tests and deployment environments
can change them without reimporting the package. Defaults match the original
project: database ``US_VISA``, collection ``visa_data``, and an 80/20 split.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

PIPELINE_NAME: str = "usvisa"
ARTIFACT_DIR: str = "artifact"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"
FILE_NAME: str = "usvisa.csv"
MODEL_FILE_NAME: str = "model.pkl"
TARGET_COLUMN: str = "case_status"
PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"

MONGODB_URL_KEY: str = "MONGODB_URL"
AWS_ACCESS_KEY_ID_ENV_KEY: str = "AWS_ACCESS_KEY_ID"
AWS_SECRET_ACCESS_KEY_ENV_KEY: str = "AWS_SECRET_ACCESS_KEY"

DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.2

DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_DRIFT_REPORT_DIR: str = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME: str = "report.yaml"

DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.6
MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE: float = 0.02
MODEL_PUSHER_S3_KEY: str = "model-registry"

SCHEMA_FILE_PATH: str = str(PROJECT_ROOT / "config" / "schema.yaml")
MODEL_CONFIG_FILE_PATH: str = str(PROJECT_ROOT / "config" / "model.yaml")

MODEL_INPUT_FEATURES: tuple[str, ...] = (
    "continent",
    "education_of_employee",
    "has_job_experience",
    "requires_job_training",
    "no_of_employees",
    "region_of_employment",
    "prevailing_wage",
    "unit_of_wage",
    "full_time_position",
    "company_age",
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def database_name() -> str:
    """MongoDB database name. Original default: ``US_VISA``."""
    return _env("DATABASE_NAME", "US_VISA") or "US_VISA"


def collection_name() -> str:
    """MongoDB collection name. Original default: ``visa_data``."""
    return _env("COLLECTION_NAME", "visa_data") or "visa_data"


def mongodb_url() -> str | None:
    return _env(MONGODB_URL_KEY)


def data_source() -> str:
    """``mongodb`` (default) or ``csv`` for a local EasyVisa export."""
    return (_env("DATA_SOURCE", "mongodb") or "mongodb").lower()


def dataset_path() -> Path:
    configured = _env("DATASET_PATH")
    if configured:
        return Path(configured)
    return PROJECT_ROOT / "notebooks" / "Visadataset.csv"


def random_state() -> int:
    return int(_env("RANDOM_STATE", "42") or "42")


def reference_year() -> int:
    """Calendar year used to derive ``company_age`` during training.

    The original code used ``date.today().year``. ``REFERENCE_YEAR`` pins a
    run when reproducibility matters. Inference from the form supplies
    ``company_age`` directly.
    """
    configured = _env("REFERENCE_YEAR")
    if configured:
        return int(configured)
    return date.today().year


def model_bucket_name() -> str:
    """S3 bucket for the model registry. Empty disables cloud I/O."""
    return _env("MODEL_BUCKET_NAME", "") or ""


def model_object_key() -> str:
    return _env("MODEL_S3_KEY", MODEL_FILE_NAME) or MODEL_FILE_NAME


def aws_region() -> str:
    return _env("AWS_REGION", _env("AWS_DEFAULT_REGION", "us-east-1")) or "us-east-1"


def local_model_path() -> Path:
    configured = _env("LOCAL_MODEL_PATH")
    if configured:
        return Path(configured)
    return PROJECT_ROOT / ARTIFACT_DIR / "production" / MODEL_FILE_NAME


def app_host() -> str:
    return _env("APP_HOST", "0.0.0.0") or "0.0.0.0"


def app_port() -> int:
    return int(_env("APP_PORT", "8080") or "8080")


def log_level() -> str:
    return (_env("LOG_LEVEL", "INFO") or "INFO").upper()


def model_expected_score() -> float:
    raw = _env("MODEL_EXPECTED_SCORE", str(MODEL_TRAINER_EXPECTED_SCORE))
    return float(raw or MODEL_TRAINER_EXPECTED_SCORE)


def model_acceptance_threshold() -> float:
    raw = _env(
        "MODEL_ACCEPTANCE_THRESHOLD",
        str(MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE),
    )
    return float(raw or MODEL_EVALUATION_CHANGED_THRESHOLD_SCORE)


def fail_on_data_drift() -> bool:
    return (_env("FAIL_ON_DATA_DRIFT", "false") or "false").lower() in {
        "1",
        "true",
        "yes",
    }


def training_api_token() -> str | None:
    return _env("TRAINING_API_TOKEN")


def cors_origins() -> list[str]:
    raw = _env("CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080")
    return [item.strip() for item in (raw or "").split(",") if item.strip()]


def mongo_timeout_ms() -> int:
    return int(_env("MONGO_TIMEOUT_MS", "5000") or "5000")


def mongo_retry_attempts() -> int:
    return int(_env("MONGO_RETRY_ATTEMPTS", "3") or "3")


def mongo_retry_delay_seconds() -> float:
    return float(_env("MONGO_RETRY_DELAY_SECONDS", "1") or "1")


def schema_file_path() -> str:
    return _env("SCHEMA_FILE_PATH", SCHEMA_FILE_PATH) or SCHEMA_FILE_PATH


def model_config_file_path() -> str:
    return _env("MODEL_CONFIG_FILE_PATH", MODEL_CONFIG_FILE_PATH) or MODEL_CONFIG_FILE_PATH


def train_test_split_ratio() -> float:
    raw = _env("TRAIN_TEST_SPLIT_RATIO", str(DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO))
    return float(raw or DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO)


# Names kept so older imports continue to resolve. Prefer the functions above.
DATABASE_NAME = "US_VISA"
COLLECTION_NAME = "visa_data"
APP_HOST = "0.0.0.0"
APP_PORT = 8080
REGION_NAME = "us-east-1"
CURRENT_YEAR = date.today().year
