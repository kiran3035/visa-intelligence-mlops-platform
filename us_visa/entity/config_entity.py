"""Pipeline configuration objects.

Paths are created by the ``build_*`` functions so a test can point every stage
at a temporary directory. Nothing here opens a network connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from us_visa.constants import (
    DATA_INGESTION_DIR_NAME,
    DATA_INGESTION_FEATURE_STORE_DIR,
    DATA_INGESTION_INGESTED_DIR,
    DATA_TRANSFORMATION_DIR_NAME,
    DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,
    DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR,
    DATA_VALIDATION_DIR_NAME,
    DATA_VALIDATION_DRIFT_REPORT_DIR,
    DATA_VALIDATION_DRIFT_REPORT_FILE_NAME,
    FILE_NAME,
    MODEL_FILE_NAME,
    MODEL_TRAINER_DIR_NAME,
    MODEL_TRAINER_TRAINED_MODEL_DIR,
    PIPELINE_NAME,
    PREPROCESSING_OBJECT_FILE_NAME,
    PROJECT_ROOT,
    TEST_FILE_NAME,
    TRAIN_FILE_NAME,
    collection_name,
    model_acceptance_threshold,
    model_bucket_name,
    model_config_file_path,
    model_expected_score,
    model_object_key,
    train_test_split_ratio,
)


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = PIPELINE_NAME
    artifact_dir: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")
        if not self.artifact_dir:
            self.artifact_dir = str(PROJECT_ROOT / "artifact" / self.timestamp)


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str
    feature_store_file_path: str
    training_file_path: str
    testing_file_path: str
    train_test_split_ratio: float
    collection_name: str


@dataclass
class DataValidationConfig:
    data_validation_dir: str
    drift_report_file_path: str
    validation_report_file_path: str


@dataclass
class DataTransformationConfig:
    data_transformation_dir: str
    transformed_train_file_path: str
    transformed_test_file_path: str
    transformed_object_file_path: str


@dataclass
class ModelTrainerConfig:
    model_trainer_dir: str
    trained_model_file_path: str
    expected_accuracy: float
    model_config_file_path: str
    metadata_file_path: str


@dataclass
class ModelEvaluationConfig:
    changed_threshold_score: float
    bucket_name: str
    s3_model_key_path: str


@dataclass
class ModelPusherConfig:
    bucket_name: str
    s3_model_key_path: str
    local_model_path: str


@dataclass
class USvisaPredictorConfig:
    model_file_path: str
    model_bucket_name: str


def build_data_ingestion_config(
    pipeline: TrainingPipelineConfig | None = None,
) -> DataIngestionConfig:
    pipeline = pipeline or TrainingPipelineConfig()
    root = Path(pipeline.artifact_dir) / DATA_INGESTION_DIR_NAME
    return DataIngestionConfig(
        data_ingestion_dir=str(root),
        feature_store_file_path=str(root / DATA_INGESTION_FEATURE_STORE_DIR / FILE_NAME),
        training_file_path=str(root / DATA_INGESTION_INGESTED_DIR / TRAIN_FILE_NAME),
        testing_file_path=str(root / DATA_INGESTION_INGESTED_DIR / TEST_FILE_NAME),
        train_test_split_ratio=train_test_split_ratio(),
        collection_name=collection_name(),
    )


def build_data_validation_config(
    pipeline: TrainingPipelineConfig | None = None,
) -> DataValidationConfig:
    pipeline = pipeline or TrainingPipelineConfig()
    root = Path(pipeline.artifact_dir) / DATA_VALIDATION_DIR_NAME
    report_dir = root / DATA_VALIDATION_DRIFT_REPORT_DIR
    return DataValidationConfig(
        data_validation_dir=str(root),
        drift_report_file_path=str(report_dir / DATA_VALIDATION_DRIFT_REPORT_FILE_NAME),
        validation_report_file_path=str(report_dir / "validation_report.yaml"),
    )


def build_data_transformation_config(
    pipeline: TrainingPipelineConfig | None = None,
) -> DataTransformationConfig:
    pipeline = pipeline or TrainingPipelineConfig()
    root = Path(pipeline.artifact_dir) / DATA_TRANSFORMATION_DIR_NAME
    data_dir = root / DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR
    return DataTransformationConfig(
        data_transformation_dir=str(root),
        transformed_train_file_path=str(data_dir / TRAIN_FILE_NAME.replace("csv", "npy")),
        transformed_test_file_path=str(data_dir / TEST_FILE_NAME.replace("csv", "npy")),
        transformed_object_file_path=str(
            root / DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR / PREPROCESSING_OBJECT_FILE_NAME
        ),
    )


def build_model_trainer_config(
    pipeline: TrainingPipelineConfig | None = None,
    model_config_path: str | None = None,
) -> ModelTrainerConfig:
    pipeline = pipeline or TrainingPipelineConfig()
    root = Path(pipeline.artifact_dir) / MODEL_TRAINER_DIR_NAME
    model_path = root / MODEL_TRAINER_TRAINED_MODEL_DIR / MODEL_FILE_NAME
    return ModelTrainerConfig(
        model_trainer_dir=str(root),
        trained_model_file_path=str(model_path),
        expected_accuracy=model_expected_score(),
        model_config_file_path=model_config_path or model_config_file_path(),
        metadata_file_path=str(model_path.with_name("training_metadata.yaml")),
    )


def build_model_evaluation_config() -> ModelEvaluationConfig:
    return ModelEvaluationConfig(
        changed_threshold_score=model_acceptance_threshold(),
        bucket_name=model_bucket_name(),
        s3_model_key_path=model_object_key(),
    )


def build_model_pusher_config() -> ModelPusherConfig:
    from us_visa.constants import local_model_path

    return ModelPusherConfig(
        bucket_name=model_bucket_name(),
        s3_model_key_path=model_object_key(),
        local_model_path=str(local_model_path()),
    )


def build_predictor_config() -> USvisaPredictorConfig:
    return USvisaPredictorConfig(
        model_file_path=model_object_key(),
        model_bucket_name=model_bucket_name(),
    )
