"""Artifacts passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DataIngestionArtifact:
    trained_file_path: str
    test_file_path: str
    feature_store_file_path: str = ""
    record_count: int = 0
    dataset_sha256: str = ""


@dataclass
class DataValidationArtifact:
    validation_status: bool
    message: str
    drift_report_file_path: str
    validation_report_file_path: str = ""


@dataclass
class DataTransformationArtifact:
    transformed_object_file_path: str
    transformed_train_file_path: str
    transformed_test_file_path: str
    train_rows_before_resample: int = 0
    train_rows_after_resample: int = 0
    test_rows: int = 0


@dataclass
class ClassificationMetricArtifact:
    f1_score: float
    precision_score: float
    recall_score: float
    accuracy_score: float = 0.0
    roc_auc: float | None = None
    confusion_matrix: list[list[int]] = field(default_factory=list)


@dataclass
class ModelTrainerArtifact:
    trained_model_file_path: str
    metric_artifact: ClassificationMetricArtifact
    model_name: str = ""
    cross_validated_accuracy: float = 0.0
    metadata_file_path: str = ""


@dataclass
class ModelEvaluationArtifact:
    is_model_accepted: bool
    changed_accuracy: float
    s3_model_path: str
    trained_model_path: str
    trained_model_f1_score: float = 0.0
    production_model_f1_score: float | None = None


@dataclass
class ModelPusherArtifact:
    bucket_name: str
    s3_model_path: str
    local_model_path: str = ""
