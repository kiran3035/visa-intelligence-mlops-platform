"""Ordered training pipeline and the summary written after each run."""

from __future__ import annotations

import sys
from typing import Any

from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_transformation import DataTransformation
from us_visa.components.data_validation import DataValidation
from us_visa.components.model_evaluation import ModelEvaluation
from us_visa.components.model_pusher import ModelPusher
from us_visa.components.model_trainer import ModelTrainer
from us_visa.constants import PROJECT_ROOT
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
    ModelEvaluationArtifact,
    ModelPusherArtifact,
    ModelTrainerArtifact,
)
from us_visa.entity.config_entity import (
    TrainingPipelineConfig,
    build_data_ingestion_config,
    build_data_transformation_config,
    build_data_validation_config,
    build_model_evaluation_config,
    build_model_pusher_config,
    build_model_trainer_config,
)
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import write_yaml_file


class TrainPipeline:
    """Run ingestion, validation, transformation, training, evaluation, and promotion."""

    def __init__(
        self,
        artifact_dir: str | None = None,
        model_config_file_path: str | None = None,
    ) -> None:
        pipeline = TrainingPipelineConfig(artifact_dir=artifact_dir or "")
        self.pipeline_config = pipeline
        self.data_ingestion_config = build_data_ingestion_config(pipeline)
        self.data_validation_config = build_data_validation_config(pipeline)
        self.data_transformation_config = build_data_transformation_config(pipeline)
        self.model_trainer_config = build_model_trainer_config(pipeline, model_config_file_path)
        self.model_evaluation_config = build_model_evaluation_config()
        self.model_pusher_config = build_model_pusher_config()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logging.info("Starting data ingestion")
            return DataIngestion(self.data_ingestion_config).initiate_data_ingestion()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            logging.info("Starting data validation")
            return DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=self.data_validation_config,
            ).initiate_data_validation()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def start_data_transformation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_artifact: DataValidationArtifact,
    ) -> DataTransformationArtifact:
        try:
            return DataTransformation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_transformation_config=self.data_transformation_config,
                data_validation_artifact=data_validation_artifact,
            ).initiate_data_transformation()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            return ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=self.model_trainer_config,
            ).initiate_model_trainer()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def start_model_evaluation(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> ModelEvaluationArtifact:
        try:
            return ModelEvaluation(
                model_eval_config=self.model_evaluation_config,
                data_ingestion_artifact=data_ingestion_artifact,
                model_trainer_artifact=model_trainer_artifact,
            ).initiate_model_evaluation()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def start_model_pusher(
        self, model_evaluation_artifact: ModelEvaluationArtifact
    ) -> ModelPusherArtifact:
        try:
            return ModelPusher(
                model_evaluation_artifact=model_evaluation_artifact,
                model_pusher_config=self.model_pusher_config,
            ).initiate_model_pusher()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def run_pipeline(self) -> dict[str, Any]:
        """Execute every stage and write ``artifact/latest_pipeline_summary.yaml``."""
        try:
            data_ingestion_artifact = self.start_data_ingestion()
            data_validation_artifact = self.start_data_validation(data_ingestion_artifact)
            data_transformation_artifact = self.start_data_transformation(
                data_ingestion_artifact, data_validation_artifact
            )
            model_trainer_artifact = self.start_model_trainer(data_transformation_artifact)
            model_evaluation_artifact = self.start_model_evaluation(
                data_ingestion_artifact, model_trainer_artifact
            )
            pusher_artifact = None
            if model_evaluation_artifact.is_model_accepted:
                pusher_artifact = self.start_model_pusher(model_evaluation_artifact)
            else:
                logging.info("Model was not accepted. The production artifact was left unchanged.")

            summary: dict[str, Any] = {
                "artifact_dir": self.pipeline_config.artifact_dir,
                "record_count": data_ingestion_artifact.record_count,
                "dataset_sha256": data_ingestion_artifact.dataset_sha256,
                "validation_status": data_validation_artifact.validation_status,
                "validation_message": data_validation_artifact.message,
                "model_name": model_trainer_artifact.model_name,
                "cross_validated_accuracy": model_trainer_artifact.cross_validated_accuracy,
                "test_f1": model_evaluation_artifact.trained_model_f1_score,
                "production_f1": model_evaluation_artifact.production_model_f1_score,
                "f1_difference": model_evaluation_artifact.changed_accuracy,
                "model_accepted": model_evaluation_artifact.is_model_accepted,
                "promoted_local_path": None if pusher_artifact is None else pusher_artifact.local_model_path,
                "promoted_bucket": None if pusher_artifact is None else pusher_artifact.bucket_name,
                "metadata_file": model_trainer_artifact.metadata_file_path,
            }
            write_yaml_file(
                str(PROJECT_ROOT / "artifact" / "latest_pipeline_summary.yaml"),
                summary,
                replace=True,
            )
            logging.info("Pipeline summary: %s", summary)
            return summary
        except Exception as exc:
            failure = {"error": str(exc)}
            try:
                write_yaml_file(
                    str(PROJECT_ROOT / "artifact" / "latest_failure.yaml"),
                    failure,
                    replace=True,
                )
            except Exception:
                logging.exception("Could not write the failure report")
            raise USvisaException(exc, sys) from exc
