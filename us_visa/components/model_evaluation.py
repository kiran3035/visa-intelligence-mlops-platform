"""Compare the newly trained model with the model already in production.

Both scores are F1 on the same engineered test frame. The field
``changed_accuracy`` keeps its original name and stores that F1 difference.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import pandas as pd

from us_visa.constants import model_bucket_name
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from us_visa.entity.config_entity import ModelEvaluationConfig
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import USvisaException
from us_visa.features import engineer_features
from us_visa.logger import logging
from us_visa.utils.main_utils import load_object
from us_visa.utils.metrics import classification_metrics, promotion_decision


@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    best_model_f1_score: float | None
    is_model_accepted: bool
    difference: float


class ModelEvaluation:
    """Score the candidate against the current production model, when one exists."""

    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> None:
        self.model_eval_config = model_eval_config
        self.data_ingestion_artifact = data_ingestion_artifact
        self.model_trainer_artifact = model_trainer_artifact

    def get_best_model(self) -> USvisaModel | None:
        """Load the production model from S3, or return None when S3 is not configured."""
        try:
            bucket_name = self.model_eval_config.bucket_name or model_bucket_name()
            if not bucket_name:
                logging.info("MODEL_BUCKET_NAME is empty. No production model to compare.")
                return None
            from us_visa.entity.s3_estimator import USvisaEstimator

            estimator = USvisaEstimator(
                bucket_name=bucket_name,
                model_path=self.model_eval_config.s3_model_key_path,
            )
            if not estimator.is_model_present(model_path=self.model_eval_config.s3_model_key_path):
                return None
            return estimator.load_model()
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def evaluate_model(self) -> EvaluateModelResponse:
        """Score both models on the engineered, unresampled test split."""
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            features, target = engineer_features(test_df)
            if target is None:
                raise RuntimeError("The test split is missing the target column.")

            trained_model = load_object(self.model_trainer_artifact.trained_model_file_path)
            if not isinstance(trained_model, USvisaModel):
                raise TypeError("The trained artifact is not a USvisaModel.")
            trained_predictions = trained_model.predict(features)
            trained_metrics = classification_metrics(target.to_numpy(), trained_predictions)
            trained_f1 = trained_metrics.f1_score

            production_model = self.get_best_model()
            production_f1: float | None = None
            if production_model is not None:
                production_predictions = production_model.predict(features)
                production_f1 = classification_metrics(
                    target.to_numpy(), production_predictions
                ).f1_score

            accepted, difference = promotion_decision(
                trained_f1=trained_f1,
                production_f1=production_f1,
                threshold=self.model_eval_config.changed_threshold_score,
            )
            result = EvaluateModelResponse(
                trained_model_f1_score=trained_f1,
                best_model_f1_score=production_f1,
                is_model_accepted=accepted,
                difference=difference,
            )
            logging.info("Model evaluation result: %s", result)
            return result
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """Return the promotion decision and the paths needed by the pusher."""
        try:
            response = self.evaluate_model()
            return ModelEvaluationArtifact(
                is_model_accepted=response.is_model_accepted,
                changed_accuracy=response.difference,
                s3_model_path=self.model_eval_config.s3_model_key_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
                trained_model_f1_score=response.trained_model_f1_score,
                production_model_f1_score=response.best_model_f1_score,
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
