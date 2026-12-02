"""Select a candidate model and save it with the fitted preprocessor."""

from __future__ import annotations

import sys

import numpy as np

from us_visa.constants import random_state, reference_year
from us_visa.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from us_visa.entity.config_entity import ModelTrainerConfig
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import (
    load_numpy_array_data,
    load_object,
    save_object,
    write_yaml_file,
)
from us_visa.utils.metrics import classification_metrics
from us_visa.utils.model_factory import BestModelDetail, ModelFactory


class ModelTrainer:
    """Train the configured candidates and persist the accepted estimator."""

    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ) -> None:
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config

    def get_model_object_and_report(
        self, train: np.ndarray, test: np.ndarray
    ) -> tuple[BestModelDetail, ClassificationMetricArtifact]:
        """Search the configured candidates and score the selected model on the test matrix."""
        try:
            logging.info("Searching configured candidate models")
            model_factory = ModelFactory(
                model_config_path=self.model_trainer_config.model_config_file_path
            )
            x_train, y_train = train[:, :-1], train[:, -1]
            x_test, y_test = test[:, :-1], test[:, -1]
            best_model_detail = model_factory.get_best_model(
                X=x_train,
                y=y_train,
                base_accuracy=self.model_trainer_config.expected_accuracy,
            )
            y_pred = best_model_detail.best_model.predict(x_test)
            y_proba = None
            if hasattr(best_model_detail.best_model, "predict_proba"):
                y_proba = best_model_detail.best_model.predict_proba(x_test)
            metric_artifact = classification_metrics(y_test, y_pred, y_proba)
            return best_model_detail, metric_artifact
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        """Fit, gate on cross-validated accuracy, and save the bundled model."""
        try:
            train_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_train_file_path
            )
            test_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_test_file_path
            )
            best_model_detail, metric_artifact = self.get_model_object_and_report(
                train=train_arr, test=test_arr
            )
            if best_model_detail.best_score < self.model_trainer_config.expected_accuracy:
                raise RuntimeError(
                    "No best model found with score more than base score "
                    f"{self.model_trainer_config.expected_accuracy}."
                )

            preprocessing_obj = load_object(
                file_path=self.data_transformation_artifact.transformed_object_file_path
            )
            usvisa_model = USvisaModel(
                preprocessing_object=preprocessing_obj,
                trained_model_object=best_model_detail.best_model,
            )
            save_object(self.model_trainer_config.trained_model_file_path, usvisa_model)
            metadata = {
                "model_name": best_model_detail.best_model_name,
                "best_params": best_model_detail.best_params,
                "cross_validated_accuracy": best_model_detail.best_score,
                "expected_accuracy": self.model_trainer_config.expected_accuracy,
                "random_state": random_state(),
                "reference_year": reference_year(),
                "test_metrics": {
                    "accuracy": metric_artifact.accuracy_score,
                    "precision": metric_artifact.precision_score,
                    "recall": metric_artifact.recall_score,
                    "f1": metric_artifact.f1_score,
                    "roc_auc": metric_artifact.roc_auc,
                    "confusion_matrix": metric_artifact.confusion_matrix,
                },
                "positive_class": {"value": 1, "label": "Denied"},
                "train_rows_before_resample": self.data_transformation_artifact.train_rows_before_resample,
                "train_rows_after_resample": self.data_transformation_artifact.train_rows_after_resample,
                "test_rows": self.data_transformation_artifact.test_rows,
                "resampling": "SMOTEENN on the training matrix only",
            }
            write_yaml_file(
                file_path=self.model_trainer_config.metadata_file_path,
                content=metadata,
                replace=True,
            )
            return ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
                model_name=best_model_detail.best_model_name,
                cross_validated_accuracy=best_model_detail.best_score,
                metadata_file_path=self.model_trainer_config.metadata_file_path,
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
