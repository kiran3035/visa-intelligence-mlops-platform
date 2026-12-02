"""Promote an accepted model to the local path and, when configured, to S3."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from us_visa.entity.artifact_entity import ModelEvaluationArtifact, ModelPusherArtifact
from us_visa.entity.config_entity import ModelPusherConfig
from us_visa.entity.model_resolver import reset_model_cache
from us_visa.exception import USvisaException
from us_visa.logger import logging


class ModelPusher:
    """Copy the accepted artifact to the stable local path and optionally to S3."""

    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ) -> None:
        self.model_evaluation_artifact = model_evaluation_artifact
        self.model_pusher_config = model_pusher_config

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """Promote the model. S3 is skipped when no bucket is configured."""
        try:
            if not self.model_evaluation_artifact.is_model_accepted:
                raise RuntimeError("Refusing to push a model that was not accepted.")

            source = Path(self.model_evaluation_artifact.trained_model_path)
            if not source.is_file():
                raise FileNotFoundError(f"Trained model is missing: {source}")

            destination = Path(self.model_pusher_config.local_model_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            reset_model_cache()
            logging.info("Promoted model to %s", destination)

            bucket_name = self.model_pusher_config.bucket_name
            if bucket_name:
                from us_visa.entity.s3_estimator import USvisaEstimator

                estimator = USvisaEstimator(
                    bucket_name=bucket_name,
                    model_path=self.model_pusher_config.s3_model_key_path,
                )
                estimator.save_model(from_file=str(destination), remove=False)
                logging.info(
                    "Uploaded model to s3://%s/%s",
                    bucket_name,
                    self.model_pusher_config.s3_model_key_path,
                )
            else:
                logging.info("MODEL_BUCKET_NAME is empty. Skipped the S3 upload.")
                bucket_name = "local"

            return ModelPusherArtifact(
                bucket_name=bucket_name,
                s3_model_path=self.model_pusher_config.s3_model_key_path,
                local_model_path=str(destination),
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
