"""Load and store the production model in S3."""

from __future__ import annotations

import sys

from pandas import DataFrame

from us_visa.cloud_storage.aws_storage import SimpleStorageService
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import USvisaException


class USvisaEstimator:
    """Save, load, and score the model stored at one S3 key."""

    def __init__(self, bucket_name: str, model_path: str) -> None:
        self.bucket_name = bucket_name
        self.model_path = model_path
        self.s3 = SimpleStorageService()
        self.loaded_model: USvisaModel | None = None

    def is_model_present(self, model_path: str) -> bool:
        return self.s3.s3_key_path_available(bucket_name=self.bucket_name, s3_key=model_path)

    def load_model(self) -> USvisaModel:
        model = self.s3.load_model(self.model_path, bucket_name=self.bucket_name)
        if not isinstance(model, USvisaModel):
            raise USvisaException(
                f"Object s3://{self.bucket_name}/{self.model_path} is not a USvisaModel.",
                sys,
            )
        return model

    def save_model(self, from_file: str, remove: bool = False) -> None:
        try:
            self.s3.upload_file(
                from_filename=from_file,
                to_filename=self.model_path,
                bucket_name=self.bucket_name,
                remove=remove,
            )
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def predict(self, dataframe: DataFrame):
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()
            return self.loaded_model.predict(dataframe=dataframe)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
