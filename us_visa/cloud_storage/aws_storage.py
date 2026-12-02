"""S3 helpers for the model registry.

Model bytes are read with dill, the same library that writes the artifact.
Callers must pass a bucket they configured. This module does not choose one.
"""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path
from typing import Any

import dill
from botocore.exceptions import ClientError
from pandas import DataFrame, read_csv

from us_visa.configuration.aws_connection import S3Client
from us_visa.exception import USvisaException
from us_visa.logger import logging


class SimpleStorageService:
    """Upload, download, and inspect objects in one S3 bucket at a time."""

    def __init__(self) -> None:
        s3_client = S3Client()
        self.s3_resource = s3_client.s3_resource
        self.s3_client = s3_client.s3_client

    def s3_key_path_available(self, bucket_name: str, s3_key: str) -> bool:
        try:
            bucket = self.get_bucket(bucket_name)
            matches = list(bucket.objects.filter(Prefix=s3_key))
            return len(matches) > 0
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    @staticmethod
    def read_object(
        object_name: object,
        decode: bool = True,
        make_readable: bool = False,
    ) -> StringIO | str | bytes:
        """Read an S3 object body."""
        try:
            body = object_name.get()["Body"].read()  # type: ignore[attr-defined]
            if not decode:
                return body
            text = body.decode()
            return StringIO(text) if make_readable else text
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def get_bucket(self, bucket_name: str) -> Any:
        try:
            return self.s3_resource.Bucket(bucket_name)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def get_file_object(self, filename: str, bucket_name: str) -> Any:
        """Return the single object stored at ``filename``."""
        try:
            bucket = self.get_bucket(bucket_name)
            matches = list(bucket.objects.filter(Prefix=filename))
            exact = [item for item in matches if item.key == filename]
            if len(exact) != 1:
                raise FileNotFoundError(
                    f"Expected one object at s3://{bucket_name}/{filename}, found {len(exact)}."
                )
            return exact[0]
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def load_model(self, model_name: str, bucket_name: str, model_dir: str | None = None) -> object:
        """Download and deserialize a model artifact."""
        try:
            key = model_name if model_dir is None else f"{model_dir}/{model_name}"
            file_object = self.get_file_object(key, bucket_name)
            payload = self.read_object(file_object, decode=False)
            if not isinstance(payload, bytes | bytearray):
                raise TypeError("Model object body was not bytes.")
            return dill.loads(payload)  # noqa: S301 - artifact from the configured bucket
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def create_folder(self, folder_name: str, bucket_name: str) -> None:
        """Create a zero-byte key so the prefix is visible. No-op if it exists."""
        try:
            self.s3_client.head_object(Bucket=bucket_name, Key=folder_name)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                self.s3_client.put_object(Bucket=bucket_name, Key=f"{folder_name}/")
                return
            raise USvisaException(exc, sys) from exc

    def upload_file(
        self,
        from_filename: str,
        to_filename: str,
        bucket_name: str,
        remove: bool = True,
    ) -> None:
        """Upload a local file. ``remove`` deletes the local file after a successful upload."""
        try:
            logging.info("Uploading %s to s3://%s/%s", from_filename, bucket_name, to_filename)
            self.s3_client.upload_file(from_filename, bucket_name, to_filename)
            if remove:
                Path(from_filename).unlink(missing_ok=True)
                logging.info("Removed local file after upload")
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def upload_df_as_csv(
        self,
        data_frame: DataFrame,
        local_filename: str,
        bucket_filename: str,
        bucket_name: str,
    ) -> None:
        try:
            Path(local_filename).parent.mkdir(parents=True, exist_ok=True)
            data_frame.to_csv(local_filename, index=False, header=True)
            self.upload_file(local_filename, bucket_filename, bucket_name)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def get_df_from_object(self, object_: object) -> DataFrame:
        try:
            content = self.read_object(object_, make_readable=True)
            return read_csv(content, na_values="na")
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def read_csv(self, filename: str, bucket_name: str) -> DataFrame:
        try:
            csv_object = self.get_file_object(filename, bucket_name)
            return self.get_df_from_object(csv_object)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
