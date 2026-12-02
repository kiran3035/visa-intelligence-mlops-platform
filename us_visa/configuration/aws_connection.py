"""AWS session used by the model registry.

Explicit keys are used when both are present. Otherwise boto3 uses the default
credential chain (environment, shared file, or an instance role). A bucket
name is still required before any object operation; this module does not
embed an account or a bucket.
"""

from __future__ import annotations

import sys

import boto3

from us_visa.constants import (
    AWS_ACCESS_KEY_ID_ENV_KEY,
    AWS_SECRET_ACCESS_KEY_ENV_KEY,
    aws_region,
)
from us_visa.exception import USvisaException


class S3Client:
    """boto3 S3 client and resource for one region."""

    def __init__(self, region_name: str | None = None) -> None:
        try:
            import os

            region = region_name or aws_region()
            access_key = os.getenv(AWS_ACCESS_KEY_ID_ENV_KEY)
            secret_key = os.getenv(AWS_SECRET_ACCESS_KEY_ENV_KEY)
            kwargs: dict[str, str] = {"region_name": region}
            if access_key and secret_key:
                kwargs["aws_access_key_id"] = access_key
                kwargs["aws_secret_access_key"] = secret_key
            self.s3_resource = boto3.resource("s3", **kwargs)
            self.s3_client = boto3.client("s3", **kwargs)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc
