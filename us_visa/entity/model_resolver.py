"""Resolve the model used for inference.

A local artifact is preferred so the API can run without AWS. S3 is used only
when a bucket is configured and no local artifact is present.
"""

from __future__ import annotations

import sys
from pathlib import Path

from us_visa.constants import local_model_path, model_bucket_name, model_object_key
from us_visa.entity.estimator import USvisaModel
from us_visa.exception import ModelNotReadyError, USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import load_object

_CACHE: tuple[float, USvisaModel, str] | None = None


def reset_model_cache() -> None:
    """Drop the in-process model cache. Used by tests and after a promotion."""
    global _CACHE
    _CACHE = None


def model_status() -> dict[str, object]:
    """Describe whether inference can run, without raising."""
    try:
        model, source = load_model()
        estimator_name = type(model.trained_model_object).__name__
        return {"ready": True, "source": source, "estimator": estimator_name}
    except ModelNotReadyError:
        return {"ready": False, "source": None, "estimator": None}


def load_model() -> tuple[USvisaModel, str]:
    """Return the cached model and the source name (``local`` or ``s3``)."""
    global _CACHE
    local_path = local_model_path()
    if local_path.is_file():
        modified = local_path.stat().st_mtime
        if _CACHE is not None and _CACHE[0] == modified and _CACHE[2] == "local":
            return _CACHE[1], "local"
        model = _read_local(local_path)
        _CACHE = (modified, model, "local")
        return model, "local"

    bucket = model_bucket_name()
    if not bucket:
        raise ModelNotReadyError(
            "No local model artifact is available and MODEL_BUCKET_NAME is not set."
        )
    if _CACHE is not None and _CACHE[2] == "s3":
        return _CACHE[1], "s3"

    try:
        from us_visa.entity.s3_estimator import USvisaEstimator

        estimator = USvisaEstimator(bucket_name=bucket, model_path=model_object_key())
        if not estimator.is_model_present(model_path=model_object_key()):
            raise ModelNotReadyError("The configured S3 model key was not found.")
        model = estimator.load_model()
    except ModelNotReadyError:
        raise
    except Exception as exc:
        logging.exception("Unable to load the model from object storage")
        raise USvisaException(exc, sys) from exc

    _CACHE = (0.0, model, "s3")
    return model, "s3"


def _read_local(path: Path) -> USvisaModel:
    try:
        model = load_object(str(path))
    except USvisaException as exc:
        raise ModelNotReadyError(f"The local model artifact could not be read: {path.name}") from exc
    if not isinstance(model, USvisaModel):
        raise ModelNotReadyError("The local artifact is not a USvisaModel.")
    return model
