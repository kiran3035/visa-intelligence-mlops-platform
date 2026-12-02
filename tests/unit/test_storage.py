"""Object-storage helpers with boto3 replaced by fakes."""

from __future__ import annotations

from unittest.mock import Mock, patch

import dill
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from us_visa.cloud_storage.aws_storage import SimpleStorageService
from us_visa.configuration.aws_connection import S3Client
from us_visa.entity.estimator import USvisaModel
from us_visa.entity.s3_estimator import USvisaEstimator
from us_visa.exception import USvisaException


def _service() -> SimpleStorageService:
    return SimpleStorageService.__new__(SimpleStorageService)


def test_s3_client_passes_explicit_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    with (
        patch("us_visa.configuration.aws_connection.boto3.resource") as resource,
        patch("us_visa.configuration.aws_connection.boto3.client") as client,
    ):
        connection = S3Client(region_name="us-east-1")
    assert connection.s3_resource is resource.return_value
    assert connection.s3_client is client.return_value
    assert resource.call_args.kwargs["aws_access_key_id"] == "test-key"
    assert "aws_secret_access_key" in resource.call_args.kwargs


def test_missing_object_raises() -> None:
    service = _service()
    bucket = Mock()
    bucket.objects.filter.return_value = []
    service.get_bucket = lambda name: bucket  # type: ignore[method-assign]
    assert service.s3_key_path_available("bucket", "model.pkl") is False
    with pytest.raises(USvisaException):
        service.get_file_object("model.pkl", "bucket")


def test_load_model_reads_dill_bytes() -> None:
    forest = RandomForestClassifier(n_estimators=1, random_state=1).fit(
        np.array([[0.0], [1.0]]), np.array([0, 1])
    )
    model = USvisaModel(preprocessing_object=object(), trained_model_object=forest)
    payload = dill.dumps(model)
    stored = Mock()
    stored.key = "model.pkl"
    stored.get.return_value = {"Body": Mock(read=lambda: payload)}
    service = _service()
    service.get_file_object = lambda filename, bucket: stored  # type: ignore[method-assign]
    loaded = service.load_model("model.pkl", "bucket")
    assert isinstance(loaded, USvisaModel)


def test_upload_keeps_the_local_file(tmp_path) -> None:
    source = tmp_path / "model.pkl"
    source.write_bytes(b"model")
    service = _service()
    service.s3_client = Mock()
    service.upload_file(str(source), "model.pkl", "bucket", remove=False)
    service.s3_client.upload_file.assert_called_once_with(str(source), "bucket", "model.pkl")
    assert source.exists()


def test_estimator_uses_the_storage_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    forest = RandomForestClassifier(n_estimators=1, random_state=1).fit(
        np.array([[0.0], [1.0]]), np.array([0, 1])
    )
    model = USvisaModel(preprocessing_object=object(), trained_model_object=forest)
    storage = Mock()
    storage.s3_key_path_available.return_value = True
    storage.load_model.return_value = model
    monkeypatch.setattr("us_visa.entity.s3_estimator.SimpleStorageService", lambda: storage)
    estimator = USvisaEstimator(bucket_name="bucket", model_path="model.pkl")
    assert estimator.is_model_present("model.pkl") is True
    assert estimator.load_model() is model
    estimator.save_model(from_file="local.pkl", remove=False)
    storage.upload_file.assert_called_once()
