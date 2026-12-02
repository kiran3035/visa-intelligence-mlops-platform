"""Ingestion, schema validation, and Mongo export behavior."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.synthetic_data import synthetic_visa_frame
from us_visa.components.data_ingestion import DataIngestion
from us_visa.components.data_validation import DataValidation
from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.data_access.usvisa_data import USvisaData
from us_visa.entity.artifact_entity import DataIngestionArtifact
from us_visa.entity.config_entity import (
    TrainingPipelineConfig,
    build_data_ingestion_config,
    build_data_validation_config,
)
from us_visa.exception import USvisaException


def test_csv_ingestion_is_stratified_and_seeded(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA_SOURCE", "csv")
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "synthetic.csv"))
    monkeypatch.setenv("RANDOM_STATE", "42")
    frame = synthetic_visa_frame(200)
    frame.to_csv(tmp_path / "synthetic.csv", index=False)
    config = build_data_ingestion_config(TrainingPipelineConfig(artifact_dir=str(tmp_path / "artifact")))
    artifact = DataIngestion(config).initiate_data_ingestion()
    train = pd.read_csv(artifact.trained_file_path)
    test = pd.read_csv(artifact.test_file_path)
    assert len(train) + len(test) == 200
    assert abs(len(test) / 200 - 0.2) < 0.02
    assert set(train["case_status"]).issubset({"Certified", "Denied"})
    assert artifact.dataset_sha256


def test_schema_failure_stops_before_drift(tmp_path) -> None:
    train = synthetic_visa_frame(30).drop(columns=["continent"])
    test = synthetic_visa_frame(20, seed=1).drop(columns=["continent"])
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    ingestion = DataIngestionArtifact(trained_file_path=str(train_path), test_file_path=str(test_path))
    validation = build_data_validation_config(TrainingPipelineConfig(artifact_dir=str(tmp_path)))
    artifact = DataValidation(ingestion, validation).initiate_data_validation()
    assert artifact.validation_status is False
    assert "schema" in artifact.message


def test_duplicate_case_id_fails_validation(tmp_path) -> None:
    frame = synthetic_visa_frame(40)
    frame.loc[1, "case_id"] = frame.loc[0, "case_id"]
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    frame.to_csv(train_path, index=False)
    frame.to_csv(test_path, index=False)
    ingestion = DataIngestionArtifact(trained_file_path=str(train_path), test_file_path=str(test_path))
    validation = build_data_validation_config(TrainingPipelineConfig(artifact_dir=str(tmp_path)))
    artifact = DataValidation(ingestion, validation).initiate_data_validation()
    assert artifact.validation_status is False
    assert "duplicate case_id" in artifact.message


def test_missing_mongodb_url_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONGODB_URL", raising=False)
    MongoDBClient.reset()
    with pytest.raises(USvisaException, match="MONGODB_URL"):
        MongoDBClient(database_name="US_VISA")


def test_export_drops_id_and_replaces_na_token(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCollection:
        def find(self):
            return [{"_id": "mongo-id", "case_id": "SYN00001", "case_status": "Certified", "note": "na"}]

    class FakeDatabase(dict):
        def __getitem__(self, name):
            return FakeCollection()

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.admin = self

        def command(self, name):
            return {"ok": 1}

        def close(self):
            return None

        def __getitem__(self, name):
            return FakeDatabase()

    monkeypatch.setenv("MONGODB_URL", "mongodb://localhost:27017")
    MongoDBClient.reset()
    monkeypatch.setattr(
        "us_visa.configuration.mongo_db_connection.MongoClient",
        FakeClient,
    )
    # The data-access class constructs MongoDBClient, which imports MongoClient
    # from pymongo at module import. Patch the name used inside the module.
    monkeypatch.setattr("us_visa.configuration.mongo_db_connection.MongoClient", FakeClient)
    frame = USvisaData(database="US_VISA").export_collection_as_dataframe("visa_data")
    assert "_id" not in frame.columns
    assert pd.isna(frame.loc[0, "note"])
    assert frame.loc[0, "case_status"] == "Certified"
