"""Shared fixtures. External services are not contacted."""

from __future__ import annotations

import pytest

from us_visa.configuration.mongo_db_connection import MongoDBClient
from us_visa.entity.model_resolver import reset_model_cache


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("MODEL_BUCKET_NAME", "")
    monkeypatch.setenv("LOCAL_MODEL_PATH", str(tmp_path / "model.pkl"))
    monkeypatch.setenv("DATA_SOURCE", "csv")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setenv("MONGO_RETRY_DELAY_SECONDS", "0")
    monkeypatch.delenv("TRAINING_API_TOKEN", raising=False)
    monkeypatch.delenv("MONGODB_URL", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    reset_model_cache()
    MongoDBClient.reset()
    yield
    reset_model_cache()
    MongoDBClient.reset()


@pytest.fixture
def valid_application() -> dict[str, object]:
    return {
        "continent": "Asia",
        "education_of_employee": "Master's",
        "has_job_experience": "Y",
        "requires_job_training": "N",
        "no_of_employees": 250,
        "region_of_employment": "West",
        "prevailing_wage": 85000.5,
        "unit_of_wage": "Year",
        "full_time_position": "Y",
        "company_age": 18,
    }
