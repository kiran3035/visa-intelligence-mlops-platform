"""Configuration, feature engineering, and input validation."""

from __future__ import annotations

import pandas as pd
import pytest

from tests.synthetic_data import synthetic_visa_frame
from us_visa.constants import database_name, model_bucket_name, reference_year
from us_visa.entity.config_entity import TrainingPipelineConfig, build_data_ingestion_config
from us_visa.exception import USvisaException
from us_visa.features import engineer_features
from us_visa.pipeline.prediction_pipeline import InputValidationError, validate_application


def test_bucket_is_empty_unless_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MODEL_BUCKET_NAME", raising=False)
    assert model_bucket_name() == ""
    monkeypatch.setenv("MODEL_BUCKET_NAME", "portfolio-bucket")
    assert model_bucket_name() == "portfolio-bucket"


def test_database_default_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_NAME", raising=False)
    assert database_name() == "US_VISA"
    monkeypatch.setenv("DATABASE_NAME", "VISA_TEST")
    assert database_name() == "VISA_TEST"


def test_reference_year_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_YEAR", "2024")
    assert reference_year() == 2024


def test_ingestion_paths_follow_the_artifact_directory(tmp_path) -> None:
    config = build_data_ingestion_config(TrainingPipelineConfig(artifact_dir=str(tmp_path)))
    assert config.training_file_path.startswith(str(tmp_path))
    assert config.testing_file_path.endswith("test.csv")
    assert config.collection_name == "visa_data"


def test_company_age_is_derived_and_target_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_YEAR", "2024")
    frame = synthetic_visa_frame(4)
    features, target = engineer_features(frame)
    assert target is not None
    assert set(target.unique()).issubset({0, 1})
    assert "case_status" not in features.columns
    assert "case_id" not in features.columns
    assert "yr_of_estab" not in features.columns
    assert "company_age" in features.columns
    row = frame.iloc[0]
    assert features.iloc[0]["company_age"] == 2024 - int(row["yr_of_estab"])


def test_supplied_company_age_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REFERENCE_YEAR", "1990")
    frame = pd.DataFrame(
        {
            "continent": ["Asia"],
            "education_of_employee": ["Doctorate"],
            "has_job_experience": ["Y"],
            "requires_job_training": ["N"],
            "no_of_employees": ["120"],
            "region_of_employment": ["South"],
            "prevailing_wage": ["40000.5"],
            "unit_of_wage": ["Year"],
            "full_time_position": ["Y"],
            "company_age": ["15"],
        }
    )
    features, target = engineer_features(frame, require_target=False)
    assert target is None
    assert int(features.iloc[0]["company_age"]) == 15
    assert int(features.iloc[0]["no_of_employees"]) == 120


def test_unknown_target_is_rejected() -> None:
    frame = synthetic_visa_frame(2)
    frame.loc[0, "case_status"] = "Withdrawn"
    with pytest.raises(USvisaException):
        engineer_features(frame)


def test_valid_application_is_coerced(valid_application: dict) -> None:
    cleaned = validate_application(valid_application)
    assert cleaned["no_of_employees"] == 250
    assert cleaned["education_of_employee"] == "Master's"
    assert isinstance(cleaned["prevailing_wage"], float)


def test_invalid_category_and_employee_count_are_rejected(valid_application: dict) -> None:
    valid_application["continent"] = "Antarctica"
    valid_application["no_of_employees"] = 0
    with pytest.raises(InputValidationError) as captured:
        validate_application(valid_application)
    message = "; ".join(captured.value.errors)
    assert "continent" in message
    assert "no_of_employees" in message


def test_fractional_employee_count_is_rejected(valid_application: dict) -> None:
    valid_application["no_of_employees"] = 10.5
    with pytest.raises(InputValidationError):
        validate_application(valid_application)


def test_missing_field_is_rejected(valid_application: dict) -> None:
    del valid_application["company_age"]
    with pytest.raises(InputValidationError):
        validate_application(valid_application)
