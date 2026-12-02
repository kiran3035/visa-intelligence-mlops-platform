"""Request validation and inference for one visa petition."""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from us_visa.constants import MODEL_INPUT_FEATURES, PROJECT_ROOT, schema_file_path
from us_visa.domain import DISCLAIMER, interpret_prediction
from us_visa.entity.model_resolver import load_model
from us_visa.exception import ModelNotReadyError, USvisaException
from us_visa.features import engineer_features
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file

PREDICTION_LOG = PROJECT_ROOT / "logs" / "predictions.jsonl"


def _whole_number(value: Any) -> int:
    """Accept an integer or a digit string. Reject booleans and fractional numbers."""
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.startswith("+"):
        text = text[1:]
    if not text.isdigit():
        raise ValueError
    return int(text)


class InputValidationError(ValueError):
    """Raised when a prediction request does not match the feature contract."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def validate_application(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and coerce one application.

    Category values come from ``config/schema.yaml`` so the form, the API, and
    the training schema share one list.
    """
    schema = read_yaml_file(schema_file_path())
    domain: dict[str, list[Any]] = schema.get("domain_values", {})
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    for feature in MODEL_INPUT_FEATURES:
        raw = payload.get(feature)
        if raw is None or str(raw).strip() == "":
            errors.append(f"{feature} is required.")
            continue
        allowed = domain.get(feature)
        if allowed is not None:
            match = next((item for item in allowed if str(item) == str(raw).strip()), None)
            if match is None:
                errors.append(f"{feature} must be one of: {', '.join(str(item) for item in allowed)}.")
            else:
                cleaned[feature] = match
            continue
        cleaned[feature] = raw

    if "no_of_employees" in cleaned:
        try:
            employees = _whole_number(cleaned["no_of_employees"])
        except (TypeError, ValueError):
            errors.append("no_of_employees must be a whole number.")
        else:
            if employees < 1 or employees > 1_000_000:
                errors.append("no_of_employees must be between 1 and 1000000.")
            else:
                cleaned["no_of_employees"] = employees

    if "prevailing_wage" in cleaned:
        try:
            wage = float(cleaned["prevailing_wage"])
        except (TypeError, ValueError):
            errors.append("prevailing_wage must be a number.")
        else:
            if wage <= 0 or wage > 1_000_000:
                errors.append("prevailing_wage must be greater than 0 and at most 1000000.")
            else:
                cleaned["prevailing_wage"] = wage

    if "company_age" in cleaned:
        try:
            age = _whole_number(cleaned["company_age"])
        except (TypeError, ValueError):
            errors.append("company_age must be a whole number of years.")
        else:
            if age < 0 or age > 300:
                errors.append("company_age must be between 0 and 300.")
            else:
                cleaned["company_age"] = age

    if errors:
        raise InputValidationError(errors)
    return cleaned


class USvisaData:
    """One prediction request, already validated."""

    def __init__(
        self,
        continent: str,
        education_of_employee: str,
        has_job_experience: str,
        requires_job_training: str,
        no_of_employees: int | str,
        region_of_employment: str,
        prevailing_wage: float | str,
        unit_of_wage: str,
        full_time_position: str,
        company_age: int | str,
    ) -> None:
        self.continent = continent
        self.education_of_employee = education_of_employee
        self.has_job_experience = has_job_experience
        self.requires_job_training = requires_job_training
        self.no_of_employees = no_of_employees
        self.region_of_employment = region_of_employment
        self.prevailing_wage = prevailing_wage
        self.unit_of_wage = unit_of_wage
        self.full_time_position = full_time_position
        self.company_age = company_age

    def get_usvisa_data_as_dict(self) -> dict[str, list[Any]]:
        return {
            "continent": [self.continent],
            "education_of_employee": [self.education_of_employee],
            "has_job_experience": [self.has_job_experience],
            "requires_job_training": [self.requires_job_training],
            "no_of_employees": [self.no_of_employees],
            "region_of_employment": [self.region_of_employment],
            "prevailing_wage": [self.prevailing_wage],
            "unit_of_wage": [self.unit_of_wage],
            "full_time_position": [self.full_time_position],
            "company_age": [self.company_age],
        }

    def get_usvisa_input_data_frame(self) -> pd.DataFrame:
        try:
            return pd.DataFrame(self.get_usvisa_data_as_dict())
        except Exception as exc:
            raise USvisaException(exc, sys) from exc


class USvisaClassifier:
    """Load the resolved model and score one engineered frame."""

    def predict(self, dataframe: pd.DataFrame) -> np.ndarray:
        """Return class ids. Retained for the original call shape."""
        label_ids, _probability = self.predict_with_probability(dataframe)
        return label_ids

    def predict_with_probability(self, dataframe: pd.DataFrame) -> tuple[np.ndarray, float | None]:
        """Return class ids and the probability of the predicted class, when available."""
        try:
            logging.info("Entered predict method of USvisaClassifier")
            features, _target = engineer_features(dataframe, require_target=False)
            model, source = load_model()
            logging.info("Scoring with the %s model", source)
            predictions = np.asarray(model.predict(features))
            probability = _predicted_class_probability(model, features, int(predictions[0]))
            _log_prediction(int(predictions[0]), probability)
            return predictions, probability
        except ModelNotReadyError:
            raise
        except Exception as exc:
            raise USvisaException(exc, sys) from exc


def _predicted_class_probability(model: object, features: pd.DataFrame, predicted: int) -> float | None:
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = model.predict_proba(features)
    if probabilities is None:
        return None
    row = np.asarray(probabilities)[0]
    if predicted < 0 or predicted >= len(row):
        return None
    return float(row[predicted])


def _log_prediction(prediction: int, probability: float | None) -> None:
    """Record the outcome without the wage or employer size."""
    try:
        PREDICTION_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "label": interpret_prediction(prediction),
            "prediction": prediction,
            "predicted_class_probability": probability,
        }
        with PREDICTION_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except Exception:
        logging.exception("Prediction log could not be written")


def prediction_payload(prediction: int, probability: float | None) -> dict[str, Any]:
    """JSON body returned by the prediction endpoints."""
    return {
        "label": interpret_prediction(prediction),
        "prediction": int(prediction),
        "predicted_class_probability": None if probability is None else round(probability, 4),
        "disclaimer": DISCLAIMER,
    }
