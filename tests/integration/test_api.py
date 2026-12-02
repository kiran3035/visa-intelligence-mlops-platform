"""HTTP contract for the prediction application."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as application


@pytest.fixture
def client():
    with TestClient(application.app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ready_without_a_model(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_model_info_hides_infrastructure(client: TestClient) -> None:
    body = client.get("/api/v1/model-info").json()
    assert body["labels"]["0"] == "Certified"
    assert body["labels"]["1"] == "Denied"
    assert "bucket" not in body
    assert "AWS" not in str(body)
    assert "disclaimer" in body


def test_json_prediction_maps_class_one_to_denied(client: TestClient, monkeypatch, valid_application) -> None:
    class FakeClassifier:
        def predict_with_probability(self, frame):
            return np.array([1]), 0.64

    monkeypatch.setattr(application, "USvisaClassifier", FakeClassifier)
    response = client.post("/api/v1/predict", json=valid_application)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == 1
    assert body["label"] == "Denied"
    assert body["predicted_class_probability"] == 0.64

    alias = client.post("/predict", json=valid_application)
    assert alias.status_code == 200
    assert alias.json()["label"] == "Denied"


def test_json_prediction_maps_class_zero_to_certified(client: TestClient, monkeypatch, valid_application) -> None:
    class FakeClassifier:
        def predict_with_probability(self, frame):
            return np.array([0]), None

    monkeypatch.setattr(application, "USvisaClassifier", FakeClassifier)
    body = client.post("/api/v1/predict", json=valid_application).json()
    assert body["label"] == "Certified"
    assert body["predicted_class_probability"] is None


def test_invalid_json_and_unknown_category(client: TestClient, valid_application) -> None:
    assert client.post("/api/v1/predict", content="not-json", headers={"content-type": "application/json"}).status_code == 400
    valid_application["unit_of_wage"] = "Decade"
    response = client.post("/api/v1/predict", json=valid_application)
    assert response.status_code == 422
    assert "unit_of_wage" in response.text


def test_form_renders_denied(client: TestClient, monkeypatch) -> None:
    class FakeClassifier:
        def predict_with_probability(self, frame):
            return np.array([1]), 0.5

    monkeypatch.setattr(application, "USvisaClassifier", FakeClassifier)
    response = client.post(
        "/",
        data={
            "continent": "Europe",
            "education_of_employee": "High School",
            "has_job_experience": "N",
            "requires_job_training": "Y",
            "no_of_employees": "40",
            "region_of_employment": "Northeast",
            "prevailing_wage": "25.5",
            "unit_of_wage": "Hour",
            "full_time_position": "N",
            "company_age": "12",
        },
    )
    assert response.status_code == 200
    assert "Denied" in response.text
    assert "Visa-approved" not in response.text
    assert "immigration or legal advice" in response.text


def test_form_shows_validation_errors(client: TestClient) -> None:
    response = client.post("/", data={"continent": "Asia"})
    assert response.status_code == 200
    assert "is required" in response.text


def test_prediction_without_a_model_returns_503(client: TestClient, valid_application: dict) -> None:
    response = client.post("/api/v1/predict", json=valid_application)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_not_ready"
    assert "Traceback" not in response.text


def test_training_endpoint_is_closed_by_default(client: TestClient) -> None:
    assert client.post("/train").status_code == 403


def test_training_endpoint_checks_the_token(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINING_API_TOKEN", "local-test-token")

    class FakePipeline:
        def run_pipeline(self):
            return {"model_accepted": True, "model_name": "RandomForestClassifier"}

    monkeypatch.setattr(
        "us_visa.pipeline.training_pipeline.TrainPipeline",
        FakePipeline,
    )
    rejected = client.post("/train", headers={"X-Training-Token": "nope"})
    assert rejected.status_code == 401
    accepted = client.post("/train", headers={"X-Training-Token": "local-test-token"})
    assert accepted.status_code == 200
    assert accepted.json()["model_accepted"] is True
    assert "traceback" not in accepted.text.lower()


def test_index_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Visa Intelligence" in response.text
    assert "Run prediction" in response.text
