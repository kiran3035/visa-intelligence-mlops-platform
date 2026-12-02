"""Visa Intelligence web application."""

from __future__ import annotations

import hmac
import logging
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from uvicorn import run as app_run

load_dotenv()

from us_visa.constants import (
    MODEL_INPUT_FEATURES,
    app_host,
    app_port,
    cors_origins,
    training_api_token,
)
from us_visa.domain import DISCLAIMER, LABEL_BY_VALUE
from us_visa.entity.model_resolver import model_status
from us_visa.exception import ModelNotReadyError, USvisaException
from us_visa.pipeline.prediction_pipeline import (
    InputValidationError,
    USvisaClassifier,
    USvisaData,
    prediction_payload,
    validate_application,
)

app = FastAPI(
    title="Visa Intelligence — ML Prediction Platform",
    summary="Historical US visa petition classification.",
    description=(
        "Educational classifier for the EasyVisa case_status labels. "
        "Certified is class 0 and Denied is class 1. "
        + DISCLAIMER
    ),
    version="1.0.0",
    debug=False,
)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

LOGGER = logging.getLogger("us_visa.api")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log the route and status code. Request bodies are not logged."""
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    LOGGER.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.exception_handler(USvisaException)
async def handle_pipeline_error(_request: Request, _exc: USvisaException) -> JSONResponse:
    LOGGER.exception("Pipeline error")
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "internal_error", "message": "The request could not be completed."}},
    )


@app.get("/health", tags=["operations"])
async def health() -> dict[str, str]:
    """Process is running. This does not check the model artifact."""
    return {"status": "ok"}


@app.get("/ready", tags=["operations"])
async def ready() -> JSONResponse:
    """Return 200 when a model artifact can be loaded, otherwise 503."""
    status = model_status()
    code = 200 if status["ready"] else 503
    return JSONResponse(status_code=code, content={"status": "ready" if status["ready"] else "not_ready", **status})


@app.get("/api/v1/model-info", tags=["model"])
async def model_info() -> dict[str, Any]:
    """Describe the label encoding and whether a model is loaded.

    This response does not include credentials, bucket names, or filesystem paths.
    """
    status = model_status()
    return {
        "application": "Visa Intelligence — ML Prediction Platform",
        "model_ready": status["ready"],
        "model_source": status["source"],
        "estimator": status["estimator"],
        "features": list(MODEL_INPUT_FEATURES),
        "labels": {str(key): value for key, value in LABEL_BY_VALUE.items()},
        "positive_class": {"value": 1, "label": "Denied"},
        "disclaimer": DISCLAIMER,
    }


@app.get("/", tags=["interface"])
async def index(request: Request):
    """Render the prediction form."""
    return templates.TemplateResponse(
        request,
        "usvisa.html",
        {"result": None, "errors": [], "form": {}, "disclaimer": DISCLAIMER},
    )


@app.post("/", tags=["interface"])
async def predict_form(request: Request):
    """Score the HTML form and render the result on the same page."""
    form = await request.form()
    payload = {feature: form.get(feature) for feature in MODEL_INPUT_FEATURES}
    try:
        cleaned = validate_application(payload)
        body = _score(cleaned)
        result = {
            "status": "success",
            "label": body["label"],
            "prediction": body["prediction"],
            "probability": body["predicted_class_probability"],
            "disclaimer": DISCLAIMER,
        }
        errors: list[str] = []
    except InputValidationError as exc:
        result = None
        errors = exc.errors
    except ModelNotReadyError:
        result = {"status": "error", "message": "A trained model is not available yet."}
        errors = []
    except Exception:
        LOGGER.exception("Form prediction failed")
        result = {"status": "error", "message": "The prediction could not be completed."}
        errors = []
    return templates.TemplateResponse(
        request,
        "usvisa.html",
        {"result": result, "errors": errors, "form": payload, "disclaimer": DISCLAIMER},
    )


@app.post("/predict", tags=["predictions"])
@app.post("/api/v1/predict", tags=["predictions"])
async def predict_json(request: Request) -> JSONResponse:
    """Score a JSON application.

    The response label uses the training encoding: 0 is Certified and 1 is Denied.
    ``predicted_class_probability`` is included only when the loaded estimator
    implements ``predict_proba``.
    """
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "invalid_json", "message": "Request body must be JSON."}},
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": "Request body must be an object."}},
        )
    try:
        cleaned = validate_application(payload)
        return JSONResponse(status_code=200, content=_score(cleaned))
    except InputValidationError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": "Invalid application.", "details": exc.errors}},
        )
    except ModelNotReadyError:
        return JSONResponse(
            status_code=503,
            content={"error": {"code": "model_not_ready", "message": "A trained model is not available."}},
        )
    except Exception:
        LOGGER.exception("JSON prediction failed")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "The request could not be completed."}},
        )


@app.post("/train", tags=["training"])
async def train(request: Request) -> JSONResponse:
    """Run the training pipeline when ``TRAINING_API_TOKEN`` is configured.

    The endpoint is disabled unless that variable is set. Prefer
    ``python scripts/train.py`` for an operator-run training job.
    """
    expected = training_api_token()
    if not expected:
        raise HTTPException(status_code=403, detail="The training API is disabled.")
    provided = request.headers.get("X-Training-Token", "")
    if not _token_matches(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")
    try:
        from us_visa.pipeline.training_pipeline import TrainPipeline

        summary = TrainPipeline().run_pipeline()
    except Exception:
        LOGGER.exception("Training request failed")
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "training_failed", "message": "Training did not complete."}},
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "completed",
            "model_accepted": bool(summary.get("model_accepted")),
            "model_name": summary.get("model_name"),
        },
    )


def _score(cleaned: dict[str, Any]) -> dict[str, Any]:
    visa_data = USvisaData(**cleaned)
    predictions, probability = USvisaClassifier().predict_with_probability(
        visa_data.get_usvisa_input_data_frame()
    )
    return prediction_payload(int(predictions[0]), probability)


def _token_matches(provided: str, expected: str) -> bool:
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except Exception:
        return False


if __name__ == "__main__":
    app_run(app, host=app_host(), port=app_port())
