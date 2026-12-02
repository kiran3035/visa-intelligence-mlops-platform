"""Training and prediction pipelines.

Submodules are loaded on demand so importing the prediction helpers does not
import the training stack or Evidently.
"""

from __future__ import annotations

from typing import Any

__all__ = ["TrainPipeline", "USvisaClassifier", "USvisaData"]


def __getattr__(name: str) -> Any:
    if name == "TrainPipeline":
        from us_visa.pipeline.training_pipeline import TrainPipeline

        return TrainPipeline
    if name in {"USvisaClassifier", "USvisaData"}:
        from us_visa.pipeline import prediction_pipeline

        return getattr(prediction_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
