"""Compatibility alias for the misspelled ``pipline`` package."""

import warnings

from us_visa.pipeline.training_pipeline import TrainPipeline

warnings.warn(
    "us_visa.pipline is a compatibility alias. Import us_visa.pipeline instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["TrainPipeline"]
