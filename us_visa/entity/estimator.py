"""Saved model wrapper used at training and prediction time."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from pandas import DataFrame

from us_visa.domain import CERTIFIED, DENIED
from us_visa.exception import USvisaException
from us_visa.logger import logging


class TargetValueMapping:
    """Map EasyVisa labels onto the integers the estimators are trained on."""

    def __init__(self) -> None:
        self.Certified: int = CERTIFIED
        self.Denied: int = DENIED

    def as_dict(self) -> dict[str, int]:
        return {"Certified": self.Certified, "Denied": self.Denied}

    def _asdict(self) -> dict[str, int]:
        """Original helper name, preserved for callers that already use it."""
        return self.as_dict()

    def reverse_mapping(self) -> dict[int, str]:
        mapping = self.as_dict()
        return {value: key for key, value in mapping.items()}


class USvisaModel:
    """Preprocessor and estimator saved as one artifact.

    ``predict`` applies the preprocessor that was fit on training rows, so
    serving sees the same column transforms as training.
    """

    def __init__(self, preprocessing_object: Any, trained_model_object: Any) -> None:
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, dataframe: DataFrame) -> np.ndarray:
        """Transform raw engineered features and return class ids."""
        logging.info("Entered predict method of USvisaModel")
        try:
            transformed = self.preprocessing_object.transform(dataframe)
            logging.info("Used the trained model to get predictions")
            return self.trained_model_object.predict(transformed)
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def predict_proba(self, dataframe: DataFrame) -> np.ndarray | None:
        """Return class probabilities when the estimator implements them."""
        estimator = self.trained_model_object
        if not hasattr(estimator, "predict_proba"):
            return None
        transformed = self.preprocessing_object.transform(dataframe)
        return estimator.predict_proba(transformed)

    def __repr__(self) -> str:
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self) -> str:
        return self.__repr__()
