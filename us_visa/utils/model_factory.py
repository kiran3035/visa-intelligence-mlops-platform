"""YAML-driven model search.

This replaces the ``neuro_mf`` dependency. It reads the same ``config/model.yaml``
schema: a ``grid_search`` block and a ``model_selection`` mapping of estimator
modules, default parameters, and search grids. The score used for selection is
cross-validated accuracy, which is the original ``base_accuracy`` objective.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import GridSearchCV

from us_visa.constants import random_state
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import read_yaml_file


@dataclass
class BestModelDetail:
    """Selected estimator and the cross-validated accuracy that selected it."""

    best_model: Any
    best_score: float
    best_model_name: str
    best_params: dict[str, Any]


class ModelFactory:
    """Fit every candidate in the model configuration and keep the best one."""

    def __init__(self, model_config_path: str) -> None:
        self.model_config_path = model_config_path
        self.config = read_yaml_file(model_config_path)

    def get_best_model(
        self,
        X: np.ndarray,
        y: np.ndarray,
        base_accuracy: float,
    ) -> BestModelDetail:
        """Return the candidate whose CV accuracy is best and at least ``base_accuracy``."""
        try:
            grid_params = (self.config.get("grid_search") or {}).get("params") or {}
            cv = int(grid_params.get("cv", 3))
            verbose = int(grid_params.get("verbose", 0))
            n_jobs = int(grid_params.get("n_jobs", 1))
            y = np.asarray(y).astype(int)

            selected: BestModelDetail | None = None
            for spec in (self.config.get("model_selection") or {}).values():
                detail = self._fit_candidate(
                    spec=spec,
                    X=X,
                    y=y,
                    cv=cv,
                    verbose=verbose,
                    n_jobs=n_jobs,
                )
                logging.info(
                    "Candidate %s cross-validated accuracy %.4f",
                    detail.best_model_name,
                    detail.best_score,
                )
                if detail.best_score < base_accuracy:
                    continue
                if selected is None or detail.best_score > selected.best_score:
                    selected = detail

            if selected is None:
                raise RuntimeError(
                    "No candidate reached the expected cross-validated accuracy "
                    f"of {base_accuracy}."
                )
            return selected
        except Exception as exc:
            raise USvisaException(exc, sys) from exc

    def _fit_candidate(
        self,
        spec: dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        cv: int,
        verbose: int,
        n_jobs: int,
    ) -> BestModelDetail:
        module = importlib.import_module(spec["module"])
        estimator_cls = getattr(module, spec["class"])
        params = dict(spec.get("params") or {})
        self._inject_random_state(estimator_cls, params)
        estimator = estimator_cls(**params)
        search = GridSearchCV(
            estimator=estimator,
            param_grid=spec.get("search_param_grid") or {},
            cv=cv,
            verbose=verbose,
            scoring="accuracy",
            n_jobs=n_jobs,
            refit=True,
        )
        search.fit(X, y)
        return BestModelDetail(
            best_model=search.best_estimator_,
            best_score=float(search.best_score_),
            best_model_name=str(spec["class"]),
            best_params=dict(search.best_params_),
        )

    @staticmethod
    def _inject_random_state(estimator_cls: type, params: dict[str, Any]) -> None:
        """Set a seed when the estimator accepts one and the YAML did not."""
        if "random_state" in params:
            return
        signature = inspect.signature(estimator_cls)
        if "random_state" in signature.parameters:
            params["random_state"] = random_state()
