"""Classification metrics for the held-out visa split.

The positive class is Denied (1), matching the training encoding. Scores are
computed from predictions this process actually produced.
"""

from __future__ import annotations

import sys

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from us_visa.entity.artifact_entity import ClassificationMetricArtifact
from us_visa.exception import USvisaException


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> ClassificationMetricArtifact:
    """Compute the evaluation set used for model reporting.

    ROC-AUC is omitted when the slice contains a single class or when the
    estimator does not provide probabilities.
    """
    try:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        roc_auc: float | None = None
        if y_proba is not None and len(np.unique(y_true)) == 2:
            positive_scores = np.asarray(y_proba)[:, 1]
            roc_auc = float(roc_auc_score(y_true, positive_scores))
        matrix = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
        return ClassificationMetricArtifact(
            f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
            precision_score=float(precision_score(y_true, y_pred, zero_division=0)),
            recall_score=float(recall_score(y_true, y_pred, zero_division=0)),
            accuracy_score=float(accuracy_score(y_true, y_pred)),
            roc_auc=roc_auc,
            confusion_matrix=matrix,
        )
    except Exception as exc:
        raise USvisaException(exc, sys) from exc


def promotion_decision(
    trained_f1: float,
    production_f1: float | None,
    threshold: float,
) -> tuple[bool, float]:
    """Decide whether a newly trained model replaces the production model.

    When no production model exists, the trained model is eligible. The
    trainer has already applied the accuracy gate. When a production model
    exists, the new F1 score must improve by at least ``threshold``.
    """
    if production_f1 is None:
        return True, float(trained_f1)
    difference = float(trained_f1) - float(production_f1)
    return difference >= float(threshold), difference
