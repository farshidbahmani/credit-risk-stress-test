"""Model metrics for imbalanced credit default prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class EvaluationResult:
    """Container for classification metrics."""

    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    brier_score: float
    confusion_matrix: list
    accuracy: float
    calibration: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "brier_score": self.brier_score,
            "accuracy": self.accuracy,
            "confusion_matrix": self.confusion_matrix,
            "calibration": self.calibration,
            "notes": self.notes,
        }


ACCURACY_INSUFFICIENCY_NOTE = (
    "Accuracy alone is misleading on imbalanced credit portfolios: a model "
    "predicting 'no default' for all loans can show high accuracy while failing "
    "to detect defaults. Use ROC-AUC, PR-AUC, recall, and calibration instead."
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> EvaluationResult:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(int)

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")

    return EvaluationResult(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        pr_auc=float(average_precision_score(y_true, y_prob)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        brier_score=float(brier_score_loss(y_true, y_prob)),
        accuracy=float((y_pred == y_true).mean()),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        calibration={
            "mean_predicted_value": prob_pred.tolist(),
            "fraction_of_positives": prob_true.tolist(),
        },
        notes=ACCURACY_INSUFFICIENCY_NOTE,
    )