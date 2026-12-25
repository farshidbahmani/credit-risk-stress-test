import numpy as np

from creditiq.ml_engine.evaluation import evaluate_predictions


def test_evaluate_predictions_perfect_separation():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.1, 0.9, 0.95])
    result = evaluate_predictions(y, p)
    assert result.roc_auc == 1.0
    assert "imbalanced" in result.notes.lower()