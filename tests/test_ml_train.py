import pandas as pd

from creditiq.ml_engine.data_loader import generate_synthetic_credit_dataset
from creditiq.ml_engine.predict import predict_pd, predict_single_borrower
from creditiq.ml_engine.train import evaluate_trained_model, train_all_models


def test_train_predict_small_sample():
    df = generate_synthetic_credit_dataset(n_observations=800, random_seed=7)
    results = train_all_models(df, test_size=0.25)
    assert results["best_model"] in results["models"]
    for info in results["models"].values():
        assert info["metrics"]["roc_auc"] >= 0.5

    preds = predict_pd(df.head(10))
    assert ((preds["pd_predicted"] >= 0) & (preds["pd_predicted"] <= 1)).all()

    row = df.iloc[0].to_dict()
    pd_one = predict_single_borrower(row)
    assert 0 <= pd_one <= 1

    eval_out = evaluate_trained_model(df)
    assert "roc_auc" in eval_out["metrics"]