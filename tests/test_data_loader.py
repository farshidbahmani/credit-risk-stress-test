from creditiq.ml_engine.data_loader import generate_synthetic_credit_dataset


def test_synthetic_dataset_shape_and_columns():
    df = generate_synthetic_credit_dataset(n_observations=500, random_seed=42)
    assert len(df) == 500
    required = {
        "loan_id",
        "age",
        "annual_income",
        "employment_years",
        "loan_amount",
        "outstanding_balance",
        "interest_rate",
        "debt_to_income",
        "credit_score",
        "previous_defaults",
        "late_payments",
        "loan_term",
        "employment_status",
        "industry",
        "country",
        "default",
        "pd",
        "recovery_rate",
    }
    assert required.issubset(df.columns)
    assert ((df["pd"] >= 0) & (df["pd"] <= 1)).all()