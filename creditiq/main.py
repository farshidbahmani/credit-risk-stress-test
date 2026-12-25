"""CreditIQ CLI – local commands for credit risk analytics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from creditiq.config import DEFAULT_SYNTHETIC_FILENAME, REPORTS_DIR, SYNTHETIC_DATA_DIR
from creditiq.ml_engine.data_loader import load_portfolio_csv, save_synthetic_dataset
from creditiq.ml_engine.explainability import explain_model
from creditiq.ml_engine.predict import export_predictions_csv, predict_pd
from creditiq.ml_engine.train import evaluate_trained_model, train_all_models
from creditiq.risk_engine.portfolio import analyze_portfolio
from creditiq.stress_testing.reporting import format_stress_comparison
from creditiq.stress_testing.scenarios import PREDEFINED, get_scenario
from creditiq.stress_testing.stress_engine import run_stress_test
from creditiq.ai_engine.analyst import CreditRiskAnalyst, build_analysis_payload


def _resolve_dataset(args: argparse.Namespace) -> Path:
    return Path(args.input) if getattr(args, "input", None) else SYNTHETIC_DATA_DIR / DEFAULT_SYNTHETIC_FILENAME


def _cmd_generate_data(args: argparse.Namespace) -> int:
    gen_kwargs: dict = {}
    if args.n is not None:
        gen_kwargs["n_observations"] = args.n
    if args.seed is not None:
        gen_kwargs["random_seed"] = args.seed
    path = save_synthetic_dataset(**gen_kwargs)
    print(f"Synthetic dataset written to {path}")
    print(
        "NOTE: This file contains artificially generated data for research only; "
        "not real bank data."
    )
    return 0


def _cmd_analyze_portfolio(args: argparse.Namespace) -> int:
    csv_path = Path(args.input) if args.input else SYNTHETIC_DATA_DIR / DEFAULT_SYNTHETIC_FILENAME
    if not csv_path.exists():
        print(
            f"Portfolio file not found: {csv_path}\n"
            "Run: python -m creditiq.main generate-data",
            file=sys.stderr,
        )
        return 1
    df = load_portfolio_csv(csv_path)
    summary = analyze_portfolio(df)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print("=== CreditIQ Portfolio Analysis ===")
        print(f"File: {csv_path}")
        print(f"Total loans:        {summary['total_loans']}")
        print(f"Total exposure:     {summary['total_exposure']:,.2f}")
        print(f"Average PD:         {summary['average_pd']:.4f}")
        print(f"Average LGD:        {summary['average_lgd']:.4f}")
        print(f"Total EL:           {summary['total_expected_loss']:,.2f}")
        print(f"Avg EL per loan:    {summary['average_expected_loss']:,.2f}")
        print(
            f"High-risk loans:    {summary['high_risk_loan_count']} "
            f"(PD >= {summary['high_risk_pd_threshold']})"
        )
        print(f"Risk distribution:  {summary['risk_distribution']}")
        if "industry_concentration" in summary:
            ic = summary["industry_concentration"]
            print(
                f"Industry max share: {ic['max_share']:.1%} "
                f"(warning={ic['concentration_warning']})"
            )
        if "country_concentration" in summary:
            cc = summary["country_concentration"]
            print(
                f"Country max share:  {cc['max_share']:.1%} "
                f"(warning={cc['concentration_warning']})"
            )
    return 0


def _cmd_train_model(args: argparse.Namespace) -> int:
    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    results = train_all_models(df, test_size=args.test_size)
    print(f"Trained models on {csv_path}")
    print(f"Best model (ROC-AUC): {results['best_model']}")
    for name, info in results["models"].items():
        m = info["metrics"]
        print(
            f"  {name}: ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
            f"F1={m['f1']:.4f}"
        )
    print(f"Class balance positive rate: {results['class_balance']['positive_rate']:.2%}")
    return 0


def _cmd_evaluate_model(args: argparse.Namespace) -> int:
    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    out = evaluate_trained_model(df, model_name=args.model)
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        m = out["metrics"]
        print(f"Model: {out['model']}")
        print(f"ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f}")
        print(f"Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f}")
        print(f"Brier: {m['brier_score']:.4f} | Accuracy: {m['accuracy']:.4f}")
        print(f"Confusion matrix: {m['confusion_matrix']}")
        print(f"\n{m['notes']}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    out_path = Path(args.output) if args.output else REPORTS_DIR / "pd_predictions.csv"
    export_predictions_csv(df, out_path, model_name=args.model)
    sample = predict_pd(df.head(3), model_name=args.model)
    print(f"Predictions saved to {out_path}")
    if not args.quiet:
        print(sample[["loan_id", "pd_predicted", "risk_category", "model_used"]].to_string(index=False))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    info = explain_model(df, model_name=args.model, sample_size=args.sample_size, loan_index=args.loan_index)
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="creditiq",
        description="CreditIQ – Credit Risk Intelligence Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate-data", help="Generate synthetic credit portfolio CSV")
    gen.add_argument("-n", type=int, default=None, help="Number of observations")
    gen.add_argument("--seed", type=int, default=None, help="Random seed")
    gen.set_defaults(func=_cmd_generate_data)

    ap = sub.add_parser("analyze-portfolio", help="Run portfolio risk metrics on a CSV")
    ap.add_argument(
        "-i",
        "--input",
        help="Path to portfolio CSV (default: data/synthetic/synthetic_credit_portfolio.csv)",
    )
    ap.add_argument("--json", action="store_true", help="Output JSON summary")
    ap.set_defaults(func=_cmd_analyze_portfolio)

    tr = sub.add_parser("train-model", help="Train LR, RF, XGBoost and save artifacts")
    tr.add_argument("-i", "--input", help="Training CSV path")
    tr.add_argument("--test-size", type=float, default=0.2)
    tr.set_defaults(func=_cmd_train_model)

    ev = sub.add_parser("evaluate-model", help="Evaluate saved model on hold-out split")
    ev.add_argument("-i", "--input", help="Dataset CSV path")
    ev.add_argument("--model", help="Model name (default: best)")
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=_cmd_evaluate_model)

    pr = sub.add_parser("predict", help="Score PD and export CSV")
    pr.add_argument("-i", "--input", help="Portfolio CSV path")
    pr.add_argument("-o", "--output", help="Output CSV path")
    pr.add_argument("--model", help="Model name (default: best)")
    pr.add_argument("--quiet", action="store_true")
    pr.set_defaults(func=_cmd_predict)

    ex = sub.add_parser("explain", help="SHAP explainability plots")
    ex.add_argument("-i", "--input", help="Portfolio CSV path")
    ex.add_argument("--model", help="Model name (default: best)")
    ex.add_argument("--sample-size", type=int, default=500)
    ex.add_argument("--loan-index", type=int, default=0)
    ex.set_defaults(func=_cmd_explain)

    st = sub.add_parser("stress-test", help="Macro stress scenarios on portfolio PD/EL")
    st.add_argument("-i", "--input", help="Portfolio CSV path")
    st.add_argument(
        "--scenarios",
        nargs="+",
        default=["baseline", "adverse", "severe"],
        help="Scenario names",
    )
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=_cmd_stress_test)

    ai = sub.add_parser("ai-analysis", help="LLM narrative report from verified metrics")
    ai.add_argument("-i", "--input", help="Portfolio CSV path")
    ai.add_argument("--provider", help="LLM provider override")
    ai.add_argument("--question", help="Optional follow-up question")
    ai.add_argument("--include-stress", action="store_true")
    ai.add_argument("--include-ml", action="store_true")
    ai.set_defaults(func=_cmd_ai_analysis)

    return parser


def _cmd_stress_test(args: argparse.Namespace) -> int:
    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    scenarios = [get_scenario(s) for s in args.scenarios]
    results = run_stress_test(df, scenarios=scenarios)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_stress_comparison(results))
    return 0


def _cmd_ai_analysis(args: argparse.Namespace) -> int:
    from creditiq.ai_engine.provider_manager import get_provider

    csv_path = _resolve_dataset(args)
    df = load_portfolio_csv(csv_path)
    portfolio_summary = analyze_portfolio(df)
    payload = build_analysis_payload(portfolio_summary=portfolio_summary)

    if args.include_stress:
        stress = run_stress_test(df, scenarios=list(PREDEFINED.values()))
        payload = build_analysis_payload(
            portfolio_summary=portfolio_summary,
            stress_results=stress,
        )

    if args.include_ml:
        from creditiq.config import MODELS_DIR

        meta_path = MODELS_DIR / "training_metadata.json"
        model_metrics = None
        if meta_path.exists():
            model_metrics = json.loads(meta_path.read_text(encoding="utf-8"))
        payload = build_analysis_payload(
            portfolio_summary=portfolio_summary,
            stress_results=payload.get("stress_results"),
            model_metrics=model_metrics,
        )

    provider = get_provider(args.provider)
    analyst = CreditRiskAnalyst(provider=provider)
    if args.question:
        response = analyst.answer_question(payload, args.question)
    else:
        response = analyst.generate_report(payload)
    print(response.content)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001 - CLI surfaces errors clearly
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())