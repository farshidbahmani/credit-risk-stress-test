# CreditIQ – Credit Risk Intelligence Engine

Modular Python engine for **portfolio credit risk** (PD / LGD / EAD / EL), **default prediction ML**, **macro stress testing**, and **multi-provider LLM reporting**. Runs locally via CLI.

> **Synthetic data only:** Generated datasets are artificial and must not be presented as real bank data. Stress sensitivities and macro links are **illustrative**, not regulatory models.

## Architecture

```
creditiq/
├── data/                    # raw, processed, synthetic
├── risk_engine/             # PD, LGD, EAD, EL, portfolio metrics
├── ml_engine/               # preprocessing, training, SHAP
├── stress_testing/          # scenarios, macro shocks, stressed EL
├── ai_engine/               # provider adapters + analyst
├── models/                    # saved pipelines (created on train)
├── reports/                 # predictions, SHAP plots
├── main.py                  # CLI
└── config.py
```

## Core formulas

| Component | Formula / rule |
|-----------|----------------|
| **EAD** | `outstanding_balance + CCF × undrawn_commitment` |
| **LGD** | `1 − recovery_rate` (+ optional recovery cost) |
| **EL** | `PD × LGD × EAD` |
| **Stress PD** | `σ(logit(PD) + Δlog_odds)` where Δ comes from macro vs baseline (`MacroSensitivity`) |

**PD:** External, calibrated model probability, or validated score — all in \([0,1]\). ML outputs are labeled `pd_predicted` and passed through the same validation.

**Imbalanced defaults:** Accuracy alone is misleading; use ROC-AUC, PR-AUC, recall, and calibration (see `evaluate-model`).

## Installation

```bash
cd credit-risk-stress-test
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

## Configuration

Set provider via `.env` (see `.env.example`):

- `AI_PROVIDER` — `openai`, `anthropic`, `gemini`, `nvidia`, `deepseek`, `ollama`
- Provider API keys and `AI_MODEL`, `AI_REQUEST_TIMEOUT`
- `RANDOM_SEED`, `SYNTHETIC_N_OBSERVATIONS`, risk thresholds

## CLI usage

```bash
# Phase 1 – data & portfolio
python -m creditiq.main generate-data
python -m creditiq.main generate-data -n 5000 --seed 123
python -m creditiq.main analyze-portfolio
python -m creditiq.main analyze-portfolio --json

# Phase 2 – ML
python -m creditiq.main train-model
python -m creditiq.main evaluate-model
python -m creditiq.main predict -o creditiq/reports/pd_predictions.csv
python -m creditiq.main explain --sample-size 300 --loan-index 0

# Phase 3 – stress
python -m creditiq.main stress-test
python -m creditiq.main stress-test --scenarios baseline adverse severe --json

# Phase 4 – LLM (requires configured provider)
python -m creditiq.main ai-analysis --include-stress --include-ml
python -m creditiq.main ai-analysis --question "Which industries drive EL?"
```

The AI analyst receives **only** JSON from Python engines and is instructed not to invent figures.

## Testing

```bash
pytest
```

## Multi-LLM design

`ai_engine/providers/base.py` defines a common `complete()` contract. `provider_manager.get_provider()` reads `AI_PROVIDER` and returns the adapter. Swap providers without changing `CreditRiskAnalyst` or risk math.

## Project status

| Phase | Scope | Status |
|-------|--------|--------|
| 1 | Risk engine + synthetic data | Complete |
| 2 | ML train/eval/SHAP | Complete |
| 3 | Stress testing | Complete |
| 4 | Multi-LLM analyst | Complete |

## License

For portfolio and learning use; not a substitute for internal validation or regulatory approval.