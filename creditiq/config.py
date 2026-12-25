"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project paths (creditiq package root)
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

DATA_DIR = PACKAGE_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
REPORTS_DIR = PACKAGE_ROOT / "reports"
MODELS_DIR = PACKAGE_ROOT / "models"

for _path in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    REPORTS_DIR,
    MODELS_DIR,
):
    _path.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))

# Synthetic dataset defaults
SYNTHETIC_N_OBSERVATIONS: int = int(os.getenv("SYNTHETIC_N_OBSERVATIONS", "10000"))
DEFAULT_SYNTHETIC_FILENAME: str = "synthetic_credit_portfolio.csv"

# Portfolio / risk thresholds
HIGH_RISK_PD_THRESHOLD: float = float(os.getenv("HIGH_RISK_PD_THRESHOLD", "0.10"))
CONCENTRATION_WARNING_PCT: float = float(
    os.getenv("CONCENTRATION_WARNING_PCT", "0.25")
)

# PD validation bounds
PD_MIN: float = 0.0
PD_MAX: float = 1.0

# LGD / recovery bounds
LGD_MIN: float = 0.0
LGD_MAX: float = 1.0
RECOVERY_RATE_MIN: float = 0.0
RECOVERY_RATE_MAX: float = 1.0

# EAD
CCF_MIN: float = 0.0
CCF_MAX: float = 1.0