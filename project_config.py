"""Relocatable project paths; all directory choices are relative to this file."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
NUMERICAL_DIR = RESULTS_DIR / "numerical_results"
LOGS_DIR = PROJECT_ROOT / "logs"
SOURCE_DIR = PROJECT_ROOT / "src"
PAPER_DATA_DIR = RAW_DIR / "paper"
FIELD_RAW_DIR = PAPER_DATA_DIR / "代码"
CALIBRATION_DIR = NUMERICAL_DIR / "calibration"
CACHE_DIR = PROCESSED_DIR / "dynamics_lookup_cache"


def project_path(path):
    """Resolve a caller-supplied relative path independently of the working directory."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def create_output_dirs():
    for path in (
        PROCESSED_DIR,
        CALIBRATION_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        LOGS_DIR,
        CACHE_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
