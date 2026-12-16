"""Run magnetic-field and damping fits and export numerical tables."""

from __future__ import annotations

from project_config import PROJECT_ROOT

import argparse
import sys

sys.path.insert(0, str(PROJECT_ROOT))
from src.calibration.magnetic_analysis_core import run_analysis
from src.calibration.damping_analysis import run_damping_analysis
from src.calibration.tables import generate_tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick-profile",
        action="store_true",
        help="Use a coarse thickness grid for development only.",
    )
    args = parser.parse_args()
    results = run_analysis(quick_profile=args.quick_profile)
    generate_tables(results)
    damping = run_damping_analysis()
    audited = results["audited"]
    print(
        f"Audit: {len(audited)} table cells; "
        f"{int((~audited.is_missing).sum())} valid; "
        f"{int(audited.is_candidate_outlier.sum())} candidates; "
        f"{int(audited.used_for_fit.sum())} fitted."
    )
    for key, model in results["models"].items():
        print(
            f"{key}: n={model.n}, k={model.k}, "
            f"RMSE={model.metrics['RMSE_mT']:.6f} mT, "
            f"R2={model.metrics['R2']:.7f}, "
            f"BIC={model.metrics['BIC']:.4f}"
        )
    print(
        "Damping: "
        f"n_peaks={damping['n_peaks']}, "
        f"beta={damping['beta_reported_s_inverse']:.8f} s^-1, "
        f"R2_log={damping['R2_log_fit']:.6f}"
    )


if __name__ == "__main__":
    main()
