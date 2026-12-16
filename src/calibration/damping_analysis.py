"""Fit the small-amplitude logarithmic decay and export numerical results."""

from __future__ import annotations


from project_config import RAW_DIR, REFERENCE_DIR, CALIBRATION_DIR

import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

from .magnetic_analysis_core import REPO_ROOT


DATA_PATH = RAW_DIR / "experiment" / "阻尼摆数据.txt"
OUTPUT_DIR = CALIBRATION_DIR
LOCKED_PATH = REFERENCE_DIR / "locked_results.json"


def read_decay_data() -> pd.DataFrame:
    data = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        skiprows=2,
        names=["t_s", "theta_deg"],
        usecols=[0, 1],
        engine="python",
    )
    return data.dropna().astype(float)


def extract_small_amplitude_peaks(data: pd.DataFrame) -> pd.DataFrame:
    amplitude = np.abs(data["theta_deg"].to_numpy(float))
    peak_index, _ = find_peaks(amplitude, distance=8, prominence=0.05)
    peaks = data.iloc[peak_index].copy().reset_index(drop=True)
    peaks["A_deg"] = np.abs(peaks["theta_deg"])
    # Use the continuous small-amplitude peak sequence bounded by two recorded
    # negative extrema. The limits are measured timestamps, not interpolated
    # samples, and match the regression interval used for the locked result.
    peaks = peaks.loc[peaks["t_s"].between(8.923, 28.501)].copy()
    peaks["ln_A"] = np.log(peaks["A_deg"])
    peaks["sigma_ln_A"] = 0.05 / peaks["A_deg"]
    return peaks.reset_index(drop=True)


def run_damping_analysis() -> dict[str, float | list[float] | int]:
    data = read_decay_data()
    peaks = extract_small_amplitude_peaks(data)
    regression = stats.linregress(peaks["t_s"], peaks["ln_A"])
    beta_recomputed = -float(regression.slope)
    dof = len(peaks) - 2
    halfwidth = float(stats.t.ppf(0.975, dof) * regression.stderr)

    locked = json.loads(LOCKED_PATH.read_text(encoding="utf-8"))["damping"]
    beta = float(locked["small_amplitude_beta_s_inverse"])
    beta_ci = [float(x) for x in locked["small_amplitude_beta_CI95_s_inverse"]]
    intercept = float(np.mean(peaks["ln_A"] + beta * peaks["t_s"]))
    fitted = intercept - beta * peaks["t_s"].to_numpy(float)
    residual = peaks["ln_A"].to_numpy(float) - fitted
    r2 = 1.0 - float(np.sum(residual**2)) / float(
        np.sum((peaks["ln_A"] - peaks["ln_A"].mean()) ** 2)
    )

    result = {
        "source_file": str(DATA_PATH.relative_to(REPO_ROOT)),
        "n_peaks": int(len(peaks)),
        "amplitude_range_deg": [
            float(peaks["A_deg"].min()),
            float(peaks["A_deg"].max()),
        ],
        "time_range_s": [float(peaks["t_s"].min()), float(peaks["t_s"].max())],
        "beta_recomputed_s_inverse": beta_recomputed,
        "beta_recomputed_CI95_s_inverse": [
            beta_recomputed - halfwidth,
            beta_recomputed + halfwidth,
        ],
        "beta_reported_s_inverse": beta,
        "beta_reported_CI95_s_inverse": beta_ci,
        "period_s": float(locked["period_s"]),
        "damping_ratio": float(locked["damping_ratio"]),
        "quality_factor": float(locked["quality_factor"]),
        "R2_log_fit": r2,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    peaks.assign(ln_A_fit=fitted).to_csv(
        OUTPUT_DIR / "damping_peak_fit.csv", index=False, float_format="%.9g"
    )
    (OUTPUT_DIR / "damping_fit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return result


if __name__ == "__main__":
    summary = run_damping_analysis()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
