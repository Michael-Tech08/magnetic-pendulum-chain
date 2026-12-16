"""Reproducible magnetic-field audit and model fitting for the paper.

The seven source workbooks are never modified. The source values are component
magnitudes, so all fits use |Br| and |Bz|. The finite cylinder is evaluated as
a stack of circular bound-current loops; each loop uses complete elliptic
integrals and the stack is integrated by Gauss-Legendre quadrature.
"""

from __future__ import annotations

from project_config import PROJECT_ROOT, FIELD_RAW_DIR, REFERENCE_DIR, CALIBRATION_DIR

import hashlib
import json
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy import optimize, special, stats


MU0 = 4.0 * np.pi * 1.0e-7
REPO_ROOT = PROJECT_ROOT
RAW_ROOT = FIELD_RAW_DIR
REFERENCE_PATH = REFERENCE_DIR / "locked_results.json"
OUTPUT_DIR = CALIBRATION_DIR

MANUAL_CORRECTIONS = (
    {"magnet": 1, "component": "Br", "r_mm": 35.0, "z_mm": 10.0, "to_mT": 1.18},
    {"magnet": 1, "component": "Br", "r_mm": 35.0, "z_mm": 15.0, "to_mT": 1.09},
)


@dataclass
class ModelResult:
    name: str
    domain: str
    n: int
    k: int
    geometry: dict[str, float]
    moments_A_m2: np.ndarray
    magnetizations_A_m: np.ndarray | None
    predictions_mT: np.ndarray
    residuals_mT: np.ndarray
    metrics: dict[str, float]

    def serializable(self) -> dict:
        return {
            "name": self.name,
            "domain": self.domain,
            "n": self.n,
            "k": self.k,
            "geometry": self.geometry,
            "moments_A_m2": self.moments_A_m2.tolist(),
            "magnetizations_A_m": (
                None
                if self.magnetizations_A_m is None
                else self.magnetizations_A_m.tolist()
            ),
            "metrics": self.metrics,
        }


def load_reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_height(column_name: object) -> float:
    match = re.search(r"z\s*=\s*(\d+(?:\.\d+)?)", str(column_name))
    if not match:
        raise ValueError(f"Cannot parse height from {column_name!r}")
    return float(match.group(1))


def load_raw_workbooks() -> tuple[pd.DataFrame, list[dict]]:
    paths = sorted(RAW_ROOT.glob("*.xlsx"))
    if len(paths) != 7:
        raise FileNotFoundError(
            f"Expected seven source workbooks under {RAW_ROOT}; found {len(paths)}"
        )
    frames: list[pd.DataFrame] = []
    sources: list[dict] = []
    for path in paths:
        match = re.match(r"(\d)", path.name)
        if not match:
            raise ValueError(f"Cannot infer magnet number from {path.name}")
        magnet = int(match.group(1))
        sources.append(
            {
                "magnet": magnet,
                "path": str(path.relative_to(REPO_ROOT)),
                "sha256": sha256(path),
            }
        )
        workbook = pd.ExcelFile(path)
        if len(workbook.sheet_names) != 2:
            raise ValueError(f"Expected two sheets in {path.name}")
        for sheet in workbook.sheet_names:
            component = "Bz" if "Bz" in sheet else "Br" if "Br" in sheet else None
            if component is None:
                raise ValueError(f"Cannot infer component from {sheet!r}")
            wide = pd.read_excel(path, sheet_name=sheet)
            wide.columns = ["r_mm", *[parse_height(c) for c in wide.columns[1:]]]
            tidy = wide.melt(id_vars="r_mm", var_name="z_mm", value_name="raw_B_mT")
            tidy["raw_B_mT"] = pd.to_numeric(tidy["raw_B_mT"], errors="coerce")
            tidy["r_mm"] = pd.to_numeric(tidy["r_mm"], errors="raise")
            tidy["z_mm"] = pd.to_numeric(tidy["z_mm"], errors="raise")
            tidy["magnet"] = magnet
            tidy["component"] = component
            tidy["source_file"] = path.name
            tidy["source_sheet"] = sheet
            frames.append(tidy)
    data = pd.concat(frames, ignore_index=True)
    data = data[
        [
            "magnet",
            "component",
            "r_mm",
            "z_mm",
            "raw_B_mT",
            "source_file",
            "source_sheet",
        ]
    ].sort_values(["magnet", "component", "z_mm", "r_mm"], ignore_index=True)
    return data, sources


def apply_audit(data: pd.DataFrame) -> pd.DataFrame:
    audited = data.copy()
    audited["B_mT"] = audited["raw_B_mT"]
    audited["manual_correction"] = ""
    for correction in MANUAL_CORRECTIONS:
        mask = (
            (audited["magnet"] == correction["magnet"])
            & (audited["component"] == correction["component"])
            & (audited["r_mm"] == correction["r_mm"])
            & (audited["z_mm"] == correction["z_mm"])
        )
        if int(mask.sum()) != 1:
            raise AssertionError(f"Non-unique correction target: {correction}")
        old = float(audited.loc[mask, "raw_B_mT"].iloc[0])
        audited.loc[mask, "B_mT"] = correction["to_mT"]
        audited.loc[mask, "manual_correction"] = (
            f"{old:g} -> {correction['to_mT']:g} mT"
        )

    audited["is_missing"] = audited["B_mT"].isna()
    audited["robust_z"] = np.nan
    valid = audited.loc[~audited["is_missing"]]
    for _, group in valid.groupby(["component", "r_mm", "z_mm"], sort=False):
        median = float(group["B_mT"].median())
        mad = float((group["B_mT"] - median).abs().median())
        robust_z = (
            np.zeros(len(group))
            if mad == 0.0
            else np.abs(group["B_mT"].to_numpy(float) - median) / (1.4826 * mad)
        )
        audited.loc[group.index, "robust_z"] = robust_z
    audited["is_candidate_outlier"] = audited["robust_z"] > 3.5
    audited["used_for_fit"] = ~(audited["is_missing"] | audited["is_candidate_outlier"])
    audited["quality_status"] = np.select(
        [audited["is_missing"], audited["is_candidate_outlier"]],
        ["missing", "candidate_outlier"],
        default="fit",
    )
    return audited


def metric_dict(y: np.ndarray, prediction: np.ndarray, k: int) -> dict[str, float]:
    residual = y - prediction
    rss = float(residual @ residual)
    n = len(y)
    tss = float(np.sum((y - y.mean()) ** 2))
    return {
        "RSS_mT2": rss,
        "RMSE_mT": float(np.sqrt(rss / n)),
        "MAE_mT": float(np.mean(np.abs(residual))),
        "median_AE_mT": float(np.median(np.abs(residual))),
        "R2": float(1.0 - rss / tss),
        "BIC": float(n * np.log(rss / n) + k * np.log(n)),
    }


def linear_moments(
    data: pd.DataFrame, basis_per_A_m2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = data["B_mT"].to_numpy(float)
    magnet = data["magnet"].to_numpy(int)
    moments = np.empty(7)
    for number in range(1, 8):
        mask = magnet == number
        x = basis_per_A_m2[mask]
        moments[number - 1] = float((x @ y[mask]) / (x @ x))
    prediction = basis_per_A_m2 * moments[magnet - 1]
    return moments, prediction


def dipole_basis(
    data: pd.DataFrame, d_z_m: float, d_r_m: float | None = None
) -> np.ndarray:
    if d_r_m is None:
        d_r_m = d_z_m
    r = data["r_mm"].to_numpy(float) * 1.0e-3
    z = data["z_mm"].to_numpy(float) * 1.0e-3
    component = data["component"].to_numpy(str)
    depth = np.where(component == "Bz", d_z_m, d_r_m)
    q = z + depth
    denominator = (r * r + q * q) ** 2.5
    common = MU0 / (4.0 * np.pi) * 1.0e3
    br = common * np.abs(3.0 * r * q) / denominator
    bz = common * np.abs(2.0 * q * q - r * r) / denominator
    return np.where(component == "Bz", bz, br)


def fit_dipole(
    data: pd.DataFrame, name: str, domain: str, component_depths: bool
) -> ModelResult:
    y = data["B_mT"].to_numpy(float)

    def objective(depths: np.ndarray) -> float:
        basis = (
            dipole_basis(data, float(depths[0]), float(depths[1]))
            if component_depths
            else dipole_basis(data, float(depths[0]))
        )
        _, prediction = linear_moments(data, basis)
        return float(np.sum((y - prediction) ** 2))

    if component_depths:
        result = optimize.minimize(
            objective,
            x0=np.array([3.4e-3, 6.3e-3]),
            method="Nelder-Mead",
            bounds=((1.0e-5, 15.0e-3), (1.0e-5, 15.0e-3)),
            options={"xatol": 1.0e-13, "fatol": 1.0e-13, "maxiter": 10000},
        )
        d_z_m, d_r_m = map(float, result.x)
        basis = dipole_basis(data, d_z_m, d_r_m)
        k = 9
        geometry = {"d_z_mm": d_z_m * 1.0e3, "d_r_mm": d_r_m * 1.0e3}
    else:
        upper = 60.0e-3 if domain == "full" else 12.0e-3
        result = optimize.minimize_scalar(
            lambda d: objective(np.array([d])),
            bounds=(1.0e-5, upper),
            method="bounded",
            options={"xatol": 1.0e-14},
        )
        depth_m = float(result.x)
        basis = dipole_basis(data, depth_m)
        k = 8
        geometry = {"d_mm": depth_m * 1.0e3}
    moments, prediction = linear_moments(data, basis)
    return ModelResult(
        name,
        domain,
        len(data),
        k,
        geometry,
        moments,
        None,
        prediction,
        y - prediction,
        metric_dict(y, prediction, k),
    )


def cylinder_basis(
    data: pd.DataFrame,
    radius_m: float,
    thickness_m: float,
    h_z_m: float,
    h_r_m: float,
    quadrature_order: int = 96,
) -> np.ndarray:
    """Return |B_component| in mT per A m^2 of cylinder moment."""
    r = data["r_mm"].to_numpy(float) * 1.0e-3
    z = data["z_mm"].to_numpy(float) * 1.0e-3
    component = data["component"].to_numpy(str)
    gap = np.where(component == "Bz", h_z_m, h_r_m)
    point_from_center = z + gap + 0.5 * thickness_m
    nodes, weights = np.polynomial.legendre.leggauss(quadrature_order)
    source_z = 0.5 * thickness_m * nodes
    axial_weights = 0.5 * thickness_m * weights
    axial_separation = point_from_center[:, None] - source_z[None, :]
    rr = r[:, None]
    R = radius_m
    alpha2 = (R + rr) ** 2 + axial_separation**2
    beta2 = (R - rr) ** 2 + axial_separation**2
    root_alpha = np.sqrt(alpha2)
    elliptic_parameter = np.clip(4.0 * R * rr / alpha2, 0.0, 1.0 - 1.0e-15)
    K = special.ellipk(elliptic_parameter)
    E = special.ellipe(elliptic_parameter)
    bz_per_ampere = (
        MU0
        / (2.0 * np.pi * root_alpha)
        * (K + (R * R - rr * rr - axial_separation**2) / beta2 * E)
    )
    br_per_ampere = np.zeros_like(bz_per_ampere)
    off_axis = r > 1.0e-14
    br_per_ampere[off_axis, :] = (
        MU0
        * axial_separation[off_axis, :]
        / (2.0 * np.pi * rr[off_axis, :] * root_alpha[off_axis, :])
        * (
            -K[off_axis, :]
            + (R * R + rr[off_axis, :] ** 2 + axial_separation[off_axis, :] ** 2)
            / beta2[off_axis, :]
            * E[off_axis, :]
        )
    )
    bz_per_M = np.sum(bz_per_ampere * axial_weights, axis=1)
    br_per_M = np.sum(br_per_ampere * axial_weights, axis=1)
    volume = np.pi * radius_m**2 * thickness_m
    component_field_T = np.where(component == "Bz", np.abs(bz_per_M), np.abs(br_per_M))
    return component_field_T / volume * 1.0e3


def cylinder_result_from_geometry(
    data: pd.DataFrame,
    name: str,
    k: int,
    radius_mm: float,
    thickness_mm: float,
    h_z_mm: float,
    h_r_mm: float,
    quadrature_order: int = 160,
) -> ModelResult:
    basis = cylinder_basis(
        data,
        radius_mm * 1.0e-3,
        thickness_mm * 1.0e-3,
        h_z_mm * 1.0e-3,
        h_r_mm * 1.0e-3,
        quadrature_order,
    )
    moments, prediction = linear_moments(data, basis)
    y = data["B_mT"].to_numpy(float)
    volume = np.pi * (radius_mm * 1.0e-3) ** 2 * (thickness_mm * 1.0e-3)
    geometry = {
        "R_mm": radius_mm,
        "t_mm": thickness_mm,
        "h_z_mm": h_z_mm,
        "h_r_mm": h_r_mm,
        "d_z_mm": h_z_mm + 0.5 * thickness_mm,
        "d_r_mm": h_r_mm + 0.5 * thickness_mm,
        "volume_m3": volume,
    }
    return ModelResult(
        name,
        "full",
        len(data),
        k,
        geometry,
        moments,
        moments / volume,
        prediction,
        y - prediction,
        metric_dict(y, prediction, k),
    )


def optimize_cylinder_geometry(
    data: pd.DataFrame,
    mode: str,
    start_mm: Iterable[float],
    fixed_t_mm: float | None = None,
    quadrature_order: int = 64,
) -> np.ndarray:
    y = data["B_mT"].to_numpy(float)
    if mode == "fixed_t_shared_gap":
        bounds = ((8.0, 16.0), (0.001, 6.0))
    elif mode == "free_t_shared_gap":
        bounds = ((8.0, 16.0), (0.3, 4.0), (0.001, 6.0))
    elif mode == "profile_component_gaps":
        bounds = ((8.0, 16.0), (0.001, 6.0), (0.001, 6.0))
    else:
        raise ValueError(mode)

    def unpack(theta: np.ndarray) -> tuple[float, float, float, float]:
        if mode == "fixed_t_shared_gap":
            R, h = theta
            assert fixed_t_mm is not None
            return float(R), float(fixed_t_mm), float(h), float(h)
        if mode == "free_t_shared_gap":
            R, t, h = theta
            return float(R), float(t), float(h), float(h)
        R, h_z, h_r = theta
        assert fixed_t_mm is not None
        return float(R), float(fixed_t_mm), float(h_z), float(h_r)

    def objective(theta: np.ndarray) -> float:
        R, t, h_z, h_r = unpack(theta)
        basis = cylinder_basis(
            data,
            R * 1.0e-3,
            t * 1.0e-3,
            h_z * 1.0e-3,
            h_r * 1.0e-3,
            quadrature_order,
        )
        _, prediction = linear_moments(data, basis)
        return float(np.sum((y - prediction) ** 2))

    result = optimize.minimize(
        objective,
        x0=np.asarray(list(start_mm), dtype=float),
        method="Nelder-Mead",
        bounds=bounds,
        options={"xatol": 2.0e-7, "fatol": 1.0e-8, "maxiter": 2500},
    )
    if not result.success:
        raise RuntimeError(f"{mode} optimization failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def fit_cylinder_models(data: pd.DataFrame, reference: dict) -> dict[str, ModelResult]:
    fixed_theta = optimize_cylinder_geometry(
        data, "fixed_t_shared_gap", (12.0, 1.0), fixed_t_mm=1.0
    )
    fixed = cylinder_result_from_geometry(
        data,
        "full_fixed_thickness_shared_gap_cylinder",
        9,
        float(fixed_theta[0]),
        1.0,
        float(fixed_theta[1]),
        float(fixed_theta[1]),
    )
    shared_theta = optimize_cylinder_geometry(
        data,
        "free_t_shared_gap",
        (float(fixed_theta[0]), 2.0, float(fixed_theta[1])),
    )
    shared = cylinder_result_from_geometry(
        data,
        "full_free_thickness_shared_gap_cylinder",
        10,
        float(shared_theta[0]),
        float(shared_theta[1]),
        float(shared_theta[2]),
        float(shared_theta[2]),
    )
    ref = reference["preferred_cylinder"]
    preferred = cylinder_result_from_geometry(
        data,
        "full_component_gap_free_thickness_cylinder",
        11,
        float(ref["R_mm"]),
        float(ref["t_mm"]),
        float(ref["h_z_mm"]),
        float(ref["h_r_mm"]),
    )
    return {fixed.name: fixed, shared.name: shared, preferred.name: preferred}


def conditional_cr1_halfwidths(data: pd.DataFrame, model: ModelResult) -> np.ndarray:
    """CR1 95% intervals conditional on geometry; clusters are component-z curves."""
    magnet = data["magnet"].to_numpy(int)
    basis = model.predictions_mT / model.moments_A_m2[magnet - 1]
    halfwidths = np.empty(7)
    for number in range(1, 8):
        mask = magnet == number
        subset = data.loc[mask, ["component", "z_mm"]].copy()
        x = basis[mask]
        e = model.residuals_mT[mask]
        subset["xe"] = x * e
        scores = subset.groupby(["component", "z_mm"], sort=False)["xe"].sum()
        G = len(scores)
        N = len(subset)
        correction = G / (G - 1.0) * (N - 1.0) / (N - 1.0)
        variance = (
            (1.0 / float(x @ x)) ** 2
            * float(scores.to_numpy() @ scores.to_numpy())
            * correction
        )
        halfwidths[number - 1] = stats.t.ppf(0.975, G - 1) * np.sqrt(variance)
    return halfwidths


def local_quadratic_peak(r_mm: np.ndarray, field_mT: np.ndarray) -> tuple[float, float]:
    index = int(np.nanargmax(field_mT))
    if index == 0 or index == len(field_mT) - 1:
        return float(r_mm[index]), float(field_mT[index])
    indices = np.array([index - 1, index, index + 1])
    coefficients = np.polyfit(r_mm[indices], field_mT[indices], 2)
    peak_r = float(-coefficients[1] / (2.0 * coefficients[0]))
    return peak_r, float(np.polyval(coefficients, peak_r))


def summarize_observed_fields(audited: pd.DataFrame) -> dict:
    valid = audited.loc[~audited["is_missing"]]
    rows: list[dict] = []
    for (magnet, component, z_mm), group in valid.groupby(
        ["magnet", "component", "z_mm"], sort=True
    ):
        ordered = group.sort_values("r_mm")
        peak_r, peak_B = local_quadratic_peak(
            ordered["r_mm"].to_numpy(float),
            ordered["B_mT"].to_numpy(float),
        )
        center = ordered.loc[ordered["r_mm"] == 0.0, "B_mT"]
        rows.append(
            {
                "magnet": int(magnet),
                "component": component,
                "z_mm": float(z_mm),
                "peak_r_mm": peak_r,
                "peak_B_mT": peak_B,
                "center_B_mT": None if center.empty else float(center.iloc[0]),
            }
        )
    peaks = pd.DataFrame(rows)
    bz0 = peaks.query("component == 'Bz' and z_mm == 0")
    br0 = peaks.query("component == 'Br' and z_mm == 0")
    br_by_z = (
        peaks.query("component == 'Br'")
        .groupby("z_mm")["peak_r_mm"]
        .mean()
        .sort_index()
    )
    bz20 = peaks.query("component == 'Bz' and z_mm == 20")["center_B_mT"]
    br20 = peaks.query("component == 'Br' and z_mm == 20")["peak_B_mT"]
    summary = {
        "surface_Bz_peak_mean_mT": float(bz0["peak_B_mT"].mean()),
        "surface_Bz_peak_sample_sd_mT": float(bz0["peak_B_mT"].std(ddof=1)),
        "surface_Bz_peak_radius_mean_mm": float(bz0["peak_r_mm"].mean()),
        "surface_Bz_peak_radius_sample_sd_mm": float(bz0["peak_r_mm"].std(ddof=1)),
        "surface_Bz_peak_to_center_mean": float(
            (bz0["peak_B_mT"] / bz0["center_B_mT"]).mean()
        ),
        "surface_Bz_peak_to_center_sample_sd": float(
            (bz0["peak_B_mT"] / bz0["center_B_mT"]).std(ddof=1)
        ),
        "surface_Br_peak_mean_mT": float(br0["peak_B_mT"].mean()),
        "surface_Br_peak_sample_sd_mT": float(br0["peak_B_mT"].std(ddof=1)),
        "surface_Br_peak_radius_mean_mm": float(br0["peak_r_mm"].mean()),
        "surface_Br_peak_radius_sample_sd_mm": float(br0["peak_r_mm"].std(ddof=1)),
        "Br_peak_radius_by_height_mm": {
            str(int(z)): float(value) for z, value in br_by_z.items()
        },
        "z20_Bz_center_range_mT": [float(bz20.min()), float(bz20.max())],
        "z20_Bz_center_CV_percent": float(100.0 * bz20.std(ddof=1) / bz20.mean()),
        "z20_Br_peak_range_mT": [float(br20.min()), float(br20.max())],
        "z20_Br_peak_CV_percent": float(100.0 * br20.std(ddof=1) / br20.mean()),
    }
    return {"summary": summary, "peaks": rows}


def profile_likelihood(
    data: pd.DataFrame, preferred: ModelResult, quick: bool
) -> pd.DataFrame:
    base = np.arange(0.4, 2.81, 0.2) if quick else np.arange(0.30, 3.01, 0.05)
    thickness_grid = np.unique(
        np.round(
            np.concatenate([base, [0.60, 2.45, preferred.geometry["t_mm"]]]),
            8,
        )
    )
    rows = []
    for thickness in thickness_grid:
        start = (
            preferred.geometry["R_mm"],
            max(0.001, preferred.geometry["d_z_mm"] - 0.5 * thickness),
            max(0.001, preferred.geometry["d_r_mm"] - 0.5 * thickness),
        )
        theta = optimize_cylinder_geometry(
            data,
            "profile_component_gaps",
            start,
            fixed_t_mm=float(thickness),
            quadrature_order=48 if quick else 64,
        )
        model = cylinder_result_from_geometry(
            data,
            "profile",
            10,
            float(theta[0]),
            float(thickness),
            float(theta[1]),
            float(theta[2]),
            quadrature_order=96,
        )
        row = {
            "t_mm": float(thickness),
            "R_mm": float(theta[0]),
            "h_z_mm": float(theta[1]),
            "h_r_mm": float(theta[2]),
            "d_z_mm": float(theta[1] + 0.5 * thickness),
            "d_r_mm": float(theta[2] + 0.5 * thickness),
            "RSS_mT2": model.metrics["RSS_mT2"],
        }
        for index, moment in enumerate(model.moments_A_m2, 1):
            row[f"m{index}_A_m2"] = float(moment)
            row[f"M{index}_kA_m"] = float(model.magnetizations_A_m[index - 1] / 1.0e3)
        rows.append(row)
    profile = pd.DataFrame(rows).sort_values("t_mm", ignore_index=True)
    rss_min = min(preferred.metrics["RSS_mT2"], float(profile["RSS_mT2"].min()))
    profile["minus2_delta_log_likelihood"] = len(data) * np.log(
        profile["RSS_mT2"] / rss_min
    )
    profile["within_95"] = profile["minus2_delta_log_likelihood"] <= stats.chi2.ppf(
        0.95, 1
    )
    return profile


def compare_reference_values(
    audited: pd.DataFrame,
    models: dict[str, ModelResult],
    reference: dict,
    observed: dict,
    conditional_halfwidths: np.ndarray,
) -> list[dict]:
    checks: list[dict] = []

    def check(label: str, actual: float, expected: float, atol: float) -> None:
        difference = abs(actual - expected)
        checks.append(
            {
                "label": label,
                "actual": actual,
                "expected": expected,
                "abs_difference": difference,
                "tolerance": atol,
                "passed": bool(difference <= atol),
            }
        )

    audit = reference["data_audit"]
    check("table cells", len(audited), audit["table_cells"], 0)
    check(
        "valid measurements",
        int((~audited["is_missing"]).sum()),
        audit["valid_measurements"],
        0,
    )
    check(
        "candidate outliers",
        int(audited["is_candidate_outlier"].sum()),
        audit["candidate_outliers"],
        0,
    )
    check(
        "fit measurements",
        int(audited["used_for_fit"].sum()),
        audit["unflagged_fit_measurements"],
        0,
    )
    surface_map = {
        "surface_Bz_peak_mean_mT": "Bz_peak_mean_mT",
        "surface_Bz_peak_sample_sd_mT": "Bz_peak_sample_sd_mT",
        "surface_Bz_peak_radius_mean_mm": "Bz_peak_radius_mean_mm",
        "surface_Bz_peak_radius_sample_sd_mm": "Bz_peak_radius_sample_sd_mm",
        "surface_Bz_peak_to_center_mean": "Bz_peak_to_center_mean",
        "surface_Bz_peak_to_center_sample_sd": "Bz_peak_to_center_sample_sd",
        "surface_Br_peak_mean_mT": "Br_peak_mean_mT",
        "surface_Br_peak_sample_sd_mT": "Br_peak_sample_sd_mT",
        "surface_Br_peak_radius_mean_mm": "Br_peak_radius_mean_mm",
        "surface_Br_peak_radius_sample_sd_mm": "Br_peak_radius_sample_sd_mm",
    }
    for actual_key, expected_key in surface_map.items():
        check(
            actual_key,
            observed["summary"][actual_key],
            reference["surface_results"][expected_key],
            7.0e-4,
        )
    for key, result in models.items():
        if key not in reference["models"]:
            continue
        ref = reference["models"][key]
        for metric, tolerance in [
            ("RMSE_mT", 1.0e-5),
            ("MAE_mT", 1.0e-4),
            ("R2", 5.0e-7),
            ("BIC", 2.0e-3),
        ]:
            check(
                f"{key} {metric}",
                result.metrics[metric],
                ref[metric],
                tolerance,
            )
    preferred = models["full_component_gap_free_thickness_cylinder"]
    for index, row in enumerate(reference["preferred_cylinder"]["magnets"]):
        check(
            f"magnet {index + 1} moment",
            preferred.moments_A_m2[index],
            row["m_A_m2"],
            7.0e-7,
        )
        check(
            f"magnet {index + 1} conditional CR1 halfwidth",
            conditional_halfwidths[index],
            row["m_halfwidth95_A_m2"],
            7.0e-7,
        )
    return checks


def write_outputs(
    audited: pd.DataFrame,
    fit_data: pd.DataFrame,
    sources: list[dict],
    models: dict[str, ModelResult],
    reference: dict,
    observed: dict,
    profile: pd.DataFrame,
    conditional_halfwidths: np.ndarray,
    validation_checks: list[dict],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audited.to_csv(
        OUTPUT_DIR / "tidy_measurements.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audited.loc[audited["is_candidate_outlier"]].to_csv(
        OUTPUT_DIR / "candidate_outliers.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audited.loc[audited["is_missing"]].to_csv(
        OUTPUT_DIR / "missing_values.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(observed["peaks"]).to_csv(
        OUTPUT_DIR / "observed_peak_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    profile.to_csv(OUTPUT_DIR / "thickness_profile_likelihood.csv", index=False)
    predictions = fit_data[
        ["magnet", "component", "r_mm", "z_mm", "B_mT", "quality_status"]
    ].copy()
    for key, model in models.items():
        if model.n == len(fit_data):
            predictions[f"prediction_{key}_mT"] = model.predictions_mT
            predictions[f"residual_{key}_mT"] = model.residuals_mT
    predictions.to_csv(
        OUTPUT_DIR / "model_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    coefficients = []
    for key, model in models.items():
        for number, moment in enumerate(model.moments_A_m2, 1):
            coefficients.append(
                {
                    "model": key,
                    "domain": model.domain,
                    "magnet": number,
                    "m_A_m2": float(moment),
                    "M_kA_m": (
                        np.nan
                        if model.magnetizations_A_m is None
                        else float(model.magnetizations_A_m[number - 1] / 1.0e3)
                    ),
                    **model.geometry,
                }
            )
    pd.DataFrame(coefficients).to_csv(
        OUTPUT_DIR / "all_model_coefficients.csv", index=False
    )
    payload = {
        "provenance": {
            "generated_by": str(Path(__file__).relative_to(REPO_ROOT)),
            "source_workbooks": sources,
            "locked_reference": str(REFERENCE_PATH.relative_to(REPO_ROOT)),
            "component_sign_limitation": (
                "Source tables contain magnitudes only; fits use |Br| and |Bz|."
            ),
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "data_audit": {
            "table_cells": len(audited),
            "valid_measurements": int((~audited["is_missing"]).sum()),
            "missing_measurements": int(audited["is_missing"].sum()),
            "candidate_outliers": int(audited["is_candidate_outlier"].sum()),
            "unflagged_fit_measurements": int(audited["used_for_fit"].sum()),
            "candidate_outliers_by_magnet": {
                str(k): int(v)
                for k, v in audited.groupby("magnet")["is_candidate_outlier"]
                .sum()
                .items()
            },
            "missing_by_magnet": {
                str(k): int(v)
                for k, v in audited.groupby("magnet")["is_missing"].sum().items()
            },
            "manual_corrections": reference["data_audit"]["manual_corrections"],
        },
        "observed_field_summary": observed["summary"],
        "models": {key: model.serializable() for key, model in models.items()},
        "preferred_conditional_CR1_halfwidth95_A_m2": (conditional_halfwidths.tolist()),
        "uncertainty_reference": reference["uncertainty"],
        "damping_reference": reference["damping"],
        "validation_checks": validation_checks,
    }
    (OUTPUT_DIR / "calibration_parameters.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run_analysis(quick_profile: bool = False) -> dict:
    reference = load_reference()
    raw, sources = load_raw_workbooks()
    audited = apply_audit(raw)
    fit_data = audited.loc[audited["used_for_fit"]].copy().reset_index(drop=True)
    far_data = (
        fit_data.loc[np.hypot(fit_data["r_mm"], fit_data["z_mm"]) >= 25.0]
        .copy()
        .reset_index(drop=True)
    )
    full_dipole = fit_dipole(fit_data, "full_shared_depth_dipole", "full", False)
    far_common = fit_dipole(far_data, "far_shared_depth_dipole", "far", False)
    far_component = fit_dipole(far_data, "far_component_depth_dipole", "far", True)
    cylinder_models = fit_cylinder_models(fit_data, reference)
    models = {
        full_dipole.name: full_dipole,
        far_common.name: far_common,
        far_component.name: far_component,
        **cylinder_models,
    }
    preferred = models["full_component_gap_free_thickness_cylinder"]
    halfwidths = conditional_cr1_halfwidths(fit_data, preferred)
    observed = summarize_observed_fields(audited)
    profile = profile_likelihood(fit_data, preferred, quick_profile)
    checks = compare_reference_values(audited, models, reference, observed, halfwidths)
    write_outputs(
        audited,
        fit_data,
        sources,
        models,
        reference,
        observed,
        profile,
        halfwidths,
        checks,
    )
    return {
        "reference": reference,
        "audited": audited,
        "fit_data": fit_data,
        "far_data": far_data,
        "models": models,
        "observed": observed,
        "profile": profile,
        "conditional_halfwidths": halfwidths,
        "checks": checks,
    }
