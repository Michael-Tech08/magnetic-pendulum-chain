# -*- coding: utf-8 -*-
"""Three-pendulum finite-cylinder dynamics and Tracker observation analysis.

The shared magnetic energy supplies equilibrium, Hessian and nonlinear torques.
Modal identification determines the coupling scale. Tracker observations are
converted using the configured origin geometry. Uncertainty calculations use
the configured magnetization distributions, ruler resolution and random seed.
Time is in seconds, angles in radians internally and degrees in figures.
"""

from __future__ import annotations

from src.visualization.style import save_figure as export_figure

from project_config import PAPER_DATA_DIR, FIGURES_DIR, CACHE_DIR

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, least_squares
from scipy.signal import savgol_filter, medfilt, find_peaks, periodogram

# 0. USER / PROJECT CONFIGURATION

ROOT = PAPER_DATA_DIR
CODE_DIR = ROOT / "代码"
OUT_DIR = FIGURES_DIR / "chain_three_backend"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORE_CANDIDATES = [
    CODE_DIR / "cylinder_chain.py",
    Path(__file__).resolve().parent / "cylinder_chain.py",
    (PAPER_DATA_DIR / "代码" / "cylinder_chain.py"),
]

FILE_CANDIDATES = {
    3: [
        CODE_DIR / "3个磁铁的摆动视频3号磁铁运动数据.txt",
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频3号磁铁运动数据.txt"),
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频3号磁铁运动数据(1).txt"),
    ],
    4: [
        CODE_DIR / "3个磁铁的摆动视频4号磁铁运动数据.txt",
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频4号磁铁运动数据.txt"),
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频4号磁铁运动数据(1).txt"),
    ],
    5: [
        CODE_DIR / "3个磁铁的摆动视频5号磁铁运动数据.txt",
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频5号磁铁运动数据.txt"),
        (PAPER_DATA_DIR / "代码" / "3个磁铁的摆动视频5号磁铁运动数据(1).txt"),
    ],
}

# Physical order along the chain, left -> right.
SITE_ORDER = [3, 4, 5]
PLOT_ORDER = [5, 4, 3]  # propagation narrative in the figure
RELEASE_SITE = 5

# If a Tracker axis is independently known to have the opposite angular sign,
# change that site's sign here.  Do NOT choose signs by minimizing RMSE.
TRACKER_SIGN = {3: +1.0, 4: +1.0, 5: +1.0}

# Geometry and fixed calibrated parameters.
A = 0.060  # m, confirmed current N=3 experiment
R_MAG = 0.0125  # m
T_MAG = 0.003  # m
L_EFFECTIVE = 0.200  # m
I_EFF = 4.1889134045262037e-4  # kg m^2
BETA = 0.05997938  # s^-1
C_ROT = 2.0 * I_EFF * BETA
K_G = 2.906691060e-2  # N m/rad

M_KA_M = {3: 447.5570, 4: 434.1561, 5: 451.2323}
M_VALUES = np.array([M_KA_M[i] for i in SITE_ORDER], dtype=float) * 1e3
EPS_VALUES = np.array([+1.0, -1.0, +1.0], dtype=float)

# Finite-cylinder lookup.  81 points over +/-22 deg reproduces the rigorous v10
# setting; only exact d=60 and 120 mm slices are built for this N=3 calculation.
THETA_MAX_DEG = 22.0
THETA_GRID_N = 81
QUAD_N_R = 8
QUAD_N_PHI = 16

# Higher-order direct quadrature for numerical audit only.
AUDIT_QUAD_N_R = 10
AUDIT_QUAD_N_PHI = 20
AUDIT_N_TRAJECTORY_STATES = 5
AUDIT_FD_STEP_DEG = 0.025

# Experiment processing.
TAIL_EQUILIBRIUM_DURATION = 8.0
SG_WINDOW = 7
SG_POLY = 3
SPIKE_RESIDUAL_DEG = 4.0
SPIKE_OMEGA_DEG_S = 180.0
EXP_SCATTER_EVERY = 2

# Release is determined automatically from the released magnet turning point.
RELEASE_SEARCH_WINDOW_S = (2.60, 3.45)
SET_INITIAL_VELOCITY_ZERO = True  # experimental protocol: released from rest

# Theory integration and reporting windows.
PLOT_TMAX = 2.40
LONG_DIAGNOSTIC_TMAX = 4.0
METRIC_WINDOWS = [0.75, 1.50, 3.00]
SOLVER_MAX_STEP = 0.0025
SOLVER_RTOL = 2e-10
SOLVER_ATOL = 2e-12

# First-wave turning-time definition: first significant extremum in the
# response relative to the release-state level.  This avoids the misleading
# 5-sigma "instantaneous long-range response" definition.
TURNING_SEARCH_TMAX = 1.30
TURNING_MIN_PROMINENCE_DEG = 0.75
TURNING_REL_PROMINENCE = 0.12
TURNING_MIN_DISTANCE_S = 0.14

# Spectrum: use a long single Hann window.  Zero-padding makes the curve smooth,
# but the printed physical resolution remains approximately 1 / T_window.
SPECTRUM_TMIN = 0.50
SPECTRUM_TMAX = 16.0
SPECTRUM_NFFT = 16384
SPECTRUM_FMIN = 0.7
SPECTRUM_FMAX = 2.7

# Optional joint damped-mode estimator.  It is reported as an experimental
# frequency estimator, NOT used to fit the dynamic theory curve.
DO_JOINT_FREQUENCY_FIT = True
JOINT_FIT_TMIN = 0.50
JOINT_FIT_TMAX = 15.5

# Plot a secondary local-Hessian reference curve only in the diagnostics figure.
# The main figure remains full nonlinear finite-cylinder theory only.
SHOW_LOCAL_HESSIAN_REFERENCE = True

# 1. COMMON HELPERS


def choose_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "None of these files exists:\n" + "\n".join(map(str, candidates))
    )


def import_finite_cylinder_core():
    path = choose_existing(CORE_CANDIDATES).resolve()
    # Import with the file's stable module name.  This matters for Numba's
    # on-disk cache: a synthetic one-off module name can make cached kernels
    # impossible to reload in a later Python process.
    module_name = path.stem
    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    import importlib

    mod = importlib.import_module(module_name)

    # Keep cache in the same project-wide location as the paper figures.
    mod.CACHE_DIR = CACHE_DIR
    mod.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return mod, path


CORE, CORE_PATH = import_finite_cylinder_core()


def set_ns_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.labelsize": 9.1,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.82,
            "lines.linewidth": 1.35,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "xtick.major.width": 0.72,
            "ytick.major.width": 0.72,
            "xtick.minor.width": 0.52,
            "ytick.minor.width": 0.52,
            "xtick.major.size": 3.1,
            "ytick.major.size": 3.1,
            "xtick.minor.size": 1.7,
            "ytick.minor.size": 1.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "axes.unicode_minus": False,
        }
    )


SITE_COLOR = {5: "#B44D4D", 4: "#C78D31", 3: "#3F718F"}
THEORY_COLOR = "#151515"
LOCAL_REF_COLOR = "#777777"
ZERO_COLOR = "#A8A8A8"


def panel_label(ax, label: str, x=-0.095, y=1.035):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.2,
        fontweight="bold",
        clip_on=False,
    )


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.minorticks_on()


# 2. TRACKER DATA I/O / CLEANING


def decode_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def load_tracker_txt(path: Path, sign: float) -> pd.DataFrame:
    num_re = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
    rows = []
    for line in decode_text(path).splitlines():
        vals = num_re.findall(line)
        if len(vals) < 2:
            continue
        t = float(vals[0])
        th = sign * float(vals[1])
        om = sign * float(vals[2]) if len(vals) >= 3 else np.nan
        rows.append((t, th, om))

    df = pd.DataFrame(rows, columns=["t", "theta_raw_deg", "omega_tracker_deg_s"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["t", "theta_raw_deg"])
    df = df.sort_values("t").drop_duplicates("t", keep="first").reset_index(drop=True)
    if len(df) < 100:
        raise ValueError(f"Too few samples in {path}")
    dt = np.diff(df["t"].to_numpy())
    dt = dt[dt > 0]
    df.attrs["dt_median"] = float(np.median(dt))
    df.attrs["fs"] = float(1.0 / np.median(dt))
    df.attrs["path"] = str(path)
    return df


def local_mad(x: np.ndarray, k: int = 9) -> np.ndarray:
    if k % 2 == 0:
        k += 1
    med = medfilt(x, kernel_size=k)
    mad = medfilt(np.abs(x - med), kernel_size=k)
    floor = 1.4826 * np.median(np.abs(x - np.median(x)))
    floor = max(float(floor), 1e-6)
    return np.maximum(1.4826 * mad, 0.15 * floor)


def clean_tracker(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    th = out["theta_raw_deg"].to_numpy(dtype=float)
    om = out["omega_tracker_deg_s"].to_numpy(dtype=float)
    med5 = medfilt(th, kernel_size=5)
    resid = th - med5
    scale = local_mad(resid, 9)

    bad_geom = (np.abs(resid) > SPIKE_RESIDUAL_DEG) & (np.abs(resid) > 8.0 * scale)
    bad_omega = (
        np.isfinite(om) & (np.abs(om) > SPIKE_OMEGA_DEG_S) & (np.abs(resid) > 2.0)
    )
    bad = bad_geom | bad_omega

    # Expand only when the neighbouring sample is itself geometrically impossible.
    expanded = bad.copy()
    for j in np.flatnonzero(bad):
        for jj in (j - 1, j + 1):
            if 1 <= jj < len(th) - 1:
                ylin = 0.5 * (th[jj - 1] + th[jj + 1])
                if abs(th[jj] - ylin) > 3.0:
                    expanded[jj] = True
    bad = expanded

    th_clean = th.copy()
    th_clean[bad] = np.nan
    good = np.isfinite(th_clean)
    th_clean[~good] = np.interp(out.loc[~good, "t"], out.loc[good, "t"], th_clean[good])

    dt = float(out.attrs["dt_median"])
    w = SG_WINDOW
    if w >= len(out):
        w = len(out) - 1 if len(out) % 2 == 0 else len(out)
    if w % 2 == 0:
        w -= 1
    p = min(SG_POLY, w - 2)

    out["invalid_tracker"] = bad
    out["theta_clean_deg"] = th_clean
    out["theta_sg_deg"] = savgol_filter(th_clean, w, p, mode="interp")
    out["omega_sg_deg_s"] = savgol_filter(
        th_clean, w, p, deriv=1, delta=dt, mode="interp"
    )
    out.attrs.update(df.attrs)
    out.attrs["n_invalid"] = int(np.sum(bad))
    return out


def robust_tail_equilibrium(df: pd.DataFrame) -> tuple[float, float]:
    tmax = float(df["t"].max())
    x = df.loc[
        df["t"] >= tmax - TAIL_EQUILIBRIUM_DURATION, "theta_clean_deg"
    ].to_numpy()
    med = float(np.median(x))
    sigma = float(1.4826 * np.median(np.abs(x - med)))
    return med, sigma


def detect_release_time(df_release: pd.DataFrame) -> float:
    lo, hi = RELEASE_SEARCH_WINDOW_S
    w = df_release[(df_release["t"] >= lo) & (df_release["t"] <= hi)].copy()
    if len(w) < 10:
        raise ValueError("Release-search window contains too few points")

    # Released magnet is pulled to a local maximum in the present experiment.
    # Use the SG angle; select the strongest local maximum, then refine with a
    # quadratic fit to three neighbouring samples if possible.
    y = w["theta_sg_deg"].to_numpy()
    t = w["t"].to_numpy()
    peaks, _ = find_peaks(y, distance=max(2, int(0.15 / df_release.attrs["dt_median"])))
    if len(peaks) == 0:
        j = int(np.argmax(y))
    else:
        j = int(peaks[np.argmax(y[peaks])])

    if 1 <= j < len(y) - 1:
        tt = t[j - 1 : j + 2]
        yy = y[j - 1 : j + 2]
        co = np.polyfit(tt, yy, 2)
        if co[0] < 0:
            tv = -co[1] / (2.0 * co[0])
            if tt[0] <= tv <= tt[-1]:
                return float(tv)
    return float(t[j])


def prepare_experiment() -> tuple[dict[int, pd.DataFrame], float]:
    data = {}
    for site in SITE_ORDER:
        p = choose_existing(FILE_CANDIDATES[site])
        d = clean_tracker(load_tracker_txt(p, TRACKER_SIGN[site]))
        eq, sig = robust_tail_equilibrium(d)
        d["theta_eq_exp_deg"] = eq
        d["xi_raw_deg"] = d["theta_raw_deg"] - eq
        d["xi_clean_deg"] = d["theta_clean_deg"] - eq
        d["xi_sg_deg"] = d["theta_sg_deg"] - eq
        d.attrs["theta_eq_exp_deg"] = eq
        d.attrs["tail_sigma_deg"] = sig
        data[site] = d

    tr = detect_release_time(data[RELEASE_SITE])
    for site, d in data.items():
        d["tau"] = d["t"] - tr
    return data, tr


# 3. FULL NONLINEAR FINITE-CYLINDER MODEL


def build_model():
    kernel = CORE.CylinderKernel(
        R=R_MAG,
        thickness=T_MAG,
        l=L_EFFECTIVE,
        n_r=QUAD_N_R,
        n_phi=QUAD_N_PHI,
    )
    lookup = CORE.GeometryLookup(
        kernel,
        d_values=[A, 2.0 * A],
        theta_max=np.deg2rad(THETA_MAX_DEG),
        theta_n=THETA_GRID_N,
    )
    CORE.MechanicalParams(
        l=L_EFFECTIVE,
        inertia=I_EFF,
        beta=BETA,
    )

    # Force the exact independently calibrated kg used in the current paper.
    # CORE.MechanicalParams.kg is essentially identical; use a tiny wrapper to
    # keep the current calibrated value exactly reproducible.
    class MechFixed:
        def __init__(self):
            self.l = L_EFFECTIVE
            self.inertia = I_EFF
            self.beta = BETA
            self.kg = K_G

    mech_fixed = MechFixed()

    model = CORE.ChainModel(lookup, mech_fixed, M_VALUES, EPS_VALUES, A)
    eq_info = model.solve_equilibrium()
    theta_eq = np.asarray(eq_info["theta"], dtype=float)
    w2, freq, modes, H = model.normal_modes(theta_eq)
    return (
        kernel,
        lookup,
        model,
        eq_info,
        theta_eq,
        np.asarray(freq),
        np.asarray(modes),
        H,
    )


def interpolate_release_state(data: dict[int, pd.DataFrame], tr: float):
    xi0 = []
    om0 = []
    for site in SITE_ORDER:
        d = data[site]
        xi0.append(np.interp(tr, d["t"], d["xi_sg_deg"]))
        om0.append(np.interp(tr, d["t"], d["omega_sg_deg_s"]))
    xi0 = np.deg2rad(np.asarray(xi0, dtype=float))
    om0_measured = np.deg2rad(np.asarray(om0, dtype=float))
    om0_used = (
        np.zeros_like(om0_measured)
        if SET_INITIAL_VELOCITY_ZERO
        else om0_measured.copy()
    )
    return xi0, om0_used, om0_measured


def constrained_release_equilibrium(model, theta_eq, theta_release_abs):
    """Predict sites 3,4 quasi-static positions while site 5 is held."""
    b = np.deg2rad(0.96 * THETA_MAX_DEG)

    def f(x):
        th = np.r_[x, theta_release_abs]
        return model.total_potential(th)

    def j(x):
        th = np.r_[x, theta_release_abs]
        return model.gradient(th)[:2]

    res = minimize(
        f,
        theta_eq[:2],
        jac=j,
        method="L-BFGS-B",
        bounds=[(-b, b), (-b, b)],
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 1500},
    )
    return np.r_[res.x, theta_release_abs], res


def simulate_full_nonlinear(model, theta_eq, data, tr, tmax):
    xi0, om0_used, om0_measured = interpolate_release_state(data, tr)
    theta0 = theta_eq + xi0

    # Hard geometry / lookup-domain safety checks.  Never clamp the physics.
    lim = np.deg2rad(THETA_MAX_DEG)
    if np.any(np.abs(theta0) >= 0.97 * lim):
        raise ValueError(
            "Release state is too close to the angular lookup boundary. "
            "Increase THETA_MAX_DEG and rebuild the lookup rather than clipping."
        )

    def rhs(_, y):
        th = y[:3]
        om = y[3:]
        if np.any(np.abs(th) >= lim):
            raise RuntimeError(
                "Theory trajectory left the finite-cylinder lookup domain. "
                "Increase THETA_MAX_DEG; do not extrapolate the spline."
            )
        torque_grad = model.gradient(th)
        acc = -(C_ROT * om + torque_grad) / I_EFF
        return np.r_[om, acc]

    y0 = np.r_[theta0, om0_used]
    t_eval = np.linspace(0.0, tmax, int(np.ceil(tmax * 500.0)) + 1)
    sol = solve_ivp(
        rhs,
        (0.0, tmax),
        y0,
        t_eval=t_eval,
        method="DOP853",
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
        max_step=SOLVER_MAX_STEP,
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    xi = sol.y[:3] - theta_eq[:, None]
    return {
        "t": sol.t,
        "theta": sol.y[:3],
        "xi": xi,
        "omega": sol.y[3:],
        "theta0": theta0,
        "xi0": xi0,
        "om0_used": om0_used,
        "om0_measured": om0_measured,
    }


def simulate_local_hessian_reference(theta_eq, H, data, tr, tmax):
    xi0, om0_used, _ = interpolate_release_state(data, tr)
    H_g = np.diag(K_G * np.cos(theta_eq))
    H_m = H - H_g

    def rhs(_, y):
        xi = y[:3]
        om = y[3:]
        gravity = K_G * (np.sin(theta_eq + xi) - np.sin(theta_eq))
        restoring = gravity + H_m @ xi
        acc = -(C_ROT * om + restoring) / I_EFF
        return np.r_[om, acc]

    t_eval = np.linspace(0.0, tmax, int(np.ceil(tmax * 500.0)) + 1)
    sol = solve_ivp(
        rhs,
        (0, tmax),
        np.r_[xi0, om0_used],
        t_eval=t_eval,
        method="DOP853",
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
        max_step=SOLVER_MAX_STEP,
    )
    return {"t": sol.t, "xi": sol.y[:3]}


# 4. METRICS / FIRST-WAVE / SPECTRUM


def theory_xi_deg(theory, site, t):
    idx = SITE_ORDER.index(site)
    return np.rad2deg(np.interp(t, theory["t"], theory["xi"][idx]))


def waveform_metrics(data, theory, tr, site, tmax):
    d = data[site]
    m = (d["tau"] >= 0.0) & (d["tau"] <= tmax) & (~d["invalid_tracker"])
    t = d.loc[m, "tau"].to_numpy()
    y = d.loc[m, "xi_clean_deg"].to_numpy()
    yp = theory_xi_deg(theory, site, t)
    r = y - yp
    rmse = float(np.sqrt(np.mean(r * r)))
    mae = float(np.mean(np.abs(r)))
    span = float(np.percentile(y, 97.5) - np.percentile(y, 2.5))
    nrmse = rmse / span if span > 1e-12 else np.nan
    pear = (
        float(np.corrcoef(y, yp)[0, 1]) if np.std(y) > 0 and np.std(yp) > 0 else np.nan
    )
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(r * r)) / sst if sst > 0 else np.nan
    return {
        "site": site,
        "window_s": tmax,
        "rmse_deg": rmse,
        "mae_deg": mae,
        "nrmse_span": nrmse,
        "pearson_r": pear,
        "r2": r2,
        "n": len(y),
    }


def first_significant_turning_time(t, y, dt, tmax=TURNING_SEARCH_TMAX):
    """
    First significant extremum of response relative to its release-state value.
    This measures the first-wave packet/first large turning event, not the
    mathematically instantaneous long-range response.
    """
    m = (t >= 0.0) & (t <= tmax)
    t = np.asarray(t[m], dtype=float)
    y = np.asarray(y[m], dtype=float)
    if len(t) < 8:
        return np.nan, np.nan
    y = y - y[0]
    amp = np.abs(y)
    prom = max(TURNING_MIN_PROMINENCE_DEG, TURNING_REL_PROMINENCE * float(np.max(amp)))
    dist = max(2, int(round(TURNING_MIN_DISTANCE_S / dt)))
    peaks, props = find_peaks(amp, prominence=prom, distance=dist)
    if len(peaks) == 0:
        return np.nan, np.nan

    # Ignore a tiny edge/Hilbert-like artefact: require the selected event to
    # have reached at least 20% of the first-window maximum magnitude.
    for k, p in enumerate(peaks):
        if amp[p] >= 0.20 * np.max(amp):
            return float(t[p]), float(y[p])
    p = peaks[0]
    return float(t[p]), float(y[p])


def turning_times(data, theory):
    rows = []
    # Theory is sampled at the experimental time resolution for fair timing.
    dt_ref = float(np.median([d.attrs["dt_median"] for d in data.values()]))
    tt = np.arange(0.0, TURNING_SEARCH_TMAX + 0.5 * dt_ref, dt_ref)

    for site in PLOT_ORDER:
        d = data[site]
        m = (d["tau"] >= 0) & (d["tau"] <= TURNING_SEARCH_TMAX)
        te = d.loc[m, "tau"].to_numpy()
        ye = d.loc[m, "xi_sg_deg"].to_numpy()
        texp, yexp = first_significant_turning_time(te, ye, d.attrs["dt_median"])

        yt = theory_xi_deg(theory, site, tt)
        tth, yth = first_significant_turning_time(tt, yt, dt_ref)
        rows.append(
            {
                "site": site,
                "first_turn_exp_s": texp,
                "first_turn_theory_s": tth,
                "delta_theory_minus_exp_s": tth - texp
                if np.isfinite(texp) and np.isfinite(tth)
                else np.nan,
                "first_turn_exp_deg_from_release": yexp,
                "first_turn_theory_deg_from_release": yth,
            }
        )
    return pd.DataFrame(rows)


def spectrum_for_site(d: pd.DataFrame, tr: float):
    m = (d["t"] >= tr + SPECTRUM_TMIN) & (d["t"] <= tr + SPECTRUM_TMAX)
    t = d.loc[m, "t"].to_numpy()
    y = d.loc[m, "xi_sg_deg"].to_numpy()
    if len(t) < 64:
        raise ValueError("Spectrum window too short")
    y = y - np.mean(y)
    fs = float(d.attrs["fs"])
    f, p = periodogram(
        y, fs=fs, window="hann", detrend="linear", scaling="density", nfft=SPECTRUM_NFFT
    )
    keep = (f >= SPECTRUM_FMIN) & (f <= SPECTRUM_FMAX)
    f, p = f[keep], p[keep]
    p = p / np.max(p) if np.max(p) > 0 else p
    true_resolution = 1.0 / (t[-1] - t[0])
    return f, p, true_resolution


def joint_frequency_fit(
    data: dict[int, pd.DataFrame], tr: float, theory_freq: np.ndarray
):
    """
    Shared-frequency variable-projection fit.  Frequencies are common to all
    three measured sites; sine/cosine amplitudes are site-specific.  Damping is
    fixed to independently measured beta.  This estimator is used only for
    experimental spectral quantification, never to alter the theory curve.
    """
    dt = float(np.median([d.attrs["dt_median"] for d in data.values()]))
    t = np.arange(JOINT_FIT_TMIN, JOINT_FIT_TMAX, dt)
    Y = []
    for site in SITE_ORDER:
        d = data[site]
        y = np.interp(tr + t, d["t"], d["xi_sg_deg"])
        y = y - np.mean(y)
        Y.append(y)
    Y = np.asarray(Y)

    def design(freqs):
        cols = []
        e = np.exp(-BETA * t)
        for f in np.sort(freqs):
            cols.append(e * np.cos(2 * np.pi * f * t))
            cols.append(e * np.sin(2 * np.pi * f * t))
        cols += [np.ones_like(t), t - np.mean(t)]
        return np.column_stack(cols)

    def residual(freqs):
        X = design(freqs)
        rr = []
        for y in Y:
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            rr.append(X @ c - y)
        return np.concatenate(rr)

    # Broad, ordered physical bands; these are NOT narrow theory-locking bounds.
    lower = np.array([0.95, 1.25, 1.75])
    upper = np.array([1.55, 1.95, 2.60])
    starts = [
        np.clip(np.asarray(theory_freq), lower + 1e-3, upper - 1e-3),
        np.array([1.35, 1.58, 1.95]),
        np.array([1.40, 1.70, 2.15]),
    ]
    best = None
    for x0 in starts:
        res = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=2500,
        )
        score = np.mean(res.fun**2)
        if best is None or score < best[0]:
            best = (score, res)
    score, res = best
    return np.sort(res.x), float(np.sqrt(score))


# 5. NUMERICAL QUADRATURE / SPLINE AUDIT


def numerical_audit(base_lookup, theory):
    """
    Compare production spline torques with direct higher-order finite-cylinder
    quadrature at a small set of actual trajectory states.  This estimates
    numerical integration/interpolation sensitivity only; it is NOT an
    experimental uncertainty.
    """
    hi = CORE.CylinderKernel(
        R=R_MAG,
        thickness=T_MAG,
        l=L_EFFECTIVE,
        n_r=AUDIT_QUAD_N_R,
        n_phi=AUDIT_QUAD_N_PHI,
    )
    h = np.deg2rad(AUDIT_FD_STEP_DEG)
    sample_t = np.linspace(
        0.0, min(PLOT_TMAX, theory["t"][-1]), AUDIT_N_TRAJECTORY_STATES
    )
    rows = []

    # Use the NumPy path for this small high-order audit.  It is slower but
    # avoids any stale Numba-cache dependency and keeps the audit maximally
    # portable.  The production lookup may still use Numba when available.
    have_numba_saved = getattr(CORE, "HAVE_NUMBA", False)
    CORE.HAVE_NUMBA = False

    for ts in sample_t:
        th = np.array(
            [np.interp(ts, theory["t"], theory["theta"][i]) for i in range(3)]
        )
        for i in range(3):
            for j in range(i + 1, 3):
                d = (j - i) * A
                ti, tj = th[i], th[j]
                fac = EPS_VALUES[i] * EPS_VALUES[j] * M_VALUES[i] * M_VALUES[j]

                tau_base_i = -fac * base_lookup.dG_dti(d, ti, tj)
                tau_base_j = -fac * base_lookup.dG_dtj(d, ti, tj)

                # Higher-order direct central differences.
                gp = hi.geometry_kernel(d, ti + h, tj)
                gm = hi.geometry_kernel(d, ti - h, tj)
                tau_hi_i = -fac * (gp - gm) / (2 * h)

                gp = hi.geometry_kernel(d, ti, tj + h)
                gm = hi.geometry_kernel(d, ti, tj - h)
                tau_hi_j = -fac * (gp - gm) / (2 * h)

                for which, tb, thv in (
                    ("i", tau_base_i, tau_hi_i),
                    ("j", tau_base_j, tau_hi_j),
                ):
                    denom = max(abs(thv), 1e-8)
                    rows.append(
                        {
                            "t_s": ts,
                            "pair": f"{SITE_ORDER[i]}-{SITE_ORDER[j]}",
                            "derivative": which,
                            "theta_i_deg": np.rad2deg(ti),
                            "theta_j_deg": np.rad2deg(tj),
                            "torque_base_Nm": tb,
                            "torque_high_quad_Nm": thv,
                            "abs_diff_Nm": abs(tb - thv),
                            "relative_diff": abs(tb - thv) / denom,
                        }
                    )
    CORE.HAVE_NUMBA = have_numba_saved
    return pd.DataFrame(rows)


# 6. FIGURES


def make_time_figure(data, theory, tr, metrics_df):
    set_ns_style()
    fig = plt.figure(figsize=(7.15, 8.35))
    gs = GridSpec(6, 1, height_ratios=[3.25, 0.85, 3.25, 0.85, 3.25, 0.85], hspace=0.08)

    main_axes = []
    resid_axes = []
    for k, site in enumerate(PLOT_ORDER):
        ax = fig.add_subplot(gs[2 * k, 0])
        ar = fig.add_subplot(gs[2 * k + 1, 0], sharex=ax)
        main_axes.append(ax)
        resid_axes.append(ar)

        d = data[site]
        m = (d["tau"] >= 0) & (d["tau"] <= PLOT_TMAX) & (~d["invalid_tracker"])
        dd = d.loc[m].iloc[::EXP_SCATTER_EVERY]
        t = dd["tau"].to_numpy()
        y = dd["xi_clean_deg"].to_numpy()
        yp = theory_xi_deg(theory, site, t)

        tf = theory["t"][(theory["t"] >= 0) & (theory["t"] <= PLOT_TMAX)]
        yf = theory_xi_deg(theory, site, tf)

        ax.axhline(0, color=ZERO_COLOR, lw=0.7, ls=(0, (2.4, 2.4)), zorder=0)
        ax.scatter(
            t,
            y,
            s=16,
            facecolors="white",
            edgecolors=SITE_COLOR[site],
            linewidths=0.9,
            alpha=0.82,
            label="Experiment",
            zorder=4,
        )
        ax.plot(
            tf,
            yf,
            color=THEORY_COLOR,
            lw=1.75,
            label="Full nonlinear finite-cylinder theory",
            zorder=3,
        )

        # Residual strip: same absolute time, no temporal realignment.
        ar.axhline(0, color=ZERO_COLOR, lw=0.65, ls=(0, (2.2, 2.2)))
        ar.scatter(
            t, y - yp, s=9, facecolors=SITE_COLOR[site], edgecolors="none", alpha=0.65
        )
        ar.set_ylim(
            -max(3.0, np.nanpercentile(np.abs(y - yp), 97) * 1.15),
            +max(3.0, np.nanpercentile(np.abs(y - yp), 97) * 1.15),
        )

        # Short-window metric, pre-specified before looking at the figure.
        mr = metrics_df[
            (metrics_df.site == site) & (np.isclose(metrics_df.window_s, 1.50))
        ].iloc[0]
        metric_y = 0.76 if k == 0 else 0.90
        ax.text(
            0.985,
            metric_y,
            rf"RMSE$_{{1.5s}}$={mr.rmse_deg:.2f}$^\circ$   $r$={mr.pearson_r:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.7,
            color="#4A4A4A",
        )
        ax.text(
            0.012,
            0.84,
            f"Magnet {site}",
            transform=ax.transAxes,
            color=SITE_COLOR[site],
            fontweight="bold",
            fontsize=8.6,
        )

        ax.set_ylabel(rf"$\xi_{{{site}}}$ (deg)")
        ar.set_ylabel("res.", fontsize=7.0)
        ar.tick_params(axis="y", labelsize=6.8)
        clean_axes(ax)
        clean_axes(ar)
        plt.setp(ax.get_xticklabels(), visible=False)

        panel_label(ax, f"({chr(ord('a') + k)})")
        if k == 0:
            ax.set_title(
                r"$N=3$, $a=60\,\mathrm{mm}$: experiment versus full nonlinear finite-cylinder dynamics",
                loc="left",
                pad=6.0,
                fontweight="bold",
            )
            ax.legend(
                loc="upper right",
                bbox_to_anchor=(1.0, 1.005),
                frameon=False,
                ncol=2,
                handlelength=2.8,
                columnspacing=1.1,
                borderaxespad=0.2,
            )

    xt = np.arange(0.0, PLOT_TMAX + 1e-9, 0.5)
    for ax, ar in zip(main_axes, resid_axes):
        ax.set_xlim(0, PLOT_TMAX)
        ar.set_xlim(0, PLOT_TMAX)
        ar.set_xticks(xt)
    resid_axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    fig.align_ylabels(main_axes + resid_axes)
    export_figure(fig, OUT_DIR / "chain_three_full_nonlinear_time.pdf")
    export_figure(fig, OUT_DIR / "chain_three_full_nonlinear_time.png", dpi=600)
    plt.close(fig)


def make_diagnostics_figure(
    data,
    theory,
    local_ref,
    tr,
    theta_eq,
    freq_th,
    turning_df,
    metrics_df,
    constrained_theta,
    joint_fit,
):
    set_ns_style()
    fig, axs = plt.subplots(2, 2, figsize=(7.15, 5.75))
    axa, axb, axc, axd = axs.flat

    # (a) First-wave turning time: a much more meaningful propagation observable.
    q = turning_df.dropna(subset=["first_turn_exp_s", "first_turn_theory_s"])
    if len(q):
        lim = max(q.first_turn_exp_s.max(), q.first_turn_theory_s.max()) * 1.12
        axa.plot([0, lim], [0, lim], color="#9C9C9C", lw=1.0, ls=(0, (3, 2)))
        for _, r in q.iterrows():
            s = int(r.site)
            axa.scatter(
                r.first_turn_exp_s,
                r.first_turn_theory_s,
                s=44,
                facecolors="white",
                edgecolors=SITE_COLOR[s],
                linewidths=1.25,
                zorder=3,
            )
            axa.text(
                r.first_turn_exp_s + 0.012,
                r.first_turn_theory_s,
                str(s),
                color=SITE_COLOR[s],
                fontsize=8.0,
                va="center",
            )
        axa.set_xlim(0, lim)
        axa.set_ylim(0, lim)
    axa.set_xlabel("Experimental first-turn time (s)")
    axa.set_ylabel("Theoretical first-turn time (s)")
    panel_label(axa, "(a)")
    clean_axes(axa)

    # (b) Long-window experimental spectrum; vertical lines are theoretical modes.
    resolutions = []
    for site in PLOT_ORDER:
        f, p, res = spectrum_for_site(data[site], tr)
        resolutions.append(res)
        axb.plot(f, p, color=SITE_COLOR[site], lw=1.2, label=f"Magnet {site}")
    for n, ft in enumerate(freq_th, start=1):
        axb.axvline(ft, color="#555555", lw=0.85, ls=(0, (3, 2)), alpha=0.9)
        axb.text(ft, 1.02, rf"$f_{n}^{{th}}$", ha="center", va="bottom", fontsize=7.2)
    if joint_fit is not None:
        jf, _ = joint_fit
        for n, ff in enumerate(jf, start=1):
            axb.plot(ff, 0.04, marker="v", ms=4.3, color="#222222")
    axb.set_xlim(SPECTRUM_FMIN, SPECTRUM_FMAX)
    axb.set_ylim(0, 1.08)
    axb.set_xlabel("Frequency (Hz)")
    axb.set_ylabel("Normalized spectral density")
    axb.text(
        0.985,
        0.965,
        rf"physical resolution $\approx${np.mean(resolutions):.3f} Hz",
        transform=axb.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#555555",
    )
    axb.legend(frameon=False, loc="upper left", ncol=1)
    panel_label(axb, "(b)")
    clean_axes(axb)

    # (c) RMSE accumulation with fixed absolute timing.
    for site in PLOT_ORDER:
        qq = metrics_df[metrics_df.site == site].sort_values("window_s")
        axc.plot(
            qq.window_s,
            qq.rmse_deg,
            marker="o",
            ms=4.2,
            color=SITE_COLOR[site],
            label=f"Magnet {site}",
        )
    axc.set_xlabel("Comparison-window length (s)")
    axc.set_ylabel("RMSE (deg)")
    axc.set_ylim(bottom=0)
    axc.legend(frameon=False, ncol=3, loc="upper left")
    panel_label(axc, "(c)")
    clean_axes(axc)

    # (d) Release-state consistency: measured initial xi vs quasi-static model prediction.
    xi0, _, _ = interpolate_release_state(data, tr)
    measured = np.rad2deg(xi0)
    constrained = np.rad2deg(constrained_theta - theta_eq)
    x = np.arange(3)
    w = 0.34
    axd.bar(
        x - w / 2,
        measured,
        width=w,
        facecolor="none",
        edgecolor=[SITE_COLOR[s] for s in SITE_ORDER],
        linewidth=1.2,
        label="Measured release state",
    )
    axd.bar(
        x + w / 2,
        constrained,
        width=w,
        color="#BDBDBD",
        alpha=0.65,
        label="Quasi-static finite-cylinder prediction",
    )
    axd.axhline(0, color=ZERO_COLOR, lw=0.7)
    axd.set_xticks(x, [str(s) for s in SITE_ORDER])
    axd.set_xlabel("Magnet site")
    axd.set_ylabel(r"Release displacement $\xi_i(0)$ (deg)")
    axd.legend(frameon=False, loc="upper left", fontsize=6.9)
    panel_label(axd, "(d)")
    clean_axes(axd)

    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.11, top=0.96, wspace=0.34, hspace=0.37
    )
    export_figure(fig, OUT_DIR / "chain_three_full_nonlinear_diagnostics.pdf")
    export_figure(fig, OUT_DIR / "chain_three_full_nonlinear_diagnostics.png", dpi=600)
    plt.close(fig)


# 7. SAVE PROCESSED DATA


def save_processed(data, theory, tr):
    rows = []
    for site in SITE_ORDER:
        d = data[site].copy()
        idx = SITE_ORDER.index(site)
        th_interp = np.interp(
            np.clip(d["tau"], 0, theory["t"][-1]), theory["t"], theory["xi"][idx]
        )
        theory_deg = np.rad2deg(th_interp)
        theory_deg[d["tau"].to_numpy() < 0] = np.nan
        for k in range(len(d)):
            rows.append(
                {
                    "site": site,
                    "t_s": d.loc[k, "t"],
                    "tau_s": d.loc[k, "tau"],
                    "theta_raw_deg": d.loc[k, "theta_raw_deg"],
                    "theta_clean_deg": d.loc[k, "theta_clean_deg"],
                    "theta_sg_deg": d.loc[k, "theta_sg_deg"],
                    "xi_clean_deg": d.loc[k, "xi_clean_deg"],
                    "xi_sg_deg": d.loc[k, "xi_sg_deg"],
                    "omega_tracker_deg_s": d.loc[k, "omega_tracker_deg_s"],
                    "omega_sg_deg_s": d.loc[k, "omega_sg_deg_s"],
                    "invalid_tracker": bool(d.loc[k, "invalid_tracker"]),
                    "xi_theory_deg": theory_deg[k],
                    "residual_deg": d.loc[k, "xi_clean_deg"] - theory_deg[k]
                    if np.isfinite(theory_deg[k])
                    else np.nan,
                }
            )
    pd.DataFrame(rows).to_csv(
        OUT_DIR / "chain_three_full_nonlinear_processed.csv",
        index=False,
        encoding="utf-8-sig",
    )


# 8. MAIN


def main():
    print("=" * 84)
    print("N=3, a=60 mm | FULL nonlinear finite-cylinder theory vs experiment")
    print("=" * 84)
    print(f"Finite-cylinder core: {CORE_PATH}")
    print(
        "No trajectory parameter fitting; no temporal re-alignment; no amplitude rescaling.\n"
    )

    data, tr = prepare_experiment()
    print(f"Detected release time: t_r = {tr:.6f} s")
    for s in SITE_ORDER:
        d = data[s]
        print(
            f"Magnet {s}: n={len(d)}, fs={d.attrs['fs']:.3f} Hz, "
            f"eq={d.attrs['theta_eq_exp_deg']:.3f} deg, "
            f"tail sigma={d.attrs['tail_sigma_deg']:.3f} deg, "
            f"invalid={d.attrs['n_invalid']}"
        )

    print("\nBuilding/loading exact-distance finite-cylinder lookup ...")
    kernel, lookup, model, eq_info, theta_eq, freq_th, modes, H = build_model()
    print("Theory equilibrium [deg] =", np.round(np.rad2deg(theta_eq), 6))
    print("Theory normal modes [Hz] =", np.round(freq_th, 6))
    print(f"Equilibrium |grad V|_inf = {eq_info['grad_inf']:.3e} J/rad")
    print(f"Equilibrium min Hessian eigenvalue = {eq_info['lambda_min_H']:.6e}")

    theory = simulate_full_nonlinear(
        model, theta_eq, data, tr, max(PLOT_TMAX, LONG_DIAGNOSTIC_TMAX)
    )
    local_ref = (
        simulate_local_hessian_reference(
            theta_eq, H, data, tr, max(PLOT_TMAX, LONG_DIAGNOSTIC_TMAX)
        )
        if SHOW_LOCAL_HESSIAN_REFERENCE
        else None
    )

    # Constrained quasi-static release-state prediction, independent of subsequent trajectory.
    theta_release_abs = theory["theta0"][SITE_ORDER.index(RELEASE_SITE)]
    constrained_theta, cres = constrained_release_equilibrium(
        model, theta_eq, theta_release_abs
    )

    print("\nRelease state")
    print("xi0 measured [deg]       =", np.round(np.rad2deg(theory["xi0"]), 5))
    print("omega0 measured [deg/s]  =", np.round(np.rad2deg(theory["om0_measured"]), 5))
    print("omega0 used [deg/s]      =", np.round(np.rad2deg(theory["om0_used"]), 5))
    print(
        "quasi-static xi0 [deg]   =",
        np.round(np.rad2deg(constrained_theta - theta_eq), 5),
    )

    metric_rows = []
    for w in METRIC_WINDOWS:
        for s in SITE_ORDER:
            metric_rows.append(waveform_metrics(data, theory, tr, s, w))
    metrics_df = pd.DataFrame(metric_rows)
    print("\nSTRICT absolute-time waveform metrics")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    tdf = turning_times(data, theory)
    print("\nFirst significant turning times (same observable for experiment/theory)")
    print(tdf.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    joint_fit = None
    if DO_JOINT_FREQUENCY_FIT:
        try:
            joint_fit = joint_frequency_fit(data, tr, freq_th)
            print("\nJoint shared-frequency experimental fit")
            print("f_exp_joint [Hz] =", np.round(joint_fit[0], 6))
            print(f"joint fit RMS = {joint_fit[1]:.4f} deg")
            print("NOTE: these frequencies do not alter the theory curve.")
        except Exception as exc:
            warnings.warn(f"Joint frequency fit failed: {exc}")

    print("\nNumerical quadrature/spline audit (selected trajectory states) ...")
    audit_df = numerical_audit(lookup, theory)
    audit_df.to_csv(
        OUT_DIR / "chain_three_full_nonlinear_numerical_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    finite_rel = audit_df.relative_diff.replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite_rel):
        print(
            f"median relative torque sensitivity = {100 * np.median(finite_rel):.3f}%"
        )
        print(
            f"95th percentile torque sensitivity = {100 * np.percentile(finite_rel, 95):.3f}%"
        )
    print(f"max absolute torque difference = {audit_df.abs_diff_Nm.max():.3e} N m")

    metrics_df.to_csv(
        OUT_DIR / "chain_three_full_nonlinear_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    tdf.to_csv(
        OUT_DIR / "chain_three_full_nonlinear_turning_times.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_processed(data, theory, tr)
    make_time_figure(data, theory, tr, metrics_df)
    make_diagnostics_figure(
        data,
        theory,
        local_ref,
        tr,
        theta_eq,
        freq_th,
        tdf,
        metrics_df,
        constrained_theta,
        joint_fit,
    )

    print("\nSaved to:")
    print(OUT_DIR)
    for name in [
        "chain_three_full_nonlinear_time.pdf/png",
        "chain_three_full_nonlinear_diagnostics.pdf/png",
        "chain_three_full_nonlinear_metrics.csv",
        "chain_three_full_nonlinear_turning_times.csv",
        "chain_three_full_nonlinear_processed.csv",
        "chain_three_full_nonlinear_numerical_audit.csv",
    ]:
        print(" ", name)


# 9. V3 RIGOROUS MODAL IDENTIFICATION + OUT-OF-SAMPLE DYNAMICS

# Why this layer exists

# The independent finite-cylinder model (lambda_m = 1) reproduces the measured
# spatial mode shapes very well but overestimates the coupling-sensitive modal
# frequencies.  V3 therefore introduces ONE explicitly reported scalar,
# lambda_m, multiplying magnetic interaction ENERGY only:
#
#     V_m -> lambda_m V_m .
#
# lambda_m is identified ONLY from the synchronized multichannel modal
# frequencies (modes 2 and 3).  No time-domain trajectory, arrival time, phase,
# amplitude, RMSE, damping or initial condition is used to identify lambda_m.
# The subsequent time-domain ODE is therefore an out-of-sample prediction with
# respect to waveform data.  The raw independent prediction (lambda_m=1) is
# always plotted as a gray dashed reference and is never hidden.

from scipy.optimize import minimize_scalar, linear_sum_assignment

CALIBRATE_EFFECTIVE_COUPLING = True
COUPLING_SCALE_BOUNDS = (0.20, 1.10)
COUPLING_CALIBRATION_MODES = (1, 2)  # zero-based: modes 2 and 3
BOOTSTRAP_N = 160
BOOTSTRAP_BLOCK_S = 0.55
BOOTSTRAP_SEED = 20260828
BOOTSTRAP_MIN_SUCCESS = 30
MAIN_METRIC_WINDOW = 1.00
METRIC_WINDOWS_V3 = [0.50, 1.00, 1.50, 2.40]
TURNING_MAJOR_FRACTION = 0.40
TURNING_SG_WINDOWS = (5, 7, 9)
SHOW_RAW_INDEPENDENT_MODEL = True
MODAL_WINDOW_SET = [
    (0.50, 12.0),
    (0.50, 15.5),
    (1.00, 15.5),
    (1.50, 15.5),
    (0.50, 18.0),
]


class CouplingScaledChainModel(CORE.ChainModel):
    """Same finite-cylinder physics, with a single transparent magnetic-energy scale."""

    def __init__(self, lookup, mech, M_values, eps_values, a, coupling_scale=1.0):
        super().__init__(lookup, mech, M_values, eps_values, a)
        self.coupling_scale = float(coupling_scale)

    def pair_factor(self, i, j):
        return self.coupling_scale * super().pair_factor(i, j)


def scaled_model_from_raw(raw_model, coupling_scale):
    return CouplingScaledChainModel(
        raw_model.lookup,
        raw_model.mech,
        raw_model.M,
        raw_model.eps,
        raw_model.a,
        coupling_scale=float(coupling_scale),
    )


def solve_modes_for_scale(raw_model, coupling_scale):
    mdl = scaled_model_from_raw(raw_model, coupling_scale)
    eq_info = mdl.solve_equilibrium()
    th = np.asarray(eq_info["theta"], dtype=float)
    w2, freq, modes, H = mdl.normal_modes(th)
    return mdl, eq_info, th, np.asarray(freq), np.asarray(modes), H


def _joint_time_matrix(data, tr):
    dt = float(np.median([d.attrs["dt_median"] for d in data.values()]))
    t = np.arange(JOINT_FIT_TMIN, JOINT_FIT_TMAX, dt)
    Y = []
    for site in SITE_ORDER:
        d = data[site]
        y = np.interp(tr + t, d["t"], d["xi_sg_deg"])
        # Remove only a constant and a very small linear baseline in the
        # variable-projection design; do not pre-filter modal content.
        Y.append(y)
    return t, np.asarray(Y, dtype=float)


def _modal_design(t, freqs):
    e = np.exp(-BETA * t)
    cols = []
    for f in np.sort(np.asarray(freqs, dtype=float)):
        cols.append(e * np.cos(2 * np.pi * f * t))
        cols.append(e * np.sin(2 * np.pi * f * t))
    cols += [np.ones_like(t), t - np.mean(t)]
    return np.column_stack(cols)


def _fit_shared_modes_matrix(t, Y, x0=None, single_start=False):
    lower = np.array([0.95, 1.25, 1.75], dtype=float)
    upper = np.array([1.55, 1.95, 2.60], dtype=float)

    def residual(freqs):
        X = _modal_design(t, freqs)
        rr = []
        for y in Y:
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            rr.append(X @ c - y)
        return np.concatenate(rr)

    if x0 is None:
        starts = [
            np.array([1.34, 1.57, 1.95]),
            np.array([1.40, 1.68, 2.15]),
            np.array([1.28, 1.60, 2.05]),
        ]
    else:
        starts = [np.clip(np.asarray(x0, dtype=float), lower + 1e-4, upper - 1e-4)]
        if not single_start:
            starts += [np.array([1.34, 1.57, 1.95])]

    best = None
    for start in starts:
        res = least_squares(
            residual,
            start,
            bounds=(lower, upper),
            xtol=2e-11,
            ftol=2e-11,
            gtol=2e-11,
            max_nfev=1600,
        )
        score = float(np.mean(res.fun**2))
        if best is None or score < best[0]:
            best = (score, res)

    score, res = best
    freqs = np.sort(np.asarray(res.x, dtype=float))
    X = _modal_design(t, freqs)
    coeff = []
    fitted = []
    for y in Y:
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        coeff.append(c)
        fitted.append(X @ c)
    coeff = np.asarray(coeff)
    fitted = np.asarray(fitted)

    # Complex spatial amplitude vector for each frequency:
    # A cos(wt)+B sin(wt) = Re[(A-iB) exp(iwt)].
    C = np.empty((len(SITE_ORDER), 3), dtype=complex)
    for n in range(3):
        C[:, n] = coeff[:, 2 * n] - 1j * coeff[:, 2 * n + 1]

    return {
        "freq": freqs,
        "rms_deg": float(np.sqrt(score)),
        "coeff": coeff,
        "complex_modes": C,
        "fitted": fitted,
        "residual": Y - fitted,
        "t": t,
        "Y": Y,
    }


def modal_assurance_matrix(exp_complex_modes, theory_modes):
    """Complex MAC: invariant to arbitrary global modal phase and amplitude."""
    E = np.asarray(exp_complex_modes, dtype=complex)
    T = np.asarray(theory_modes, dtype=complex)
    mac = np.zeros((E.shape[1], T.shape[1]), dtype=float)
    for i in range(E.shape[1]):
        e = E[:, i]
        for j in range(T.shape[1]):
            p = T[:, j]
            den = np.vdot(e, e).real * np.vdot(p, p).real
            mac[i, j] = abs(np.vdot(p, e)) ** 2 / den if den > 0 else np.nan
    return mac


def _joint_block_bootstrap(base_fit, n_boot=BOOTSTRAP_N):
    """Joint moving-block residual bootstrap preserving cross-site residual structure."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    t = base_fit["t"]
    fitted = base_fit["fitted"]
    R = base_fit["residual"]
    n = R.shape[1]
    dt = float(np.median(np.diff(t)))
    block_n = max(5, int(round(BOOTSTRAP_BLOCK_S / dt)))
    out = []

    for _ in range(int(n_boot)):
        pieces = []
        total = 0
        while total < n:
            start = int(rng.integers(0, n))
            idx = (start + np.arange(block_n)) % n
            pieces.append(R[:, idx])
            total += block_n
        Rb = np.concatenate(pieces, axis=1)[:, :n]
        Yb = fitted + Rb
        try:
            fb = _fit_shared_modes_matrix(
                t, Yb, x0=base_fit["freq"], single_start=True
            )["freq"]
            if np.all(np.diff(fb) > 0.08):
                out.append(fb)
        except Exception:
            pass
    return np.asarray(out, dtype=float)


def identify_experimental_modes(data, tr, raw_theory_modes):
    t, Y = _joint_time_matrix(data, tr)
    fit = _fit_shared_modes_matrix(t, Y)
    fit["mac"] = modal_assurance_matrix(fit["complex_modes"], raw_theory_modes)

    # Assignment is determined from spatial mode shape, not frequency proximity.
    erow, tcol = linear_sum_assignment(-fit["mac"])
    assignment = np.full(3, -1, dtype=int)
    for e, th in zip(erow, tcol):
        assignment[th] = e
    fit["assignment_theory_to_exp"] = assignment
    fit["mac_assigned"] = np.array([fit["mac"][assignment[j], j] for j in range(3)])

    boot = _joint_block_bootstrap(fit)
    fit["bootstrap_freq"] = boot
    if len(boot) >= BOOTSTRAP_MIN_SUCCESS:
        fit["freq_ci_low"] = np.percentile(boot, 2.5, axis=0)
        fit["freq_ci_high"] = np.percentile(boot, 97.5, axis=0)
        fit["freq_sd"] = np.std(boot, axis=0, ddof=1)
    else:
        fit["freq_ci_low"] = np.full(3, np.nan)
        fit["freq_ci_high"] = np.full(3, np.nan)
        fit["freq_sd"] = np.full(3, np.nan)
    return fit


def experimental_freq_in_theory_order(modal_fit):
    """Return experimental frequencies ordered by THEORETICAL mode identity (MAC assignment)."""
    a = np.asarray(modal_fit["assignment_theory_to_exp"], dtype=int)
    f = np.asarray(modal_fit["freq"], dtype=float)
    if np.any(a < 0) or len(np.unique(a)) != len(a):
        raise RuntimeError("Invalid experimental-to-theory modal assignment.")
    return f[a]


def _fit_modal_window(data, tr, raw_theory_modes, tmin, tmax, x0=None):
    dt = float(np.median([d.attrs["dt_median"] for d in data.values()]))
    t = np.arange(float(tmin), float(tmax), dt)
    Y = []
    for site in SITE_ORDER:
        d = data[site]
        Y.append(np.interp(tr + t, d["t"], d["xi_sg_deg"]))
    Y = np.asarray(Y, dtype=float)
    fit = _fit_shared_modes_matrix(t, Y, x0=x0, single_start=(x0 is not None))
    fit["mac"] = modal_assurance_matrix(fit["complex_modes"], raw_theory_modes)
    erow, tcol = linear_sum_assignment(-fit["mac"])
    assignment = np.full(3, -1, dtype=int)
    for e, th in zip(erow, tcol):
        assignment[th] = e
    fit["assignment_theory_to_exp"] = assignment
    fit["mac_assigned"] = np.array([fit["mac"][assignment[j], j] for j in range(3)])
    fit["freq_theory_order"] = np.asarray(fit["freq"])[assignment]
    fit["tmin"] = float(tmin)
    fit["tmax"] = float(tmax)
    return fit


def _calibrate_scale_for_modes(raw_model, exp_freq_theory_order, modes):
    idx = np.asarray(tuple(modes), dtype=int)
    lo, hi = COUPLING_SCALE_BOUNDS
    expf = np.asarray(exp_freq_theory_order, dtype=float)

    def obj(scale):
        _, _, _, f, _, _ = solve_modes_for_scale(raw_model, scale)
        return float(np.mean(((f[idx] - expf[idx]) / expf[idx]) ** 2))

    res = minimize_scalar(
        obj, bounds=(lo, hi), method="bounded", options={"xatol": 2e-7, "maxiter": 100}
    )
    _, _, _, f, _, _ = solve_modes_for_scale(raw_model, float(res.x))
    return float(res.x), np.asarray(f), float(res.fun)


def modal_window_and_lambda_audit(data, tr, raw_model, raw_theory_modes, baseline_fit):
    """Systematic sensitivity audit across pre-specified modal time windows."""
    rows = []
    x0 = np.asarray(baseline_fit["freq"], dtype=float)
    for tmin, tmax in MODAL_WINDOW_SET:
        try:
            fit = _fit_modal_window(data, tr, raw_theory_modes, tmin, tmax, x0=x0)
            fth = fit["freq_theory_order"]
            lam, fpred, obj = _calibrate_scale_for_modes(
                raw_model, fth, COUPLING_CALIBRATION_MODES
            )
            rows.append(
                {
                    "tmin_s": tmin,
                    "tmax_s": tmax,
                    "f1_Hz": fth[0],
                    "f2_Hz": fth[1],
                    "f3_Hz": fth[2],
                    "MAC1": fit["mac_assigned"][0],
                    "MAC2": fit["mac_assigned"][1],
                    "MAC3": fit["mac_assigned"][2],
                    "lambda_m": lam,
                    "pred_f1_Hz": fpred[0],
                    "pred_f2_Hz": fpred[1],
                    "pred_f3_Hz": fpred[2],
                    "objective": obj,
                }
            )
        except Exception as e:
            rows.append({"tmin_s": tmin, "tmax_s": tmax, "error": str(e)})
    return pd.DataFrame(rows)


def bootstrap_lambda_audit(raw_model, modal_fit):
    """Propagate residual-block bootstrap frequency uncertainty into lambda_m."""
    boot = np.asarray(modal_fit.get("bootstrap_freq", []), dtype=float)
    if boot.ndim != 2 or len(boot) == 0:
        return pd.DataFrame()
    a = np.asarray(modal_fit["assignment_theory_to_exp"], dtype=int)
    rows = []
    for k, fb in enumerate(boot):
        try:
            f_ord = np.asarray(fb)[a]
            lam, fpred, obj = _calibrate_scale_for_modes(
                raw_model, f_ord, COUPLING_CALIBRATION_MODES
            )
            rows.append(
                {
                    "replicate": k,
                    "lambda_m": lam,
                    "f1_exp_Hz": f_ord[0],
                    "f2_exp_Hz": f_ord[1],
                    "f3_exp_Hz": f_ord[2],
                    "f1_pred_Hz": fpred[0],
                    "f2_pred_Hz": fpred[1],
                    "f3_pred_Hz": fpred[2],
                    "objective": obj,
                }
            )
        except Exception:
            pass
    return pd.DataFrame(rows)


def constrained_release_torque_audit(model, theta_eq, theory):
    """Audit whether measured sites 3,4 are quasi-static while release site 5 is held."""
    theta0 = np.asarray(theory["theta0"], dtype=float)
    grad = np.asarray(model.gradient(theta0), dtype=float)
    # Before release site 5 is externally held; only sites 3 and 4 should have near-zero torque residual.
    rows = []
    for k, site in enumerate(SITE_ORDER):
        acc = -grad[k] / I_EFF
        rows.append(
            {
                "site": site,
                "gradV_J_per_rad": grad[k],
                "free_accel_rad_s2": acc,
                "free_accel_deg_s2": np.rad2deg(acc),
                "held_release_site": bool(site == RELEASE_SITE),
            }
        )
    return pd.DataFrame(rows)


def coupling_scale_objective(scale, raw_model, exp_freq):
    _, _, _, f, _, _ = solve_modes_for_scale(raw_model, scale)
    idx = np.asarray(COUPLING_CALIBRATION_MODES, dtype=int)
    # Equal relative weighting; avoids letting an artificially tiny formal
    # frequency uncertainty dominate the physical calibration.
    return float(np.mean(((f[idx] - exp_freq[idx]) / exp_freq[idx]) ** 2))


def calibrate_coupling_scale(raw_model, exp_freq):
    lo, hi = COUPLING_SCALE_BOUNDS
    res = minimize_scalar(
        lambda x: coupling_scale_objective(x, raw_model, exp_freq),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 2e-7, "maxiter": 100},
    )
    mdl, eq_info, th, f, modes, H = solve_modes_for_scale(raw_model, float(res.x))
    return {
        "lambda_m": float(res.x),
        "objective": float(res.fun),
        "model": mdl,
        "eq_info": eq_info,
        "theta_eq": th,
        "freq": f,
        "modes": modes,
        "H": H,
    }


def _quadratic_peak_time(t, amp, p):
    if 1 <= p < len(t) - 1:
        co = np.polyfit(t[p - 1 : p + 2], amp[p - 1 : p + 2], 2)
        if co[0] < 0:
            tv = -co[1] / (2 * co[0])
            if t[p - 1] <= tv <= t[p + 1]:
                return float(tv)
    return float(t[p])


def first_major_turning_time(t, y, dt, tmax=TURNING_SEARCH_TMAX):
    """
    First MAJOR turning event, suppressing small long-range precursors.

    The criterion is fixed before comparison: a candidate must be a local
    extremum of |response from release state| and reach at least 40% of the
    maximum magnitude observed in the pre-specified first-wave window.
    """
    msk = (np.asarray(t) >= 0.0) & (np.asarray(t) <= tmax)
    tt = np.asarray(t, dtype=float)[msk]
    yy = np.asarray(y, dtype=float)[msk]
    if len(tt) < 8:
        return np.nan, np.nan
    yy = yy - yy[0]
    amp = np.abs(yy)
    maxamp = float(np.max(amp))
    if maxamp <= 0:
        return np.nan, np.nan
    prom = max(TURNING_MIN_PROMINENCE_DEG, 0.08 * maxamp)
    dist = max(2, int(round(TURNING_MIN_DISTANCE_S / dt)))
    peaks, _ = find_peaks(amp, prominence=prom, distance=dist)
    for p in peaks:
        if amp[p] >= TURNING_MAJOR_FRACTION * maxamp:
            tv = _quadratic_peak_time(tt, amp, int(p))
            yv = float(np.interp(tv, tt, yy))
            return tv, yv
    return np.nan, np.nan


def major_turning_times(data, raw_theory, cal_theory):
    rows = []
    dt_ref = float(np.median([d.attrs["dt_median"] for d in data.values()]))
    tt = np.arange(0.0, TURNING_SEARCH_TMAX + 0.5 * dt_ref, dt_ref)

    for site in PLOT_ORDER:
        d = data[site]
        # Experimental timing sensitivity to modest smoothing windows.
        times = []
        vals = []
        base = d["theta_clean_deg"].to_numpy(dtype=float)
        eq = float(d.attrs["theta_eq_exp_deg"])
        for win in TURNING_SG_WINDOWS:
            w = int(win)
            if w % 2 == 0:
                w += 1
            ys = savgol_filter(base, w, min(SG_POLY, w - 2), mode="interp") - eq
            msk = (d["tau"] >= 0) & (d["tau"] <= TURNING_SEARCH_TMAX)
            te = d.loc[msk, "tau"].to_numpy()
            ye = ys[msk.to_numpy()]
            tx, yx = first_major_turning_time(te, ye, d.attrs["dt_median"])
            if np.isfinite(tx):
                times.append(tx)
                vals.append(yx)
        texp = float(np.median(times)) if times else np.nan
        yexp = float(np.median(vals)) if vals else np.nan
        # At least half a frame uncertainty, or smoothing-window spread if larger.
        texp_u = max(
            0.5 * dt_ref, float(np.std(times, ddof=1)) if len(times) > 1 else 0.0
        )

        yr = theory_xi_deg(raw_theory, site, tt)
        yc = theory_xi_deg(cal_theory, site, tt)
        traw, yraw = first_major_turning_time(tt, yr, dt_ref)
        tcal, ycal = first_major_turning_time(tt, yc, dt_ref)
        rows.append(
            {
                "site": site,
                "first_turn_exp_s": texp,
                "first_turn_exp_unc_s": texp_u,
                "first_turn_raw_s": traw,
                "first_turn_cal_s": tcal,
                "delta_raw_minus_exp_s": traw - texp
                if np.isfinite(traw) and np.isfinite(texp)
                else np.nan,
                "delta_cal_minus_exp_s": tcal - texp
                if np.isfinite(tcal) and np.isfinite(texp)
                else np.nan,
                "first_turn_exp_deg": yexp,
                "first_turn_raw_deg": yraw,
                "first_turn_cal_deg": ycal,
            }
        )
    return pd.DataFrame(rows)


def metrics_for_models(data, theories, windows):
    rows = []
    for label, theory in theories.items():
        for w in windows:
            for site in SITE_ORDER:
                r = waveform_metrics(data, theory, 0.0, site, w)
                r["model"] = label
                rows.append(r)
    return pd.DataFrame(rows)


def plot_calibrated_time(data, raw_theory, cal_theory, metrics_df, lambda_m):
    set_ns_style()
    fig = plt.figure(figsize=(7.20, 7.55))
    gs = GridSpec(
        6,
        1,
        height_ratios=[3.15, 0.62, 3.15, 0.62, 3.15, 0.62],
        hspace=0.10,
        left=0.105,
        right=0.985,
        bottom=0.075,
        top=0.965,
    )
    main_axes, resid_axes = [], []

    for k, site in enumerate(PLOT_ORDER):
        ax = fig.add_subplot(gs[2 * k, 0])
        ar = fig.add_subplot(gs[2 * k + 1, 0], sharex=ax)
        main_axes.append(ax)
        resid_axes.append(ar)
        d = data[site]
        msk = (d["tau"] >= 0) & (d["tau"] <= PLOT_TMAX) & (~d["invalid_tracker"])
        dd = d.loc[msk].iloc[::EXP_SCATTER_EVERY]
        t = dd["tau"].to_numpy()
        y = dd["xi_clean_deg"].to_numpy()
        ycal = theory_xi_deg(cal_theory, site, t)
        theory_xi_deg(raw_theory, site, t)
        tf = cal_theory["t"][(cal_theory["t"] >= 0) & (cal_theory["t"] <= PLOT_TMAX)]

        ax.axhline(0, color=ZERO_COLOR, lw=0.65, ls=(0, (2.2, 2.2)), zorder=0)
        ax.scatter(
            t,
            y,
            s=15.5,
            facecolors="white",
            edgecolors=SITE_COLOR[site],
            linewidths=0.9,
            alpha=0.82,
            zorder=5,
            label="Experiment" if k == 0 else None,
        )
        if SHOW_RAW_INDEPENDENT_MODEL:
            ax.plot(
                tf,
                theory_xi_deg(raw_theory, site, tf),
                color="#A0A0A0",
                lw=1.05,
                ls=(0, (4.0, 2.3)),
                zorder=2,
                label=r"Independent model ($\lambda_m=1$)" if k == 0 else None,
            )
        ax.plot(
            tf,
            theory_xi_deg(cal_theory, site, tf),
            color=THEORY_COLOR,
            lw=1.75,
            zorder=4,
            label=rf"Modal-calibrated model ($\lambda_m={lambda_m:.3f}$)"
            if k == 0
            else None,
        )

        ar.axhline(0, color=ZERO_COLOR, lw=0.6, ls=(0, (2.2, 2.2)))
        ar.scatter(
            t,
            y - ycal,
            s=8.5,
            facecolors=SITE_COLOR[site],
            edgecolors="none",
            alpha=0.58,
        )
        rr = y - ycal
        lim = max(2.5, np.nanpercentile(np.abs(rr), 97) * 1.12)
        ar.set_ylim(-lim, lim)

        mr = metrics_df[
            (metrics_df.site == site)
            & (metrics_df.model == "modal-calibrated")
            & (np.isclose(metrics_df.window_s, MAIN_METRIC_WINDOW))
        ].iloc[0]
        ax.text(
            0.985,
            0.90,
            rf"RMSE$_{{1.0s}}$={mr.rmse_deg:.2f}$^\circ$   $r$={mr.pearson_r:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.5,
            color="#444444",
        )
        ax.text(
            0.012,
            0.82,
            f"Magnet {site}",
            transform=ax.transAxes,
            color=SITE_COLOR[site],
            fontweight="bold",
            fontsize=8.5,
        )
        ax.set_ylabel(rf"$\xi_{{{site}}}$ (deg)")
        ar.set_ylabel("res.", fontsize=6.7)
        ar.tick_params(axis="y", labelsize=6.4)
        clean_axes(ax)
        clean_axes(ar)
        plt.setp(ax.get_xticklabels(), visible=False)
        panel_label(ax, f"({chr(ord('a') + k)})", x=-0.075, y=1.015)

        if k == 0:
            ax.set_title(
                r"$N=3$, $a=60\,\mathrm{mm}$: measured response and nonlinear finite-cylinder predictions",
                loc="left",
                pad=7.0,
                fontweight="bold",
            )
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.63, 1.03),
                frameon=False,
                ncol=3,
                handlelength=2.6,
                columnspacing=1.0,
                fontsize=6.8,
            )

    for ax, ar in zip(main_axes, resid_axes):
        ax.set_xlim(0, PLOT_TMAX)
        ar.set_xlim(0, PLOT_TMAX)
    resid_axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    fig.align_ylabels(main_axes + resid_axes)
    export_figure(fig, OUT_DIR / "chain_three_modal_calibrated_time.pdf")
    export_figure(fig, OUT_DIR / "chain_three_modal_calibrated_time.png", dpi=600)
    plt.close(fig)


def plot_calibrated_diagnostics(
    data, modal_fit, freq_raw, freq_cal, turning_df, metrics_df, lambda_m
):
    set_ns_style()
    fig, axs = plt.subplots(2, 2, figsize=(7.20, 5.85))
    axa, axb, axc, axd = axs.flat

    # (a) Modal frequencies: experiment + bootstrap CI, raw model, calibrated model.
    mode_no = np.arange(1, 4)
    fe = modal_fit["freq"]
    flo, fhi = modal_fit["freq_ci_low"], modal_fit["freq_ci_high"]
    if np.all(np.isfinite(flo)):
        yerr = np.vstack([fe - flo, fhi - fe])
        axa.errorbar(
            mode_no,
            fe,
            yerr=yerr,
            fmt="o",
            ms=5.0,
            capsize=2.6,
            color="#222222",
            label="Experiment (block-bootstrap 95% CI)",
        )
    else:
        axa.plot(mode_no, fe, "o", ms=5.0, color="#222222", label="Experiment")
    axa.plot(
        mode_no,
        freq_raw,
        "--s",
        ms=4.2,
        lw=1.0,
        color="#9B9B9B",
        label=r"Independent ($\lambda_m=1$)",
    )
    axa.plot(
        mode_no,
        freq_cal,
        "-o",
        ms=4.4,
        lw=1.25,
        color="#222222",
        label=rf"Modal-calibrated ($\lambda_m={lambda_m:.3f}$)",
    )
    axa.set_xticks(mode_no)
    axa.set_xlabel("Mode index")
    axa.set_ylabel("Frequency (Hz)")
    axa.legend(frameon=False, fontsize=6.6, loc="upper left")
    panel_label(axa, "(a)", x=-0.09, y=1.02)
    clean_axes(axa)

    # (b) MAC heat map: validates mode identity by spatial pattern, not frequency proximity.
    mac = modal_fit["mac"]
    axb.imshow(mac, vmin=0, vmax=1, cmap="Greys", origin="upper", aspect="equal")
    for i in range(3):
        for j in range(3):
            axb.text(
                j,
                i,
                f"{mac[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if mac[i, j] > 0.58 else "black",
            )
    axb.set_xticks(range(3), [r"$\phi_1^{th}$", r"$\phi_2^{th}$", r"$\phi_3^{th}$"])
    axb.set_yticks(range(3), [r"$f_1^{exp}$", r"$f_2^{exp}$", r"$f_3^{exp}$"])
    axb.set_xlabel("Theoretical mode shape")
    axb.set_ylabel("Experimental spectral mode")
    axb.text(
        0.98,
        1.02,
        "complex MAC",
        transform=axb.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#555555",
    )
    panel_label(axb, "(b)", x=-0.12, y=1.02)
    axb.tick_params(length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)

    # (c) First major turn time, with raw prediction retained as open x.
    q = turning_df.dropna(subset=["first_turn_exp_s", "first_turn_cal_s"])
    if len(q):
        lim = (
            max(
                q.first_turn_exp_s.max(),
                q.first_turn_cal_s.max(),
                q.first_turn_raw_s.max(),
            )
            * 1.14
        )
        axc.plot([0, lim], [0, lim], color="#A0A0A0", lw=0.9, ls=(0, (3, 2)))
        for _, r in q.iterrows():
            s = int(r.site)
            axc.errorbar(
                r.first_turn_exp_s,
                r.first_turn_cal_s,
                xerr=r.first_turn_exp_unc_s,
                yerr=0.5 * data[s].attrs["dt_median"],
                fmt="o",
                ms=5.0,
                capsize=2.0,
                mfc="white",
                mec=SITE_COLOR[s],
                ecolor=SITE_COLOR[s],
                mew=1.15,
                zorder=4,
            )
            axc.scatter(
                r.first_turn_exp_s,
                r.first_turn_raw_s,
                marker="x",
                s=25,
                color="#8F8F8F",
                linewidths=1.0,
                zorder=3,
            )
            axc.text(
                r.first_turn_exp_s + 0.012,
                r.first_turn_cal_s,
                str(s),
                color=SITE_COLOR[s],
                fontsize=7.8,
                va="center",
            )
        axc.set_xlim(0, lim)
        axc.set_ylim(0, lim)
    axc.set_xlabel("Experimental first-major-turn time (s)")
    axc.set_ylabel("Theoretical first-major-turn time (s)")
    axc.text(
        0.98,
        0.05,
        "circles: calibrated   ×: independent",
        transform=axc.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color="#666666",
    )
    panel_label(axc, "(c)", x=-0.09, y=1.02)
    clean_axes(axc)

    # (d) Absolute-time RMSE accumulation: calibrated solid, raw dashed.
    for site in PLOT_ORDER:
        qr = metrics_df[
            (metrics_df.site == site) & (metrics_df.model == "independent")
        ].sort_values("window_s")
        qc = metrics_df[
            (metrics_df.site == site) & (metrics_df.model == "modal-calibrated")
        ].sort_values("window_s")
        axd.plot(
            qr.window_s,
            qr.rmse_deg,
            ls=(0, (3, 2)),
            marker="o",
            ms=3.2,
            mfc="white",
            color=SITE_COLOR[site],
            lw=0.85,
            alpha=0.55,
        )
        axd.plot(
            qc.window_s,
            qc.rmse_deg,
            marker="o",
            ms=3.8,
            color=SITE_COLOR[site],
            lw=1.25,
            label=f"Magnet {site}",
        )
    axd.set_xlabel("Comparison-window length (s)")
    axd.set_ylabel("Absolute-time RMSE (deg)")
    axd.set_ylim(bottom=0)
    axd.legend(frameon=False, ncol=3, fontsize=6.6, loc="upper left")
    axd.text(
        0.98,
        0.05,
        "solid: calibrated   dashed: independent",
        transform=axd.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.5,
        color="#666666",
    )
    panel_label(axd, "(d)", x=-0.09, y=1.02)
    clean_axes(axd)

    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.11, top=0.965, wspace=0.32, hspace=0.38
    )
    export_figure(fig, OUT_DIR / "chain_three_modal_calibrated_diagnostics.pdf")
    export_figure(
        fig, OUT_DIR / "chain_three_modal_calibrated_diagnostics.png", dpi=600
    )
    plt.close(fig)


def plot_calibrated_spectrum(data, tr, modal_fit, freq_raw, freq_cal):
    set_ns_style()
    fig, ax = plt.subplots(figsize=(7.15, 3.15))
    resolutions = []
    for site in PLOT_ORDER:
        f, p, res = spectrum_for_site(data[site], tr)
        resolutions.append(res)
        ax.plot(f, p, color=SITE_COLOR[site], lw=1.25, label=f"Magnet {site}")
    for ft in freq_raw:
        ax.axvline(ft, color="#AAAAAA", lw=0.75, ls=(0, (3, 2)), zorder=0)
    for ft in freq_cal:
        ax.axvline(ft, color="#202020", lw=0.95, ls=(0, (5, 2)), zorder=1)
    fe = modal_fit["freq"]
    flo, fhi = modal_fit["freq_ci_low"], modal_fit["freq_ci_high"]
    for n, ff in enumerate(fe):
        ax.plot(ff, 1.035, marker="v", ms=4.3, color="#202020", clip_on=False)
        if np.isfinite(flo[n]) and np.isfinite(fhi[n]):
            ax.plot(
                [flo[n], fhi[n]], [1.035, 1.035], color="#202020", lw=1.0, clip_on=False
            )
    ax.set_xlim(SPECTRUM_FMIN, SPECTRUM_FMAX)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized spectral density")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.text(
        0.985,
        0.95,
        rf"physical resolution $\approx${np.mean(resolutions):.3f} Hz",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        color="#555555",
    )
    ax.text(
        0.985,
        0.84,
        "gray: independent modes   black dashed: modal-calibrated modes   markers: experiment",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color="#555555",
    )
    panel_label(ax, "(a)", x=-0.075, y=1.02)
    clean_axes(ax)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.18, top=0.93)
    export_figure(fig, OUT_DIR / "chain_three_modal_spectrum.pdf")
    export_figure(fig, OUT_DIR / "chain_three_modal_spectrum.png", dpi=600)
    plt.close(fig)


def run_calibrated_analysis():
    print("=" * 94)
    print(
        "N=3, a=60 mm | STRICT-AUDIT v4.1 modal identification + nonlinear finite-cylinder dynamics"
    )
    print("=" * 94)
    print(f"Finite-cylinder core: {CORE_PATH}")
    print("Stage A: independent model uses calibrated M_i with lambda_m=1.")
    print(
        "Stage B: ONE magnetic-energy scale lambda_m is identified from modes 2 and 3 ONLY."
    )
    print(
        "No waveform/arrival/phase/amplitude/RMSE data are used to identify lambda_m.\n"
    )

    data, tr = prepare_experiment()
    print(f"Detected release time: t_r = {tr:.6f} s")
    for s in SITE_ORDER:
        d = data[s]
        print(
            f"Magnet {s}: n={len(d)}, fs={d.attrs['fs']:.3f} Hz, "
            f"eq={d.attrs['theta_eq_exp_deg']:.3f} deg, "
            f"tail sigma={d.attrs['tail_sigma_deg']:.3f} deg, invalid={d.attrs['n_invalid']}"
        )

    print("\nBuilding/loading exact-distance finite-cylinder lookup ...")
    kernel, lookup, raw_model, raw_eq_info, theta_eq_raw, freq_raw, modes_raw, H_raw = (
        build_model()
    )
    print("Independent equilibrium [deg] =", np.round(np.rad2deg(theta_eq_raw), 6))
    print("Independent modes [Hz]       =", np.round(freq_raw, 6))

    print("\nMultichannel experimental modal identification ...")
    modal_fit = identify_experimental_modes(data, tr, modes_raw)
    exp_freq_theory_order = experimental_freq_in_theory_order(modal_fit)
    print("Experimental shared f (sorted) [Hz] =", np.round(modal_fit["freq"], 6))
    print(
        "Experimental f in THEORY mode order [Hz] =", np.round(exp_freq_theory_order, 6)
    )
    print(f"Joint modal fit RMS           = {modal_fit['rms_deg']:.4f} deg")
    print("Complex MAC matrix:")
    print(np.array2string(modal_fit["mac"], precision=4, suppress_small=True))
    print("Assigned MAC                 =", np.round(modal_fit["mac_assigned"], 5))
    if np.all(np.isfinite(modal_fit["freq_ci_low"])):
        for i in range(3):
            print(
                f"  sorted spectral f{i + 1}: {modal_fit['freq'][i]:.6f} Hz  "
                f"95% block-bootstrap CI [{modal_fit['freq_ci_low'][i]:.6f}, {modal_fit['freq_ci_high'][i]:.6f}]"
            )
        print(
            f"Bootstrap successes          = {len(modal_fit['bootstrap_freq'])}/{BOOTSTRAP_N}"
        )

    cal = calibrate_coupling_scale(raw_model, exp_freq_theory_order)
    lambda_m = cal["lambda_m"]

    print("\nModal calibration of magnetic interaction energy")
    print(f"lambda_m                     = {lambda_m:.6f}")
    print(f"equivalent moment scale sqrt(lambda_m) = {np.sqrt(lambda_m):.6f}")
    print("Calibrated modes [Hz]        =", np.round(cal["freq"], 6))
    print(
        "Relative mode errors [%]     =",
        np.round(
            100 * (cal["freq"] - exp_freq_theory_order) / exp_freq_theory_order, 3
        ),
    )
    print(
        "lambda_m scales the interaction energy; individual magnetizations remain fixed."
    )

    raw_theory = simulate_full_nonlinear(
        raw_model, theta_eq_raw, data, tr, max(PLOT_TMAX, 3.0)
    )
    cal_theory = simulate_full_nonlinear(
        cal["model"], cal["theta_eq"], data, tr, max(PLOT_TMAX, 3.0)
    )

    # Sensitivity calculations.

    print("\nWindow and numerical diagnostics")

    # 1) Modal-window sensitivity: statistical bootstrap CIs alone do not include
    #    nonstationarity / window-selection systematics.
    win_audit = modal_window_and_lambda_audit(data, tr, raw_model, modes_raw, modal_fit)
    win_audit.to_csv(
        OUT_DIR / "chain_three_modal_window_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    good = (
        win_audit.dropna(subset=["lambda_m"])
        if "lambda_m" in win_audit
        else pd.DataFrame()
    )
    if len(good):
        print("Modal-window sensitivity:")
        print(
            good[
                [
                    "tmin_s",
                    "tmax_s",
                    "f1_Hz",
                    "f2_Hz",
                    "f3_Hz",
                    "MAC1",
                    "MAC2",
                    "MAC3",
                    "lambda_m",
                ]
            ].to_string(index=False, float_format=lambda x: f"{x:.6f}")
        )
        print(
            "lambda_m window range       = "
            f"[{good.lambda_m.min():.6f}, {good.lambda_m.max():.6f}]"
        )
        for n in (1, 2, 3):
            col = f"f{n}_Hz"
            print(
                f"f{n} window range [Hz]       = [{good[col].min():.6f}, {good[col].max():.6f}]"
            )

    # 2) Bootstrap propagation into lambda_m (conditional/statistical uncertainty).
    lam_boot = bootstrap_lambda_audit(raw_model, modal_fit)
    lam_boot.to_csv(
        OUT_DIR / "chain_three_lambda_bootstrap.csv", index=False, encoding="utf-8-sig"
    )
    if len(lam_boot) >= 20:
        q = np.percentile(lam_boot.lambda_m, [2.5, 50, 97.5])
        print(
            f"lambda_m block-bootstrap 95% CI = [{q[0]:.6f}, {q[2]:.6f}] (median {q[1]:.6f})"
        )
        print(
            "NOTE: this CI is conditional on the three-mode damped-sinusoid model; use the window range above as a systematic audit."
        )

    # 3) Leave-one-mode-out calibration consistency.  A single scalar correction
    #    is defensible only if modes 2 and 3 imply compatible lambda_m values.
    lam2, pred2, _ = _calibrate_scale_for_modes(raw_model, exp_freq_theory_order, (1,))
    lam3, pred3, _ = _calibrate_scale_for_modes(raw_model, exp_freq_theory_order, (2,))
    print("Leave-one-mode-out magnetic scale:")
    print(
        f"  lambda from mode 2 only    = {lam2:.6f}; predicts f3={pred2[2]:.6f} Hz "
        f"(err={100 * (pred2[2] - exp_freq_theory_order[2]) / exp_freq_theory_order[2]:+.3f}%)"
    )
    print(
        f"  lambda from mode 3 only    = {lam3:.6f}; predicts f2={pred3[1]:.6f} Hz "
        f"(err={100 * (pred3[1] - exp_freq_theory_order[1]) / exp_freq_theory_order[1]:+.3f}%)"
    )
    print(
        f"  relative lambda mismatch   = {abs(lam2 - lam3) / (0.5 * (lam2 + lam3)) * 100:.2f}%"
    )

    # 4) Release-state static consistency.  Before release, sites 3 and 4 are free
    #    while site 5 is held; their model torque residuals should therefore be small.
    torque_audit = constrained_release_torque_audit(
        cal["model"], cal["theta_eq"], cal_theory
    )
    torque_audit.to_csv(
        OUT_DIR / "chain_three_release_torque_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("Measured release-state model torque audit:")
    print(torque_audit.to_string(index=False, float_format=lambda x: f"{x:.6e}"))
    print(
        "Interpret sites 3 and 4 only for pre-release quasi-static consistency; site 5 is externally held."
    )
    print(
        "CAUTION: this torque audit is conditional on Tracker xi being the same local generalized angle as the model (up to a constant zero offset)."
    )

    theories = {"independent": raw_theory, "modal-calibrated": cal_theory}
    metrics_df = metrics_for_models(data, theories, METRIC_WINDOWS_V3)
    print("\nAbsolute-time waveform metrics (NO temporal realignment)")
    showcols = [
        "model",
        "site",
        "window_s",
        "rmse_deg",
        "mae_deg",
        "nrmse_span",
        "pearson_r",
        "r2",
    ]
    print(
        metrics_df[showcols].to_string(index=False, float_format=lambda x: f"{x:.5f}")
    )

    tdf = major_turning_times(data, raw_theory, cal_theory)
    print("\nFirst MAJOR turning times (40% first-window amplitude criterion)")
    print(tdf.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    # Numerical audit remains on the calibrated trajectory.  It tests only numerical convergence.
    print("\nNumerical quadrature/spline audit on calibrated trajectory ...")
    audit_df = numerical_audit(lookup, cal_theory)
    audit_df.to_csv(
        OUT_DIR / "chain_three_numerical_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fr = audit_df.relative_diff.replace([np.inf, -np.inf], np.nan).dropna()
    if len(fr):
        print(f"median relative torque sensitivity = {100 * np.median(fr):.4f}%")
        print(f"95th percentile sensitivity       = {100 * np.percentile(fr, 95):.4f}%")
    print(f"max absolute torque difference    = {audit_df.abs_diff_Nm.max():.3e} N m")

    # Save quantitative products.
    metrics_df.to_csv(
        OUT_DIR / "chain_three_metrics.csv", index=False, encoding="utf-8-sig"
    )
    tdf.to_csv(
        OUT_DIR / "chain_three_turning_times.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        {
            "mode": [1, 2, 3],
            "f_exp_Hz": modal_fit["freq"],
            "f_exp_ci_low_Hz": modal_fit["freq_ci_low"],
            "f_exp_ci_high_Hz": modal_fit["freq_ci_high"],
            "f_independent_Hz": freq_raw,
            "f_modal_calibrated_Hz": cal["freq"],
            "MAC_assigned": modal_fit["mac_assigned"],
        }
    ).to_csv(
        OUT_DIR / "chain_three_modal_identification.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if len(modal_fit["bootstrap_freq"]):
        pd.DataFrame(
            modal_fit["bootstrap_freq"], columns=["f1_Hz", "f2_Hz", "f3_Hz"]
        ).to_csv(
            OUT_DIR / "chain_three_modal_bootstrap.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # Reuse processed-data writer for calibrated theory, then rename clearly.
    save_processed(data, cal_theory, tr)
    oldp = OUT_DIR / "chain_three_full_nonlinear_processed.csv"
    newp = OUT_DIR / "chain_three_processed_modal_calibrated.csv"
    if oldp.exists():
        if newp.exists():
            newp.unlink()
        oldp.rename(newp)

    plot_calibrated_time(data, raw_theory, cal_theory, metrics_df, lambda_m)
    plot_calibrated_diagnostics(
        data, modal_fit, freq_raw, cal["freq"], tdf, metrics_df, lambda_m
    )
    plot_calibrated_spectrum(data, tr, modal_fit, freq_raw, cal["freq"])

    print("\nSaved to:")
    print(OUT_DIR)
    for name in [
        "chain_three_modal_calibrated_time.pdf/png",
        "chain_three_modal_calibrated_diagnostics.pdf/png",
        "chain_three_modal_spectrum.pdf/png",
        "chain_three_metrics.csv",
        "chain_three_turning_times.csv",
        "chain_three_modal_identification.csv",
        "chain_three_modal_bootstrap.csv",
        "chain_three_processed_modal_calibrated.csv",
        "chain_three_numerical_audit.csv",
        "chain_three_modal_window_sensitivity.csv",
        "chain_three_lambda_bootstrap.csv",
        "chain_three_release_torque_audit.csv",
    ]:
        print(" ", name)


if __name__ == "__main__":
    run_calibrated_analysis()
