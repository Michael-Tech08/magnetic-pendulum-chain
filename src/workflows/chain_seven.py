# -*- coding: utf-8 -*-
"""7-pendulum trajectories, modes and energy transport.

Finite-cylinder interactions are evaluated for all magnet pairs. The coupling
scale is fixed at its three-pendulum calibration value. Local energies use the
symmetric half-pair partition; currents across a cut sum all crossing pairs.
Tracker observations and release conditions use the original data processing.
SI units are used in calculations, with angle plots displayed in degrees.
"""

from __future__ import annotations

from src.visualization.style import save_figure as export_figure

from project_config import PROJECT_ROOT, PAPER_DATA_DIR, FIGURES_DIR, CACHE_DIR

import os
import re
import sys
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.optimize import least_squares, linear_sum_assignment, brentq, minimize_scalar
from scipy.signal import (
    medfilt,
    savgol_filter,
    find_peaks,
    periodogram,
    stft,
    fftconvolve,
)

# 0. USER / PROJECT CONFIGURATION

ROOT = PAPER_DATA_DIR
CODE_DIR = ROOT / "代码"
DATA_DIR = PAPER_DATA_DIR / "Michael Yau Awards"
SCRIPT_DIR = Path(__file__).resolve().parent

OUT_ROOT = FIGURES_DIR / "chain_seven"
MAIN_DIR = OUT_ROOT / "main"
SUPP_DIR = OUT_ROOT / "supplementary"
CSV_DIR = OUT_ROOT / "tables"
CACHE_DIR = CACHE_DIR
for _p in (OUT_ROOT, MAIN_DIR, SUPP_DIR, CSV_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("CHAIN_SEVEN_QUICK", "0").strip() == "1"
SAVE_PNG_DPI = 260 if QUICK else 600
RNG_SEED = 20260829

FILE_CANDIDATES = {
    i: [
        DATA_DIR / f"7个摆摆动视频{i}号磁铁运动数据.txt",
        DATA_DIR / f"7个摆摆动视频{i}号磁铁运动数据(2).txt",
        DATA_DIR / f"7个摆摆动视频{i}号磁铁运动数据(1).txt",
        (PAPER_DATA_DIR / "代码" / f"7个摆摆动视频{i}号磁铁运动数据.txt"),
        (PAPER_DATA_DIR / "代码" / f"7个摆摆动视频{i}号磁铁运动数据(2).txt"),
        (PAPER_DATA_DIR / "代码" / f"7个摆摆动视频{i}号磁铁运动数据(1).txt"),
    ]
    for i in range(1, 8)
}

SITE_ORDER = [1, 2, 3, 4, 5, 6, 7]  # physical left -> right
PLOT_ORDER = [7, 6, 5, 4, 3, 2, 1]  # release end -> far end
N_SITES = len(SITE_ORDER)
RELEASE_SITE = 7
OBS_ORIGIN_SITE = 4  # fixed Tracker polar origin pivot
TRACKER_SIGN = {i: +1.0 for i in SITE_ORDER}

# Fixed geometry / mechanics, identical to the N=3 reference calculation.
A = 0.060  # m
R_MAG = 0.0125  # m
T_MAG = 0.003  # m
L_EFFECTIVE = 0.200  # m, pivot to magnetic-centre coordinate
I_EFF = 4.1889134045262037e-4  # kg m^2
BETA = 0.05997938  # s^-1
C_ROT = 2.0 * I_EFF * BETA
K_G = 2.906691060e-2  # N m rad^-1

# Independent field-scan magnetizations, magnets 1..7.
M_KA_M = {
    1: 376.0716,
    2: 337.7114,
    3: 447.5570,
    4: 434.1561,
    5: 451.2323,
    6: 440.4404,
    7: 410.1925,
}
M_VALUES = np.array([M_KA_M[i] for i in SITE_ORDER], float) * 1e3
EPS_VALUES = np.array([+1.0 if i % 2 == 1 else -1.0 for i in SITE_ORDER], float)

LAMBDA_FROM_N3 = 0.473305

# Lookup fidelity.  Full mode reproduces the N=3 81 x 81 / 8 x 16 audit setting.
THETA_MAX_DEG = 30.0
THETA_GRID_N = 7 if QUICK else 81
QUAD_N_R = 4 if QUICK else 8
QUAD_N_PHI = 8 if QUICK else 16

# Experiment processing.
TAIL_EQUILIBRIUM_DURATION = 8.0
SG_WINDOW = 7
SG_POLY = 3
SPIKE_RESIDUAL_DEG = 4.0
SPIKE_OMEGA_DEG_S = 180.0
EXP_SCATTER_EVERY = 2
RELEASE_SEARCH_WINDOW_S = (3.50, 4.15)
SET_INITIAL_VELOCITY_ZERO = True

# Time windows relative to release.
MAIN_TMAX = 8.0
EARLY_TMAX = 2.40
TF_TMAX = 8.0 if QUICK else 20.0
PHASE_TMAX = 8.0
METRIC_WINDOWS = [0.5, 1.0, 1.5, 2.4, 4.0, 8.0]

# Modal fit uses only the seven-channel common window.
MODAL_TMIN_AFTER_COMMON_START = 0.05
MODAL_TMAX_REL = 12.0 if QUICK else 20.0
MODAL_FREQ_RANGE = (1.05, 2.40)
BOOTSTRAP_N = 4 if QUICK else 240
BOOTSTRAP_BLOCK_S = 0.70

# ODE tolerances.
SOLVER_MAX_STEP = 0.02 if QUICK else 0.0025
SOLVER_RTOL = 1e-7 if QUICK else 2e-10
SOLVER_ATOL = 1e-9 if QUICK else 2e-12

# First-major-turn definition, matching the N=3 operational event idea.
TURN_TMAX = 2.80
TURN_MIN_EXCURSION_DEG = 0.75
TURN_NOISE_MULTIPLIER = 3.0
TURN_MIN_DISTANCE_S = 0.12

# Time-frequency settings.
WAVELET_W0 = 6.0
WAVELET_COI_EFOLD = np.sqrt(2.0)
WAVELET_FREQS = np.linspace(0.7, 2.6, 64 if QUICK else 260)
STFT_WINDOW_S = 4.22

SITE_COLOR = {
    1: "#38598C",
    2: "#3B76A8",
    3: "#2F7F79",
    4: "#7D8F35",
    5: "#B18A2B",
    6: "#C56B2A",
    7: "#8C2F39",
}
THEORY_COLOR = "#111111"
RAW_MODEL_COLOR = "#A9A9A9"
MODE_COLORS = [
    "#3568A8",
    "#5A91B5",
    "#2A8C82",
    "#6C9144",
    "#B88C1D",
    "#B85C2B",
    "#9A365B",
]


def core_path() -> Path:
    return PROJECT_ROOT / "src/backends/cylinder_chain.py"


def load_core():
    candidates = [
        CODE_DIR / "cylinder_chain.py",
        core_path(),
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            "Finite-cylinder physics core cannot be located or materialized"
        )
    spec = importlib.util.spec_from_file_location("chain_seven_cylinder", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, path


CORE, CORE_PATH = load_core()

# 2. STYLE / SAFE I/O


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 8.3,
            "axes.labelsize": 9.1,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.1,
            "axes.linewidth": 0.78,
            "lines.linewidth": 1.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def clean_ax(ax, grid=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.0, width=0.68)
    if grid:
        ax.grid(True, axis="y", lw=0.45, alpha=0.16, zorder=0)


def panel(ax, label, x=-0.095, y=1.035):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.3,
        fontweight="bold",
        clip_on=False,
    )


def save_fig(fig, folder: Path, stem: str):
    folder.mkdir(parents=True, exist_ok=True)
    export_figure(fig, folder / f"{stem}.pdf")
    folder.mkdir(parents=True, exist_ok=True)
    export_figure(fig, folder / f"{stem}.png", dpi=SAVE_PNG_DPI)
    plt.close(fig)


def write_table(df: pd.DataFrame, name: str):
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_DIR / name, index=False, encoding="utf-8-sig")


# 3. TRACKER DATA: LOAD, CLEAN, EQUILIBRIUM, RELEASE


def choose_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("Cannot find any candidate:\n" + "\n".join(map(str, paths)))


def decode_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="ignore")


def estimate_frame_period(t):
    """Estimate one-frame period without the 0.033/0.034 s timestamp-rounding bias.

    Tracker exports time to 1 ms, so median(diff(t)) is biased to 0.033 s.
    We exclude multi-frame gaps and average the one-frame intervals instead.
    """
    t = np.asarray(t, float)
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if len(dt) < 3:
        raise ValueError("Too few timestamps to estimate frame period")
    med = float(np.median(dt))
    one = dt[dt < 1.5 * med]
    if len(one) < 3:
        one = dt
    return float(np.mean(one))


def load_tracker_txt(path: Path, sign=1.0) -> pd.DataFrame:
    num_re = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
    rows = []
    for line in decode_text(path).splitlines():
        vals = num_re.findall(line)
        if len(vals) < 2:
            continue
        tt = float(vals[0])
        th = sign * float(vals[1])
        om = sign * float(vals[2]) if len(vals) >= 3 else np.nan
        rows.append((tt, th, om))
    df = pd.DataFrame(rows, columns=["t", "theta_raw_deg", "omega_tracker_deg_s"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["t", "theta_raw_deg"])
    df = df.sort_values("t").drop_duplicates("t", keep="first").reset_index(drop=True)
    if len(df) < 100:
        raise ValueError(f"Too few numeric samples in {path}")
    dt_frame = estimate_frame_period(df.t.to_numpy(float))
    dt = np.diff(df.t.to_numpy(float))
    dt = dt[dt > 0]
    df.attrs["dt_median_raw"] = float(np.median(dt))
    df.attrs["dt_frame"] = dt_frame
    df.attrs["dt_median"] = dt_frame  # compatibility with downstream code
    df.attrs["fs"] = 1.0 / dt_frame
    df.attrs["path"] = str(path)
    df.attrs["max_gap_s"] = float(np.max(dt)) if len(dt) else np.nan
    df.attrs["missing_frame_gaps"] = int(np.sum(dt > 1.5 * dt_frame))
    return df


def local_mad(x, k=9):
    if k % 2 == 0:
        k += 1
    med = medfilt(x, kernel_size=k)
    mad = medfilt(np.abs(x - med), kernel_size=k)
    floor = 1.4826 * np.median(np.abs(x - np.median(x)))
    return np.maximum(1.4826 * mad, max(1e-6, 0.15 * float(floor)))


def clean_tracker(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    th = out.theta_raw_deg.to_numpy(float)
    om = out.omega_tracker_deg_s.to_numpy(float)
    med5 = medfilt(th, kernel_size=5)
    resid = th - med5
    scale = local_mad(resid, 9)
    bad_geom = (np.abs(resid) > SPIKE_RESIDUAL_DEG) & (np.abs(resid) > 8.0 * scale)
    bad_omega = (
        np.isfinite(om) & (np.abs(om) > SPIKE_OMEGA_DEG_S) & (np.abs(resid) > 2.0)
    )
    bad = bad_geom | bad_omega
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
    if np.sum(good) < 5:
        raise RuntimeError("Too few valid Tracker angle samples after cleaning")
    th_clean[~good] = np.interp(out.loc[~good, "t"], out.loc[good, "t"], th_clean[good])

    # Savitzky-Golay derivative is evaluated on a uniform auxiliary grid,
    # because Tracker timestamps are rounded to 1 ms and can contain gaps.
    dt = float(out.attrs["dt_frame"])
    tu = np.arange(float(out.t.min()), float(out.t.max()) + 0.5 * dt, dt)
    yu = np.interp(tu, out.t.to_numpy(float), th_clean)
    w = min(SG_WINDOW, len(yu) - (1 - len(yu) % 2))
    w = max(w, 5)
    if w % 2 == 0:
        w -= 1
    p = min(SG_POLY, w - 2)
    ysg_u = savgol_filter(yu, w, p, mode="interp")
    osg_u = savgol_filter(yu, w, p, deriv=1, delta=dt, mode="interp")
    out["invalid_tracker"] = bad
    out["theta_clean_deg"] = th_clean
    out["theta_sg_deg"] = np.interp(out.t, tu, ysg_u)
    out["omega_sg_deg_s"] = np.interp(out.t, tu, osg_u)
    out.attrs.update(df.attrs)
    out.attrs["n_invalid"] = int(np.sum(bad))
    return out


def robust_tail_equilibrium(df: pd.DataFrame):
    tmax = float(df.t.max())
    x = df.loc[df.t >= tmax - TAIL_EQUILIBRIUM_DURATION, "theta_clean_deg"].to_numpy(
        float
    )
    med = float(np.median(x))
    sig = float(1.4826 * np.median(np.abs(x - med)))
    return med, sig


def detect_release_time(df: pd.DataFrame):
    """Detect release from the terminal magnet's held plateau to sustained motion.

    Returns the midpoint between the last held sample and the first sustained
    departure sample.  This is intentionally independent of trajectory fitting.
    """
    lo, hi = RELEASE_SEARCH_WINDOW_S
    w = df[(df.t >= lo) & (df.t <= hi)].copy()
    if len(w) < 12:
        raise ValueError("Release search window has too few points")
    t = w.t.to_numpy(float)
    y = w.theta_sg_deg.to_numpy(float)
    v = w.omega_sg_deg_s.to_numpy(float)

    # Estimate the held plateau from the central pre-release portion.
    pre = (t >= max(lo, 3.60)) & (t <= min(3.82, hi))
    if np.sum(pre) < 5:
        pre = np.arange(len(t)) < max(5, len(t) // 3)
    hold = float(np.median(y[pre]))
    sig_y = max(1e-6, float(1.4826 * np.median(np.abs(y[pre] - hold))))
    v0 = float(np.median(v[pre]))
    sig_v = max(1e-6, float(1.4826 * np.median(np.abs(v[pre] - v0))))
    angle_thr = max(0.30, 5.0 * sig_y)
    vel_thr = max(8.0, 5.0 * sig_v)

    # Require three consecutive samples moving away from the positive held angle.
    dep = (y < hold - angle_thr) & (v < -vel_thr)
    idx = None
    for j in range(len(dep) - 2):
        if dep[j] and dep[j + 1] and dep[j + 2]:
            idx = j
            break
    if idx is None:
        # Conservative fallback: first sustained large negative velocity.
        dep = v < -vel_thr
        for j in range(len(dep) - 2):
            if dep[j] and dep[j + 1] and dep[j + 2]:
                idx = j
                break
    if idx is None:
        raise RuntimeError("Could not identify a sustained N=7 release event")
    prev = max(0, idx - 1)
    tr = 0.5 * (t[prev] + t[idx])
    unc = 0.5 * abs(t[idx] - t[prev])
    return (
        float(tr),
        float(unc),
        {
            "hold_level_deg": hold,
            "angle_threshold_deg": angle_thr,
            "velocity_threshold_deg_s": vel_thr,
            "last_hold_time_s": float(t[prev]),
            "first_departure_time_s": float(t[idx]),
        },
    )


def prepare_experiment():
    data = {}
    for site in SITE_ORDER:
        p = choose_existing(FILE_CANDIDATES[site])
        d = clean_tracker(load_tracker_txt(p, TRACKER_SIGN[site]))
        eq, sig = robust_tail_equilibrium(d)
        d["eta_raw_deg"] = d.theta_raw_deg - eq
        d["eta_clean_deg"] = d.theta_clean_deg - eq
        d["eta_sg_deg"] = d.theta_sg_deg - eq
        d.attrs["tail_equilibrium_deg"] = eq
        d.attrs["tail_sigma_deg"] = sig
        data[site] = d
    tr, tr_unc, tr_meta = detect_release_time(data[RELEASE_SITE])
    for d in data.values():
        d["tau"] = d.t - tr
    return data, tr, tr_unc, tr_meta


# 4. FIXED-ORIGIN OBSERVATION GEOMETRY


def site_X(site, a=A):
    return (int(site) - int(OBS_ORIGIN_SITE)) * float(a)


def observation_angle(theta, site, a=A, l=L_EFFECTIVE):
    theta = np.asarray(theta, float)
    X = site_X(site, a)
    return np.arctan2(X + l * np.sin(theta), l * np.cos(theta))


def observation_delta(theta, theta_eq, site, a=A, l=L_EFFECTIVE):
    d = observation_angle(theta, site, a, l) - float(
        observation_angle(theta_eq, site, a, l)
    )
    return np.arctan2(np.sin(d), np.cos(d))


def observation_jacobian(theta, site, a=A, l=L_EFFECTIVE):
    theta = np.asarray(theta, float)
    X = site_X(site, a)
    ll = float(l)
    return (ll * ll + X * ll * np.sin(theta)) / (
        X * X + ll * ll + 2 * X * ll * np.sin(theta)
    )


def inverse_observation_eta(theta_eq, eta, eta_dot=None, a=A, l=L_EFFECTIVE):
    theta_eq = np.asarray(theta_eq, float).reshape(N_SITES)
    eta = np.asarray(eta, float)
    squeeze = eta.ndim == 1
    E = eta.reshape(N_SITES, 1) if squeeze else eta
    if E.shape[0] != N_SITES:
        raise ValueError(E.shape)
    ED = None
    if eta_dot is not None:
        ed = np.asarray(eta_dot, float)
        ED = ed.reshape(N_SITES, 1) if squeeze else ed
        if ED.shape != E.shape:
            raise ValueError("eta_dot shape mismatch")
    xi = np.empty_like(E)
    omega = np.empty_like(E) if ED is not None else None
    min_jac = np.inf
    closure = 0.0
    for k, site in enumerate(SITE_ORDER):
        X = site_X(site, a)
        aeq = float(observation_angle(theta_eq[k], site, a, l))
        alpha = aeq + E[k]
        arg = (X / l) * np.cos(alpha)
        if np.any(np.abs(arg) > 1 + 1e-10):
            raise RuntimeError(f"No real observation inverse at site {site}")
        th0 = alpha - np.arcsin(np.clip(arg, -1, 1))
        th = th0 + 2 * np.pi * np.round((theta_eq[k] - th0) / (2 * np.pi))
        xi[k] = th - theta_eq[k]
        jac = observation_jacobian(th, site, a, l)
        if np.any(jac <= 0):
            raise RuntimeError(f"Non-monotone observation map at site {site}")
        min_jac = min(min_jac, float(np.min(jac)))
        if ED is not None:
            omega[k] = ED[k] / jac
        back = observation_delta(th, theta_eq[k], site, a, l)
        closure = max(
            closure,
            float(np.max(np.abs(np.arctan2(np.sin(back - E[k]), np.cos(back - E[k]))))),
        )
    audit = {"min_jacobian": min_jac, "max_closure_deg": float(np.rad2deg(closure))}
    if squeeze:
        xi = xi[:, 0]
        omega = None if omega is None else omega[:, 0]
    return xi, omega, audit


def observation_modes(theta_eq, modes):
    Hobs = np.diag(
        [float(observation_jacobian(theta_eq[k], s)) for k, s in enumerate(SITE_ORDER)]
    )
    return Hobs @ np.asarray(modes, float), Hobs


def audit_observation_domain(theta_max_deg=THETA_MAX_DEG):
    th = np.deg2rad(np.linspace(-theta_max_deg, theta_max_deg, 2001))
    rows = []
    for s in SITE_ORDER:
        jac = observation_jacobian(th, s)
        rows.append(
            {
                "site": s,
                "min_jacobian": float(np.min(jac)),
                "max_jacobian": float(np.max(jac)),
            }
        )
        if np.min(jac) <= 0:
            raise RuntimeError(
                f"Observation map is non-monotone for site {s} within lookup domain"
            )
    return pd.DataFrame(rows)


# 5. FINITE-CYLINDER N=7 MODEL


class MechFixed:
    def __init__(self):
        self.l = L_EFFECTIVE
        self.inertia = I_EFF
        self.beta = BETA
        self.kg = K_G


class CouplingScaledChainModel(CORE.ChainModel):
    def __init__(self, lookup, mech, M_values, eps_values, a, scale=1.0):
        super().__init__(lookup, mech, M_values, eps_values, a)
        self.coupling_scale = float(scale)

    def pair_factor(self, i, j):
        return self.coupling_scale * super().pair_factor(i, j)


def build_lookup():
    kernel = CORE.CylinderKernel(
        R=R_MAG, thickness=T_MAG, l=L_EFFECTIVE, n_r=QUAD_N_R, n_phi=QUAD_N_PHI
    )
    lookup = CORE.GeometryLookup(
        kernel,
        d_values=[k * A for k in range(1, N_SITES)],
        theta_max=np.deg2rad(THETA_MAX_DEG),
        theta_n=THETA_GRID_N,
    )
    return kernel, lookup


def build_model(lookup, scale):
    mdl = CouplingScaledChainModel(lookup, MechFixed(), M_VALUES, EPS_VALUES, A, scale)
    eq_info = mdl.solve_equilibrium()
    eq = np.asarray(eq_info["theta"], float)
    w2, freq, modes, H = mdl.normal_modes(eq)
    H = np.asarray(H, float)

    # Strict equilibrium audit.  A visually plausible stationary state is not
    # sufficient: the branch must be stationary, stable, non-overlapping and
    # comfortably inside the interpolation domain before it is used for modes.
    grad_inf = float(np.max(np.abs(mdl.gradient(eq))))
    eigmin = float(np.min(np.linalg.eigvalsh(H)))
    clearance = float(_minimum_clearance(eq, mdl))
    lookup_margin_deg = float(THETA_MAX_DEG - np.max(np.abs(np.rad2deg(eq))))
    if grad_inf > 1e-6:
        raise RuntimeError(
            f"Equilibrium gradient residual too large: {grad_inf:.3e} N m"
        )
    if eigmin <= 0.0:
        raise RuntimeError(f"Unstable N=7 equilibrium: lambda_min(H)={eigmin:.3e}")
    if clearance < -1e-9:
        raise RuntimeError(
            f"Equilibrium violates 35 mm body clearance: {clearance:.3e} m"
        )
    if lookup_margin_deg < 2.0:
        raise RuntimeError(
            f"Equilibrium is only {lookup_margin_deg:.3f} deg from the lookup boundary; "
            "increase THETA_MAX_DEG."
        )
    eq_info = dict(eq_info)
    eq_info.update(
        {
            "audit_grad_inf": grad_inf,
            "audit_lambda_min_H": eigmin,
            "audit_minimum_clearance_m": clearance,
            "audit_lookup_margin_deg": lookup_margin_deg,
        }
    )
    return mdl, eq_info, eq, np.asarray(freq), np.asarray(modes), H


def trajectory_physics_audit(label, theory, model):
    """Audit interpolation-domain margin and body clearance along a trajectory."""
    th = np.asarray(theory["theta"], float)
    max_angle_deg = float(np.max(np.abs(np.rad2deg(th))))
    margin_deg = float(THETA_MAX_DEG - max_angle_deg)
    min_clear = np.inf
    # The check is inexpensive for N=7 (21 pairs per saved state) and detects
    # a physically invalid trajectory even when the ODE solver itself succeeds.
    for jj in range(th.shape[1]):
        min_clear = min(min_clear, _minimum_clearance(th[:, jj], model))
    if margin_deg <= 0.0:
        raise RuntimeError(f"{label} trajectory left the finite-cylinder lookup domain")
    if min_clear < -1e-9:
        raise RuntimeError(
            f"{label} trajectory violates the 35 mm non-overlap constraint"
        )
    return {
        "model": label,
        "max_abs_theta_deg": max_angle_deg,
        "lookup_margin_deg": margin_deg,
        "minimum_clearance_m": float(min_clear),
    }


# 6. SEVEN-CHANNEL EXPERIMENTAL MODAL IDENTIFICATION


def common_modal_grid(data, tr):
    starts = [float(d.t.min() - tr) for d in data.values()]
    ends = [float(d.t.max() - tr) for d in data.values()]
    t0 = max(starts) + MODAL_TMIN_AFTER_COMMON_START
    t1 = min(min(ends), MODAL_TMAX_REL)
    if t1 - t0 < 8.0:
        raise RuntimeError(f"Common modal window too short: [{t0:.3f},{t1:.3f}] s")
    dt = float(np.median([d.attrs["dt_frame"] for d in data.values()]))
    t = np.arange(t0, t1, dt)
    Y = np.vstack(
        [np.interp(tr + t, data[s].t, data[s].eta_sg_deg) for s in SITE_ORDER]
    )
    return t, Y


def modal_design(t, freqs):
    cols = [np.ones_like(t), t]
    env = np.exp(-BETA * t)
    for f in freqs:
        cols += [env * np.cos(2 * np.pi * f * t), env * np.sin(2 * np.pi * f * t)]
    return np.column_stack(cols)


def initial_frequency_guesses(t, Y, theory_freq=None):
    """Theory-blind seven-frequency initial guesses from the summed site spectrum.

    Six branches are strongly resolved in the present N=7 recording. The seventh
    start is selected from the strongest residual spectral shoulder subject to a
    minimum separation. Theory is used only as a last-resort start, never as a
    fitted target.
    """
    fs = 1.0 / np.median(np.diff(t))
    specs = []
    for y in Y:
        f, p = periodogram(y - np.mean(y), fs=fs, window="hann", scaling="spectrum")
        area = max(float(np.trapezoid(p, f)), 1e-15)
        specs.append(p / area)
    P = np.mean(specs, axis=0)
    mask = (f >= MODAL_FREQ_RANGE[0]) & (f <= MODAL_FREQ_RANGE[1])
    fm, pm = f[mask], P[mask]
    df = float(np.median(np.diff(fm)))
    pk, _ = find_peaks(
        pm,
        distance=max(1, int(round(0.055 / df))),
        prominence=max(np.max(pm) * 0.001, 1e-15),
    )
    chosen = []
    # Strong resolved local peaks first.
    for idx in pk[np.argsort(pm[pk])[::-1]]:
        ff = float(fm[idx])
        if all(abs(ff - g) >= 0.050 for g in chosen):
            chosen.append(ff)
        if len(chosen) == N_SITES:
            break
    # Then use strongest residual bins to represent unresolved shoulders/weak modes.
    if len(chosen) < N_SITES:
        for idx in np.argsort(pm)[::-1]:
            ff = float(fm[idx])
            if all(abs(ff - g) >= 0.050 for g in chosen):
                chosen.append(ff)
            if len(chosen) == N_SITES:
                break
    if len(chosen) == N_SITES:
        return np.sort(np.asarray(chosen, float))
    if theory_freq is not None:
        th = np.sort(np.asarray(theory_freq, float))
        if (
            len(th) == N_SITES
            and np.all(np.isfinite(th))
            and np.all((th > MODAL_FREQ_RANGE[0]) & (th < MODAL_FREQ_RANGE[1]))
        ):
            return th
    raise RuntimeError("Could not construct seven experimental frequency starts")


def fit_shared_modes(t, Y, f0):
    f0 = np.sort(np.asarray(f0, float))
    if len(f0) != N_SITES:
        raise ValueError(f"Expected {N_SITES} modal starts, got {len(f0)}")
    mids = 0.5 * (f0[:-1] + f0[1:])
    lo = np.r_[MODAL_FREQ_RANGE[0], mids]
    hi = np.r_[mids, MODAL_FREQ_RANGE[1]]
    lo = np.minimum(lo, f0 - 0.018)
    hi = np.maximum(hi, f0 + 0.018)
    lo[0] = max(lo[0], MODAL_FREQ_RANGE[0])
    hi[-1] = min(hi[-1], MODAL_FREQ_RANGE[1])

    def solve_linear(freqs, Yin):
        X = modal_design(t, freqs)
        coef = np.linalg.lstsq(X, Yin.T, rcond=None)[0]
        fit = (X @ coef).T
        return coef, fit

    def residual(freqs):
        return (solve_linear(freqs, Y)[1] - Y).ravel()

    res = least_squares(
        residual, f0, bounds=(lo, hi), xtol=2e-12, ftol=2e-12, gtol=2e-12, max_nfev=5000
    )
    freqs = np.sort(res.x)
    coef, fit = solve_linear(freqs, Y)
    C = np.empty((N_SITES, N_SITES), complex)
    for n in range(N_SITES):
        Acoef = coef[2 + 2 * n, :]
        Bcoef = coef[3 + 2 * n, :]
        C[:, n] = Acoef - 1j * Bcoef
        norm = np.linalg.norm(C[:, n])
        if norm > 0:
            C[:, n] /= norm
    rms = float(np.sqrt(np.mean((fit - Y) ** 2)))
    # Information criteria for the seven-mode model (useful audit; no model tuning).
    rss = float(np.sum((fit - Y) ** 2))
    nobs = Y.size
    kpar = N_SITES + Y.shape[0] * (2 + 2 * N_SITES)
    bic = nobs * np.log(max(rss / nobs, 1e-30)) + kpar * np.log(nobs)
    aic = nobs * np.log(max(rss / nobs, 1e-30)) + 2 * kpar
    return {
        "freq": freqs,
        "coef": coef,
        "fit": fit,
        "complex_modes": C,
        "rms_deg": rms,
        "result": res,
        "AIC": aic,
        "BIC": bic,
    }


def complex_mac(E, T):
    E = np.asarray(E, complex)
    T = np.asarray(T, complex)
    M = np.zeros((E.shape[1], T.shape[1]))
    for i in range(E.shape[1]):
        for j in range(T.shape[1]):
            den = np.vdot(E[:, i], E[:, i]).real * np.vdot(T[:, j], T[:, j]).real
            M[i, j] = abs(np.vdot(T[:, j], E[:, i])) ** 2 / den if den > 0 else np.nan
    return M


def assign_mac(mac):
    erow, tcol = linear_sum_assignment(-np.asarray(mac, float))
    ass = np.full(mac.shape[1], -1, int)
    for e, t in zip(erow, tcol):
        ass[t] = e
    vals = np.array([mac[ass[j], j] for j in range(mac.shape[1])])
    return ass, vals


def moving_block_resample(resid, block_n, rng):
    n = resid.shape[1]
    starts = np.arange(0, max(1, n - block_n + 1))
    out = []
    total = 0
    while total < n:
        s = int(rng.choice(starts))
        b = resid[:, s : s + block_n]
        out.append(b)
        total += b.shape[1]
    return np.concatenate(out, axis=1)[:, :n]


def bootstrap_modal_fit(t, Y, fit0):
    rng = np.random.default_rng(RNG_SEED)
    resid = Y - fit0["fit"]
    block = max(3, int(round(BOOTSTRAP_BLOCK_S / np.median(np.diff(t)))))
    rows = []
    for b in range(BOOTSTRAP_N):
        rb = moving_block_resample(resid, block, rng)
        Yb = fit0["fit"] + rb
        try:

            def lin(freqs):
                X = modal_design(t, freqs)
                co = np.linalg.lstsq(X, Yb.T, rcond=None)[0]
                return (X @ co).T

            f0 = fit0["freq"]
            mids = 0.5 * (f0[:-1] + f0[1:])
            lo = np.r_[MODAL_FREQ_RANGE[0], mids]
            hi = np.r_[mids, MODAL_FREQ_RANGE[1]]

            def rr(ff):
                return (lin(ff) - Yb).ravel()

            r = least_squares(
                rr, f0, bounds=(lo, hi), max_nfev=1600, xtol=1e-9, ftol=1e-9, gtol=1e-9
            )
            f = np.sort(r.x)
            rows.append([b, *f])
        except Exception:
            continue
    cols = ["bootstrap"] + [f"f{i}_Hz" for i in range(1, N_SITES + 1)]
    return pd.DataFrame(rows, columns=cols)


# 7. RELEASE-STATE INITIALIZATION AND FULL NONLINEAR SIMULATION


def measured_release_eta(data, tr):
    """Measured centered Tracker observations at release; unavailable sites stay NaN."""
    eta = np.full(N_SITES, np.nan, float)
    src = ["missing_at_release"] * N_SITES
    for k, s in enumerate(SITE_ORDER):
        d = data[s]
        if float(d.t.min()) <= tr <= float(d.t.max()):
            eta[k] = float(np.interp(tr, d.t, d.eta_sg_deg))
            src[k] = "measured"
    return np.deg2rad(eta), src


def _minimum_clearance(theta, model):
    """Minimum bob-centre clearance above the measured 35 mm body diameter."""
    theta = np.asarray(theta, float)
    diameter = float(getattr(CORE, "MIN_CENTER_SEPARATION_MM", 35.0)) * 1e-3
    vals = []
    for i in range(N_SITES):
        for j in range(i + 1, N_SITES):
            d = (j - i) * model.a
            rho = CORE.center_separation(d, theta[i], theta[j], model.mech.l)
            vals.append(float(rho) - diameter)
    return float(np.min(vals))


def _infer_missing_release_angle(model, theta_eq, theta_fixed, idx):
    """Infer one unavailable release angle from a local constrained equilibrium.

    All other generalized coordinates are held at their observation-inverted
    release values.  Candidate roots of dV/dtheta_idx=0 are searched across the
    lookup domain.  A locally stable root with non-overlapping bodies is chosen
    on the equilibrium-connected branch (nearest theta_eq[idx]).
    """
    theta_eq = np.asarray(theta_eq, float)
    base = np.asarray(theta_fixed, float).copy()
    lim = 0.94 * float(model.lookup.theta_max)

    def state(x):
        th = base.copy()
        th[idx] = float(x)
        return th

    def g(x):
        th = state(x)
        if _minimum_clearance(th, model) < -1e-9:
            return np.nan
        return float(model.gradient(th)[idx])

    grid = np.linspace(-lim, lim, 321)
    gv = np.array([g(x) for x in grid], float)
    roots = []
    for a, b, ga, gb in zip(grid[:-1], grid[1:], gv[:-1], gv[1:]):
        if not (np.isfinite(ga) and np.isfinite(gb)):
            continue
        if ga == 0.0:
            roots.append(float(a))
            continue
        if ga * gb < 0.0:
            try:
                roots.append(
                    float(
                        brentq(
                            lambda x: g(x), a, b, xtol=1e-13, rtol=1e-13, maxiter=200
                        )
                    )
                )
            except Exception:
                pass

    candidates = []
    for r in roots:
        th = state(r)
        if _minimum_clearance(th, model) < -1e-9:
            continue
        Hii = float(model.hessian(th)[idx, idx])
        gres = abs(float(model.gradient(th)[idx]))
        if Hii > 0.0 and gres < 1e-6:
            candidates.append(
                (abs(r - theta_eq[idx]), model.total_potential(th), r, Hii, gres)
            )

    if candidates:
        candidates.sort(key=lambda z: (z[0], z[1]))
        _, _, r, Hii, gres = candidates[0]
        return float(r), {
            "method": "constrained_static_root",
            "Hii": Hii,
            "gradient_residual": gres,
        }

    # Rare fallback: minimize the squared constrained gradient on a local branch.
    half = np.deg2rad(7.0)
    lo = max(-lim, float(theta_eq[idx] - half))
    hi = min(+lim, float(theta_eq[idx] + half))

    def objective(x):
        gx = g(x)
        return 1e12 if not np.isfinite(gx) else gx * gx

    res = minimize_scalar(
        objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
    )
    r = float(res.x)
    th = state(r)
    gres = abs(float(model.gradient(th)[idx]))
    Hii = float(model.hessian(th)[idx, idx])
    if (
        (not res.success)
        or gres > 2e-5
        or Hii <= 0.0
        or _minimum_clearance(th, model) < -1e-9
    ):
        raise RuntimeError(
            "Could not infer a stable constrained release state for the missing site"
        )
    return r, {
        "method": "constrained_static_minimum",
        "Hii": Hii,
        "gradient_residual": gres,
    }


def build_release_state(model, theta_eq, data, tr):
    """Build the physical release state without inventing missing Tracker data."""
    eta_meas, src = measured_release_eta(data, tr)
    eta_seed = np.where(np.isfinite(eta_meas), eta_meas, 0.0)
    xi_seed, _, audit = inverse_observation_eta(theta_eq, eta_seed)
    theta0 = np.asarray(theta_eq, float) + xi_seed

    infer_meta = {}
    for k, s in enumerate(SITE_ORDER):
        if np.isfinite(eta_meas[k]):
            continue
        theta0[k], meta = _infer_missing_release_angle(model, theta_eq, theta0, k)
        eta_seed[k] = float(observation_delta(theta0[k], theta_eq[k], s))
        src[k] = "constrained_static_equilibrium_given_measured_others"
        infer_meta[s] = meta

    xi0 = theta0 - np.asarray(theta_eq, float)
    clearance = _minimum_clearance(theta0, model)
    if clearance < -1e-9:
        raise RuntimeError(
            "Release state violates the measured 35 mm body non-overlap constraint"
        )
    return (
        eta_seed,
        xi0,
        theta0,
        src,
        {"inverse": audit, "inferred": infer_meta, "clearance_m": clearance},
    )


def simulate_model(model, theta_eq, data, tr, tmax):
    eta0, xi0, theta0, src, release_audit = build_release_state(
        model, theta_eq, data, tr
    )
    lim = np.deg2rad(THETA_MAX_DEG)
    if np.any(np.abs(theta0) >= 0.95 * lim):
        raise RuntimeError(
            "Initial physical angle is too close to lookup boundary; enlarge THETA_MAX_DEG"
        )
    om0 = np.zeros(N_SITES)

    def rhs(_, y):
        th = y[:N_SITES]
        om = y[N_SITES:]
        if np.any(np.abs(th) >= lim):
            raise RuntimeError(
                "Trajectory left finite-cylinder lookup domain; no spline extrapolation is allowed"
            )
        acc = -(C_ROT * om + model.gradient(th)) / I_EFF
        return np.r_[om, acc]

    t_eval = np.linspace(0, float(tmax), int(np.ceil(tmax * 400)) + 1)
    sol = solve_ivp(
        rhs,
        (0, float(tmax)),
        np.r_[theta0, om0],
        t_eval=t_eval,
        method="DOP853",
        rtol=SOLVER_RTOL,
        atol=SOLVER_ATOL,
        max_step=SOLVER_MAX_STEP,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    th = sol.y[:N_SITES]
    om = sol.y[N_SITES:]
    xi = th - theta_eq[:, None]
    eta = np.vstack(
        [observation_delta(th[k], theta_eq[k], s) for k, s in enumerate(SITE_ORDER)]
    )
    etaom = np.vstack(
        [observation_jacobian(th[k], s) * om[k] for k, s in enumerate(SITE_ORDER)]
    )
    return {
        "t": sol.t,
        "theta": th,
        "xi": xi,
        "omega": om,
        "eta": eta,
        "eta_omega": etaom,
        "theta0": theta0,
        "xi0": xi0,
        "eta0": eta0,
        "release_source": src,
        "release_audit": release_audit,
    }


# 8. METRICS, TURNING EVENTS, SYNCHRONIZED PHYSICAL STATE


def theory_eta_deg(theory, site, t):
    k = SITE_ORDER.index(site)
    return np.rad2deg(np.interp(t, theory["t"], theory["eta"][k]))


def waveform_metrics(data, theory, tr, site, window):
    d = data[site]
    lo = max(tr, float(d.t.min()))
    hi = min(tr + window, float(d.t.max()))
    if hi <= lo + 0.1:
        return None
    m = (d.t >= lo) & (d.t <= hi) & (~d.invalid_tracker)
    te = d.loc[m, "t"].to_numpy(float) - tr
    ye = d.loc[m, "eta_raw_deg"].to_numpy(float)
    yt = theory_eta_deg(theory, site, te)
    r = ye - yt
    rmse = float(np.sqrt(np.mean(r * r)))
    mae = float(np.mean(np.abs(r)))
    span = max(float(np.ptp(ye)), 1e-9)
    corr = float(np.corrcoef(ye, yt)[0, 1]) if len(ye) > 2 else np.nan
    ssr = float(np.sum(r * r))
    sst = float(np.sum((ye - np.mean(ye)) ** 2))
    r2 = 1 - ssr / sst if sst > 0 else np.nan
    return {
        "site": site,
        "window_s": window,
        "n": len(ye),
        "rmse_deg": rmse,
        "mae_deg": mae,
        "nrmse_span": rmse / span,
        "pearson_r": corr,
        "r2": r2,
    }


def _measurement_noise_sigma_deg(d, tr):
    """Robust angular measurement-noise scale from clean-minus-SG residuals."""
    tau = d.t.to_numpy(float) - tr
    resid = d.theta_clean_deg.to_numpy(float) - d.theta_sg_deg.to_numpy(float)
    m = (tau >= -1.0) & (tau <= -0.05) & np.isfinite(resid)
    if np.sum(m) < 8:
        m = np.isfinite(resid)
    x = resid[m]
    med = np.median(x)
    sig = 1.4826 * np.median(np.abs(x - med))
    return float(max(sig, 1e-3))


def first_major_turn(t, y, tmax=TURN_TMAX, noise_sigma_deg=0.0):
    """First significant post-release turning point on the first major branch.

    Operational definition
    ----------------------
    1. Work on the measured/simulated coordinate relative to its release value.
    2. Set a significance threshold max(0.75 deg, 3 sigma_measurement).
    3. Find the first threshold crossing; its sign defines the first major
       response branch.
    4. On that same-sign branch, choose the first local extremum whose excursion
       exceeds the threshold.
    5. Refine the event time with a three-point quadratic interpolation.

    This avoids selecting a later larger peak merely because it dominates the
    whole analysis window and also rejects opposite-sign precursor extrema.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    m = (t >= 0) & (t <= tmax) & np.isfinite(y)
    t = t[m]
    y = y[m]
    if len(t) < 8:
        return (np.nan, np.nan, np.nan, np.nan)

    y0 = float(np.interp(0.0, t, y))
    z = y - y0
    threshold = max(
        float(TURN_MIN_EXCURSION_DEG), float(TURN_NOISE_MULTIPLIER * noise_sigma_deg)
    )
    dt = float(np.median(np.diff(t)))
    unc = 0.5 * dt

    # First significant branch: require a real threshold crossing, not simply
    # a local extremum somewhere later in the window.
    above = np.flatnonzero(np.abs(z) >= threshold)
    if len(above) == 0:
        return (np.nan, np.nan, threshold, unc)
    i_cross = int(above[0])
    branch_sign = 1.0 if z[i_cross] >= 0 else -1.0

    # Maxima of branch_sign*z are extrema in the direction of the first major
    # response branch.  Start searching at/just before the threshold crossing.
    w = branch_sign * z
    dist = max(2, int(round(TURN_MIN_DISTANCE_S / dt)))
    pks, _ = find_peaks(w, distance=dist)
    cand = [int(p) for p in pks if p >= max(1, i_cross - 1) and w[int(p)] >= threshold]
    if not cand:
        return (np.nan, np.nan, threshold, unc)
    p = cand[0]

    tp = float(t[p])
    yp = float(y[p])
    if 1 <= p < len(t) - 1:
        co = np.polyfit(t[p - 1 : p + 2], y[p - 1 : p + 2], 2)
        if abs(co[0]) > 1e-12:
            tv = -co[1] / (2 * co[0])
            if t[p - 1] <= tv <= t[p + 1]:
                # Keep the quadratic vertex only if it remains on the same
                # physical response branch.
                yv = float(np.polyval(co, tv))
                if branch_sign * (yv - y0) > 0:
                    tp, yp = float(tv), yv
    return tp, yp, threshold, unc


def turning_table(data, tr, raw_theory, eff_theory):
    rows = []
    for s in PLOT_ORDER:
        d = data[s]
        t = d.t.to_numpy(float) - tr
        y = d.eta_sg_deg.to_numpy(float)
        noise = _measurement_noise_sigma_deg(d, tr)
        if np.nanmin(t) > 0.2:
            te = ye = eth = eunc = np.nan
        else:
            te, ye, eth, eunc = first_major_turn(t, y, noise_sigma_deg=noise)
        k = SITE_ORDER.index(s)
        traw, yraw, rth, _ = first_major_turn(
            raw_theory["t"], np.rad2deg(raw_theory["eta"][k])
        )
        teff, yeff, cth, _ = first_major_turn(
            eff_theory["t"], np.rad2deg(eff_theory["eta"][k])
        )
        rows.append(
            {
                "site": s,
                "exp_turn_s": te,
                "exp_turn_unc_s": eunc,
                "raw_turn_s": traw,
                "effective_turn_s": teff,
                "effective_minus_exp_s": teff - te if np.isfinite(te) else np.nan,
                "exp_turn_eta_deg": ye,
                "raw_turn_eta_deg": yraw,
                "effective_turn_eta_deg": yeff,
                "exp_noise_sigma_deg": noise,
                "exp_event_threshold_deg": eth,
                "theory_event_threshold_deg": cth,
            }
        )
    return pd.DataFrame(rows)


def synchronized_experiment(data, tr, tmax, start=None):
    starts = [float(d.t.min() - tr) for d in data.values()]
    ends = [float(d.t.max() - tr) for d in data.values()]
    lo = max(starts) if start is None else max(max(starts), float(start))
    hi = min(min(ends), float(tmax))
    dt = float(np.median([d.attrs["dt_frame"] for d in data.values()]))
    if hi <= lo + 5 * dt:
        raise RuntimeError(f"Insufficient seven-channel overlap: [{lo:.3f},{hi:.3f}] s")
    t = np.arange(lo, hi, dt)
    eta = np.vstack(
        [np.interp(tr + t, data[s].t, data[s].eta_sg_deg) for s in SITE_ORDER]
    )
    eta_dot = np.vstack(
        [np.interp(tr + t, data[s].t, data[s].omega_sg_deg_s) for s in SITE_ORDER]
    )
    return t, np.deg2rad(eta), np.deg2rad(eta_dot)


def physical_experiment(data, tr, theta_eq, tmax, start=None):
    t, eta, ed = synchronized_experiment(data, tr, tmax, start)
    xi, om, audit = inverse_observation_eta(theta_eq, eta, ed)
    return t, xi, om, audit


def modal_coordinates(data, tr, theta_eq, modes, theory, tmax=8.0):
    t, xi, om, audit = physical_experiment(data, tr, theta_eq, tmax)
    J = np.eye(N_SITES) * I_EFF
    Q = modes.T @ J @ xi
    Qd = modes.T @ J @ om
    Qt = (
        modes.T
        @ J
        @ np.vstack(
            [np.interp(t, theory["t"], theory["xi"][k]) for k in range(N_SITES)]
        )
    )
    Qdt = (
        modes.T
        @ J
        @ np.vstack(
            [np.interp(t, theory["t"], theory["omega"][k]) for k in range(N_SITES)]
        )
    )
    return t, Q, Qd, Qt, Qdt, audit


# 9. DATA QUALITY AUDIT


def data_quality_audit(data, tr):
    rows = []
    for s in SITE_ORDER:
        d = data[s]
        lo = max(float(d.t.min()), tr + 3.0)
        hi = min(float(d.t.max()), tr + 18.0)
        m = (d.t >= lo) & (d.t <= hi) & np.isfinite(d.omega_tracker_deg_s)
        otr = d.loc[m, "omega_tracker_deg_s"].to_numpy(float)
        osg = d.loc[m, "omega_sg_deg_s"].to_numpy(float)
        corr = float(np.corrcoef(otr, osg)[0, 1]) if len(otr) > 3 else np.nan
        rmse = float(np.sqrt(np.mean((otr - osg) ** 2))) if len(otr) else np.nan
        rows.append(
            {
                "site": s,
                "file": d.attrs["path"],
                "n": len(d),
                "t_min_s": float(d.t.min()),
                "t_max_s": float(d.t.max()),
                "release_relative_start_s": float(d.t.min() - tr),
                "fs_Hz": d.attrs["fs"],
                "dt_frame_s": d.attrs["dt_frame"],
                "raw_dt_median_s": d.attrs.get("dt_median_raw", np.nan),
                "max_gap_s": d.attrs.get("max_gap_s", np.nan),
                "missing_frame_gaps": d.attrs.get("missing_frame_gaps", 0),
                "invalid_points": d.attrs["n_invalid"],
                "tail_equilibrium_deg": d.attrs["tail_equilibrium_deg"],
                "tail_sigma_deg": d.attrs["tail_sigma_deg"],
                "omega_tracker_vs_sg_r": corr,
                "omega_tracker_vs_sg_rmse_deg_s": rmse,
            }
        )
    return pd.DataFrame(rows)


# 10. ANALYSIS BUNDLE


@dataclass
class Bundle:
    data: dict
    tr: float
    tr_unc: float
    tr_meta: dict
    raw_model: object
    raw_eq: np.ndarray
    raw_freq: np.ndarray
    raw_modes: np.ndarray
    eff_model: object
    eff_eq: np.ndarray
    eff_freq: np.ndarray
    eff_modes: np.ndarray
    H_eff: np.ndarray
    modal_t: np.ndarray
    modal_Y: np.ndarray
    modal_fit: dict
    modal_boot: pd.DataFrame
    mac: np.ndarray
    mac_assignment: np.ndarray
    mac_assigned: np.ndarray
    raw_theory: dict
    eff_theory: dict
    metrics: pd.DataFrame
    turns: pd.DataFrame
    quality: pd.DataFrame
    observation_audit: pd.DataFrame


def run_analysis():
    data, tr, tr_unc, tr_meta = prepare_experiment()
    print(f"Detected release time t_r = {tr:.6f} +/- {tr_unc:.6f} s")
    obs_audit = audit_observation_domain()
    kernel, lookup = build_lookup()
    raw_model, raw_info, raw_eq, raw_freq, raw_modes, Hraw = build_model(lookup, 1.0)
    eff_model, eff_info, eff_eq, eff_freq, eff_modes, Heff = build_model(
        lookup, LAMBDA_FROM_N3
    )

    eff_obs_modes, Hobs = observation_modes(eff_eq, eff_modes)
    mt, mY = common_modal_grid(data, tr)
    f0 = initial_frequency_guesses(mt, mY, eff_freq)
    print("Experimental seven-mode spectral starts [Hz] =", np.round(f0, 6))
    mf = fit_shared_modes(mt, mY, f0)
    mac = complex_mac(mf["complex_modes"], eff_obs_modes)
    ass, macv = assign_mac(mac)
    boot = bootstrap_modal_fit(mt, mY, mf)

    mf["freq_theory_order"] = np.array([mf["freq"][ass[j]] for j in range(N_SITES)])
    mf["mac_assignment_theory_to_exp"] = ass
    mf["mac_assigned"] = macv

    raw_th = simulate_model(raw_model, raw_eq, data, tr, max(MAIN_TMAX, PHASE_TMAX))
    eff_th = simulate_model(eff_model, eff_eq, data, tr, max(TF_TMAX, PHASE_TMAX))
    traj_audit = pd.DataFrame(
        [
            trajectory_physics_audit("independent_lambda_1", raw_th, raw_model),
            trajectory_physics_audit("N3_transferred_effective", eff_th, eff_model),
        ]
    )

    rows = []
    for model_name, theory in [
        ("independent", raw_th),
        ("N3-transferred-effective", eff_th),
    ]:
        for s in SITE_ORDER:
            for w in METRIC_WINDOWS:
                r = waveform_metrics(data, theory, tr, s, w)
                if r is not None:
                    r["model"] = model_name
                    rows.append(r)
    metrics = pd.DataFrame(rows)
    turns = turning_table(data, tr, raw_th, eff_th)
    quality = data_quality_audit(data, tr)

    write_table(obs_audit, "chain_seven_observation_map_audit.csv")
    write_table(traj_audit, "chain_seven_trajectory_physics_audit.csv")
    write_table(quality, "chain_seven_data_quality.csv")
    write_table(metrics, "chain_seven_waveform_metrics.csv")
    write_table(turns, "chain_seven_turning_times.csv")
    write_table(boot, "chain_seven_modal_bootstrap.csv")
    write_table(
        pd.DataFrame(
            {
                "theory_mode": np.arange(1, N_SITES + 1),
                "f_exp_Hz": mf["freq_theory_order"],
                "f_raw_Hz": raw_freq,
                "f_effective_Hz": eff_freq,
                "rel_error_effective_pct": 100
                * (eff_freq - mf["freq_theory_order"])
                / mf["freq_theory_order"],
                "MAC": macv,
            }
        ),
        "chain_seven_modal_identification.csv",
    )
    write_table(
        pd.DataFrame(
            mac,
            index=[f"E{i}" for i in range(1, N_SITES + 1)],
            columns=[f"T{i}" for i in range(1, N_SITES + 1)],
        ).reset_index(names="experimental_mode"),
        "chain_seven_complex_mac.csv",
    )

    return Bundle(
        data,
        tr,
        tr_unc,
        tr_meta,
        raw_model,
        raw_eq,
        raw_freq,
        raw_modes,
        eff_model,
        eff_eq,
        eff_freq,
        eff_modes,
        Heff,
        mt,
        mY,
        mf,
        boot,
        mac,
        ass,
        macv,
        raw_th,
        eff_th,
        metrics,
        turns,
        quality,
        obs_audit,
    )


# 11. FIGURES -- MAIN TEXT


def fig01_time_comparison(B):
    fig = plt.figure(figsize=(7.45, 10.35))
    gs = GridSpec(
        N_SITES, 2, figure=fig, width_ratios=[3.35, 1.15], hspace=0.14, wspace=0.15
    )
    full_axes = []
    for row, s in enumerate(PLOT_ORDER):
        ax = fig.add_subplot(gs[row, 0])
        ae = fig.add_subplot(gs[row, 1])
        full_axes.append(ax)
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        k = SITE_ORDER.index(s)
        data_start = max(0.0, float(np.nanmin(tau)))
        if data_start > 1e-9:
            ax.axvspan(
                0.0,
                min(data_start, MAIN_TMAX),
                facecolor="#E6E6E6",
                alpha=0.75,
                zorder=-10,
            )
        m = (tau >= 0) & (tau <= MAIN_TMAX) & (~d.invalid_tracker.to_numpy(bool))
        ax.scatter(
            tau[m][::EXP_SCATTER_EVERY],
            d.eta_raw_deg.to_numpy(float)[m][::EXP_SCATTER_EVERY],
            s=8.5,
            facecolors="none",
            edgecolors=SITE_COLOR[s],
            linewidths=0.58,
            alpha=0.76,
            label="Experiment",
        )
        ax.plot(
            B.raw_theory["t"],
            np.rad2deg(B.raw_theory["eta"][k]),
            ls="--",
            lw=0.95,
            color=RAW_MODEL_COLOR,
            label=r"Independent $\lambda_m=1$",
        )
        ax.plot(
            B.eff_theory["t"],
            np.rad2deg(B.eff_theory["eta"][k]),
            lw=1.55,
            color=THEORY_COLOR,
            label=rf"N=3 transferred $\lambda_m={LAMBDA_FROM_N3:.3f}$",
        )
        ax.axhline(0, color="0.75", lw=0.45)
        ax.set_xlim(0, MAIN_TMAX)
        label_y = 0.992 if s == 3 else 0.90
        label_bbox = (
            dict(facecolor="white", edgecolor="none", alpha=0.68, pad=0.18)
            if s == 3
            else None
        )
        ax.text(
            0.985,
            label_y,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=SITE_COLOR[s],
            fontweight="bold",
            bbox=label_bbox,
        )
        if row == N_SITES // 2:
            ax.set_ylabel(r"$\eta_i$ (deg)")
        if row < N_SITES - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$t-t_r$ (s)")
        clean_ax(ax)

        if data_start >= EARLY_TMAX - 1e-9:
            ae.set_facecolor("#E6E6E6")
        elif data_start > 1e-9:
            ae.axvspan(
                0,
                min(data_start, EARLY_TMAX),
                facecolor="#E6E6E6",
                alpha=0.80,
                zorder=-10,
            )
        me = (tau >= 0) & (tau <= EARLY_TMAX) & (~d.invalid_tracker.to_numpy(bool))
        if np.any(me):
            ae.scatter(
                tau[me][::EXP_SCATTER_EVERY],
                d.eta_raw_deg.to_numpy(float)[me][::EXP_SCATTER_EVERY],
                s=7.5,
                facecolors="none",
                edgecolors=SITE_COLOR[s],
                linewidths=0.52,
                alpha=0.73,
            )
        ae.plot(
            B.raw_theory["t"],
            np.rad2deg(B.raw_theory["eta"][k]),
            ls="--",
            lw=0.85,
            color=RAW_MODEL_COLOR,
        )
        ae.plot(
            B.eff_theory["t"],
            np.rad2deg(B.eff_theory["eta"][k]),
            lw=1.3,
            color=THEORY_COLOR,
        )
        ae.axhline(0, color="0.75", lw=0.42)
        ae.set_xlim(0, EARLY_TMAX)
        ae.set_ylim(ax.get_ylim())
        if row < N_SITES - 1:
            ae.set_xticklabels([])
        else:
            ae.set_xlabel(r"$t-t_r$ (s)")
        clean_ax(ae)
    panel(full_axes[0], "(a)")
    fig.text(0.835, 0.976, "Early response", ha="center", va="top", fontsize=8.2)
    h, l = full_axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=3, frameon=False
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.962, bottom=0.055)
    save_fig(fig, MAIN_DIR, "chain_seven_time_prediction")


def fig03_modal_consistency(B):
    fig = plt.figure(figsize=(7.45, 6.15))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[0.82, 1.18],
        width_ratios=[1.0, 1.0, 1.14],
        hspace=0.43,
        wspace=0.24,
    )
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(1, N_SITES + 1)
    fe = B.modal_fit["freq_theory_order"]
    lo = []
    hi = []
    for j in range(N_SITES):
        e = B.mac_assignment[j]
        col = f"f{e + 1}_Hz"
        if len(B.modal_boot) and col in B.modal_boot:
            lo.append(np.percentile(B.modal_boot[col], 2.5))
            hi.append(np.percentile(B.modal_boot[col], 97.5))
        else:
            lo.append(np.nan)
            hi.append(np.nan)
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    yerr = np.vstack([np.maximum(0, fe - lo), np.maximum(0, hi - fe)])
    ax.errorbar(
        x - 0.08,
        fe,
        yerr=yerr,
        fmt="o",
        mfc="white",
        mec="#8C2F39",
        ecolor="#8C2F39",
        capsize=2.1,
        ms=4.4,
        label="Experiment (95% bootstrap CI)",
    )
    ax.scatter(
        x + 0.08,
        B.eff_freq,
        marker="D",
        s=26,
        color=THEORY_COLOR,
        label="N=3 transferred theory",
    )
    ax.scatter(
        x + 0.08,
        B.raw_freq,
        marker="x",
        s=29,
        color=RAW_MODEL_COLOR,
        label="Independent theory",
    )
    span = max(np.ptp(np.r_[fe, B.eff_freq]), 0.3)
    for i in range(N_SITES):
        er = 100 * (B.eff_freq[i] - fe[i]) / fe[i]
        ax.text(
            x[i],
            max(B.eff_freq[i], fe[i]) + 0.035 * max(1, span / 0.8),
            f"{er:+.1f}%",
            ha="center",
            fontsize=6.2,
        )
    ax.set_xticks(x, [f"Mode {i}" for i in range(1, N_SITES + 1)])
    ax.set_ylabel("Frequency (Hz)")
    clean_ax(ax, True)
    panel(ax, "(a)")
    ax.legend(frameon=False, fontsize=6.4, ncol=3, loc="upper left")

    t, Q, Qd, Qt, Qdt, audit = modal_coordinates(
        B.data, B.tr, B.eff_eq, B.eff_modes, B.eff_theory, tmax=10.0
    )
    groups = [(0, 1), (2, 3), (4, 5, 6)]
    labels = ["(b)", "(c)", "(d)"]
    for col, grp in enumerate(groups):
        ax = fig.add_subplot(gs[1, col])
        offsets = np.arange(len(grp))[::-1] * 2.25
        for kk, n in enumerate(grp):
            sc = max(np.max(np.abs(Q[n])), 1e-12)
            off = offsets[kk]
            ax.axhline(off, color="0.82", lw=0.42, zorder=0)
            ax.scatter(
                t[::2],
                Q[n, ::2] / sc + off,
                s=6.5,
                facecolors="none",
                edgecolors=MODE_COLORS[n],
                linewidths=0.48,
                alpha=0.70,
            )
            ax.plot(t, Qt[n] / sc + off, color=MODE_COLORS[n], lw=1.20)
            ax.text(
                t.min() + 0.03,
                off + 0.72,
                rf"$Q_{n + 1}$",
                color=MODE_COLORS[n],
                fontweight="bold",
                fontsize=7.2,
            )
        ax.set_yticks([])
        ax.set_xlim(t.min(), min(10.0, t.max()))
        ax.set_xlabel(r"$t-t_r$ (s)")
        if col == 0:
            ax.set_ylabel("Normalized modal coordinate\n(vertical offset)")
        clean_ax(ax)
        panel(ax, labels[col])
    modal_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=4,
            markerfacecolor="none",
            markeredgecolor="0.45",
            markeredgewidth=0.7,
            label="Experiment",
        ),
        Line2D([0], [0], color=THEORY_COLOR, lw=1.3, label="Transferred theory"),
    ]
    fig.legend(
        handles=modal_handles,
        loc="center",
        bbox_to_anchor=(0.82, 0.54),
        ncol=2,
        frameon=False,
        fontsize=6.3,
        handlelength=2.0,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.965, bottom=0.09)
    save_fig(fig, MAIN_DIR, "chain_seven_modal_consistency")


def uniform_site_series(df, tr, tmax, field="eta_sg_deg"):
    start = max(0.0, float(df.t.min() - tr))
    end = min(float(tmax), float(df.t.max() - tr))
    dt = float(df.attrs["dt_frame"])
    if end <= start + 5 * dt:
        return np.array([]), np.array([]), np.nan
    tt = np.arange(start, end, dt)
    yy = np.interp(tr + tt, df.t.to_numpy(float), df[field].to_numpy(float))
    return tt, yy, 1.0 / dt


def morlet_cwt(y, fs, freqs, w0=WAVELET_W0):
    """Complex Morlet CWT with standard Fourier-factor mapping and reflection padding."""
    y = np.asarray(y, float)
    y = y - np.nanmean(y)
    dt = 1.0 / float(fs)
    fourier_factor = 4.0 * np.pi / (w0 + np.sqrt(w0 * w0 + 2.0))
    scales = 1.0 / (np.asarray(freqs, float) * fourier_factor)
    out = np.empty((len(scales), len(y)), dtype=complex)
    pad_n = min(
        len(y) - 1, max(8, int(np.ceil(WAVELET_COI_EFOLD * np.max(scales) / dt)) + 4)
    )
    yp = np.pad(y, pad_n, mode="reflect")
    for j, s in enumerate(scales):
        half = max(4, int(np.ceil(4.5 * s / dt)))
        tau = np.arange(-half, half + 1) * dt
        psi = (
            np.pi ** (-0.25) * np.exp(1j * w0 * tau / s) * np.exp(-0.5 * (tau / s) ** 2)
        )
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2))
        z = fftconvolve(yp, np.conj(psi[::-1]), mode="same")
        out[j] = z[pad_n : pad_n + len(y)]
    return out


def morlet_coi_frequency(t, w0=WAVELET_W0, efold=WAVELET_COI_EFOLD):
    """Lowest reliable frequency at each time under the standard Morlet COI."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return np.full_like(t, np.inf)
    edge_dist = np.minimum(t - t[0], t[-1] - t)
    edge_dist = np.maximum(edge_dist, np.finfo(float).eps)
    fourier_factor = 4.0 * np.pi / (w0 + np.sqrt(w0 * w0 + 2.0))
    return efold / (fourier_factor * edge_dist)


def fig04_wavelet(B):
    fig = plt.figure(figsize=(7.25, 9.25))
    gs = GridSpec(
        N_SITES, 2, figure=fig, width_ratios=[1.0, 0.026], hspace=0.085, wspace=0.08
    )
    axes = [fig.add_subplot(gs[r, 0]) for r in range(N_SITES)]
    cax = fig.add_subplot(gs[:, 1])
    im = None
    for row, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        data_start = max(0.0, float(d.t.min() - B.tr))
        tt, yy, fs = uniform_site_series(d, B.tr, TF_TMAX)
        ax = axes[row]
        # Outside the actual experimental support is darker gray.  The COI is
        # a different, lighter gray so missing data are not confused with a
        # wavelet edge-effect mask.
        ax.set_facecolor("#CFCFCF")
        if len(tt) >= 32:
            C = morlet_cwt(yy, fs, WAVELET_FREQS)
            P = np.abs(C) ** 2
            P /= max(float(np.quantile(P, 0.995)), 1e-15)
            P = np.clip(P, 0, 1)
            fcoi = morlet_coi_frequency(tt)
            valid = WAVELET_FREQS[:, None] >= fcoi[None, :]
            im = ax.pcolormesh(
                tt,
                WAVELET_FREQS,
                np.ma.array(P, mask=~valid),
                shading="auto",
                cmap="magma",
                vmin=0,
                vmax=1,
                zorder=1,
            )
            coi = np.clip(fcoi, WAVELET_FREQS.min(), WAVELET_FREQS.max())
            ax.fill_between(
                tt,
                WAVELET_FREQS.min(),
                coi,
                facecolor="#E6E6E6",
                alpha=0.98,
                edgecolor="none",
                zorder=4,
            )
            ax.plot(
                tt, coi, color="white", lw=0.48, alpha=0.72, ls=(0, (2, 2)), zorder=6
            )
            for fr in B.eff_freq:
                ax.axhline(
                    fr, color="white", ls=(0, (3, 3)), lw=0.36, alpha=0.28, zorder=3
                )
        if data_start > 1e-9:
            ax.add_patch(
                Rectangle(
                    (0, WAVELET_FREQS.min()),
                    min(data_start, TF_TMAX),
                    np.ptp(WAVELET_FREQS),
                    facecolor="#CFCFCF",
                    alpha=1.0,
                    hatch="//",
                    edgecolor="white",
                    linewidth=0,
                    zorder=8,
                )
            )
        ax.set_xlim(0, TF_TMAX)
        ax.set_ylim(WAVELET_FREQS.min(), WAVELET_FREQS.max())
        ax.set_ylabel("Frequency (Hz)")
        ax.text(
            0.82,
            0.90,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=7.8,
            fontweight="bold",
            zorder=20,
        )
        panel(ax, f"({chr(97 + row)})", x=-0.085, y=1.01)
        if row < N_SITES - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    if im is not None:
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Per-site normalized wavelet power")
        cb.ax.tick_params(labelsize=6.8)
    # The dashed frequency references are a prediction, not spectral fits.
    handle = Line2D(
        [0],
        [0],
        color="0.45",
        ls=(0, (3, 3)),
        lw=0.8,
        label="N=3 transferred mode frequencies",
    )
    fig.legend(
        handles=[handle],
        loc="upper center",
        bbox_to_anchor=(0.69, 0.997),
        frameon=False,
        fontsize=6.2,
    )
    fig.subplots_adjust(left=0.105, right=0.94, top=0.975, bottom=0.055)
    save_fig(fig, MAIN_DIR, "chain_seven_wavelet_time_frequency")


def fig05_spatiotemporal(B):
    t = np.linspace(0, MAIN_TMAX, 460)
    E = np.full((N_SITES, len(t)), np.nan)
    missing_intervals = {}
    for k, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        start = max(0.0, float(np.nanmin(tau)))
        end = min(MAIN_TMAX, float(np.nanmax(tau)))
        valid = (t >= start) & (t <= end)
        if np.any(valid):
            E[k, valid] = np.interp(t[valid], tau, d.eta_sg_deg)
        missing_intervals[s] = (start, end)
    T = np.vstack(
        [
            np.rad2deg(
                np.interp(
                    t, B.eff_theory["t"], B.eff_theory["eta"][SITE_ORDER.index(s)]
                )
            )
            for s in PLOT_ORDER
        ]
    )
    R = E - T
    vals = np.r_[E[np.isfinite(E)], T.ravel()]
    vmax = max(np.nanpercentile(np.abs(vals), 98), 1e-6)
    rv = R[np.isfinite(R)]
    rmax = max(np.nanpercentile(np.abs(rv), 98), 1e-6) if len(rv) else 1.0
    fig = plt.figure(figsize=(7.65, 3.85))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 0.055], hspace=0.42, wspace=0.08)
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    cax_state = fig.add_subplot(gs[1, 0:2])
    cax_res = fig.add_subplot(gs[1, 2])
    cm = mpl.colormaps["RdBu_r"].copy()
    cm.set_bad("#D9D9D9")
    dt = t[1] - t[0]
    t_edges = np.r_[max(0, t[0] - 0.5 * dt), 0.5 * (t[:-1] + t[1:]), t[-1] + 0.5 * dt]
    site_edges = np.arange(N_SITES + 1, dtype=float)
    ims = []
    for j, (ax, Z, title, vm) in enumerate(
        zip(
            axes,
            [E, T, R],
            ["Experiment", "N=3 transferred theory", "Experiment − theory"],
            [vmax, vmax, rmax],
        )
    ):
        im = ax.pcolormesh(
            t_edges, site_edges, Z, shading="flat", cmap=cm, vmin=-vm, vmax=vm
        )
        ims.append(im)
        ax.set_xlim(0, MAIN_TMAX)
        ax.set_ylim(N_SITES, 0)
        ax.set_yticks(np.arange(N_SITES) + 0.5)
        ax.set_yticklabels([str(s) for s in PLOT_ORDER])
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"$t-t_r$ (s)")
        panel(ax, f"({chr(97 + j)})", x=-0.12 if j == 0 else -0.09, y=1.035)
        if j > 0:
            ax.tick_params(labelleft=False)
        if j in (0, 2):
            for row, s in enumerate(PLOT_ORDER):
                start, end = missing_intervals[s]
                if start > 1e-9:
                    ax.add_patch(
                        Rectangle(
                            (0, row),
                            min(start, MAIN_TMAX),
                            1,
                            facecolor="#D9D9D9",
                            alpha=0.82,
                            hatch="//",
                            edgecolor="white",
                            linewidth=0,
                            zorder=6,
                        )
                    )
                if end < MAIN_TMAX - 1e-9:
                    ax.add_patch(
                        Rectangle(
                            (end, row),
                            MAIN_TMAX - end,
                            1,
                            facecolor="#D9D9D9",
                            alpha=0.82,
                            hatch="//",
                            edgecolor="white",
                            linewidth=0,
                            zorder=6,
                        )
                    )
    axes[0].set_ylabel("Magnet site")
    cb1 = fig.colorbar(ims[0], cax=cax_state, orientation="horizontal")
    cb1.set_label(r"$\eta_i$ (deg)", labelpad=3)
    cb2 = fig.colorbar(ims[2], cax=cax_res, orientation="horizontal")
    cb2.set_label("Residual (deg)", labelpad=3)
    for cb in (cb1, cb2):
        cb.ax.tick_params(labelsize=6.8, pad=1)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.14)
    save_fig(fig, MAIN_DIR, "chain_seven_spatiotemporal_triptych")


# 12. SUPPLEMENTARY FIGURES


def fig_s01_phase_portraits(B):
    # 4 + 3 centered layout avoids an unused blank eighth panel.
    fig = plt.figure(figsize=(9.0, 5.15))
    gs = GridSpec(2, 8, figure=fig, wspace=0.50, hspace=0.42)
    axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[0, 6:8]),
        fig.add_subplot(gs[1, 1:3]),
        fig.add_subplot(gs[1, 3:5]),
        fig.add_subplot(gs[1, 5:7]),
    ]
    for ax, s in zip(axes, PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        t0 = max(0.0, float(np.nanmin(tau)))
        m = (tau >= t0) & (tau <= PHASE_TMAX)
        eta = np.zeros((N_SITES, np.sum(m)))
        ed = np.zeros_like(eta)
        k = SITE_ORDER.index(s)
        eta[k] = np.deg2rad(d.eta_sg_deg.to_numpy(float)[m])
        ed[k] = np.deg2rad(d.omega_sg_deg_s.to_numpy(float)[m])
        xi, om, _ = inverse_observation_eta(B.eff_eq, eta, ed)
        ax.scatter(
            np.rad2deg(xi[k])[::2],
            np.rad2deg(om[k])[::2],
            s=7,
            facecolors="none",
            edgecolors=SITE_COLOR[s],
            linewidths=0.52,
            alpha=0.80,
            label="Experiment",
        )
        th = B.eff_theory
        mm = (th["t"] >= t0) & (th["t"] <= PHASE_TMAX)
        ax.plot(
            np.rad2deg(th["xi"][k, mm]),
            np.rad2deg(th["omega"][k, mm]),
            color=THEORY_COLOR,
            lw=0.76,
            alpha=0.84,
            label="Theory",
        )
        ax.set_title(f"Magnet {s}")
        ax.set_xlabel(r"$\xi_i$ (deg)")
        ax.set_ylabel(r"$\dot\xi_i$ (deg s$^{-1}$)")
        clean_ax(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995)
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.10)
    save_fig(fig, SUPP_DIR, "chain_seven_phase_portraits")


def fig_s02_modal_coordinates(B):
    t, Q, Qd, Qt, Qdt, audit = modal_coordinates(
        B.data, B.tr, B.eff_eq, B.eff_modes, B.eff_theory, tmax=14.0
    )
    fig, axes = plt.subplots(N_SITES, 1, figsize=(7.0, 9.0), sharex=True)
    for n, ax in enumerate(np.atleast_1d(axes)):
        sc = max(np.max(np.abs(Q[n])), 1e-12)
        ax.scatter(
            t[::2],
            Q[n, ::2] / sc,
            s=7.5,
            facecolors="none",
            edgecolors=MODE_COLORS[n],
            linewidths=0.48,
            alpha=0.65,
            label="Experiment",
        )
        ax.plot(t, Qt[n] / sc, color=MODE_COLORS[n], lw=1.25, label="Theory")
        ax.set_ylabel(rf"$Q_{n + 1}/Q_{{ref}}$")
        clean_ax(ax)
    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995)
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.955, bottom=0.06, hspace=0.10)
    save_fig(fig, SUPP_DIR, "chain_seven_modal_coordinates")


def nonlinear_energy(theory, model, theta_eq, tmax=8.0):
    m = theory["t"] <= tmax
    t = theory["t"][m]
    th = theory["theta"][:, m]
    om = theory["omega"][:, m]
    Veq = model.total_potential(theta_eq)
    E = np.array(
        [
            0.5 * I_EFF * np.sum(om[:, j] ** 2) + model.total_potential(th[:, j]) - Veq
            for j in range(len(t))
        ]
    )
    D = np.r_[0, cumulative_trapezoid(C_ROT * np.sum(om**2, axis=0), t)]
    return t, E, D


def fig_s03_energy(B):
    t, Q, Qd, Qt, Qdt, _ = modal_coordinates(
        B.data, B.tr, B.eff_eq, B.eff_modes, B.eff_theory, tmax=8.0
    )
    E2 = np.vstack(
        [
            0.5 * (Qd[n] ** 2 + (2 * np.pi * B.eff_freq[n]) ** 2 * Q[n] ** 2)
            for n in range(N_SITES)
        ]
    )
    frac = E2 / np.maximum(np.sum(E2, axis=0), 1e-30)
    te, E, D = nonlinear_energy(B.eff_theory, B.eff_model, B.eff_eq, 8.0)
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.45), sharex=False)
    axes[0].stackplot(
        t,
        *frac,
        colors=MODE_COLORS,
        alpha=0.82,
        labels=[f"Mode {i}" for i in range(1, N_SITES + 1)],
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Quadratic modal fraction")
    axes[0].set_xlabel(r"$t-t_r$ (s)")
    axes[0].legend(
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=5.9,
        borderaxespad=0,
    )
    clean_ax(axes[0])
    panel(axes[0], "(a)")
    E0 = max(abs(E[0]), 1e-30)
    axes[1].plot(te, E / E0, label="mechanical energy", lw=1.35)
    axes[1].plot(te, D / E0, label="cumulative dissipation", lw=1.35)
    axes[1].plot(te, (E + D) / E0, label=r"$(E+D)/E_0$", lw=1.15, color="black")
    err = np.max(np.abs((E + D) / E0 - 1)) * 100
    axes[1].text(
        0.985,
        0.93,
        f"max closure error = {err:.3g}%",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=".35",
    )
    axes[1].set_xlabel(r"$t-t_r$ (s)")
    axes[1].set_ylabel("Normalized energy")
    axes[1].legend(
        frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.01)
    )
    clean_ax(axes[1])
    panel(axes[1], "(b)")
    fig.subplots_adjust(left=0.10, right=0.985, top=0.965, bottom=0.09, hspace=0.38)
    save_fig(fig, SUPP_DIR, "chain_seven_nonlinear_energy_balance")


def fig_s04_stft(B):
    fig = plt.figure(figsize=(7.20, 9.0))
    gs = GridSpec(
        N_SITES, 2, figure=fig, width_ratios=[1.0, 0.026], hspace=0.085, wspace=0.08
    )
    axes = [fig.add_subplot(gs[r, 0]) for r in range(N_SITES)]
    cax = fig.add_subplot(gs[:, 1])
    im = None
    for row, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        tt, y, fs = uniform_site_series(d, B.tr, TF_TMAX)
        ax = axes[row]
        ax.set_facecolor("#D9D9D9")
        if len(tt) >= 16:
            nper = min(len(y), max(16, int(round(STFT_WINDOW_S * fs))))
            nover = min(nper - 1, int(0.85 * nper))
            f, ts, Z = stft(
                y - np.mean(y),
                fs=fs,
                window="hann",
                nperseg=nper,
                noverlap=nover,
                nfft=1024,
                boundary=None,
                padded=False,
            )
            mm = (f >= 0.7) & (f <= 2.6)
            P = np.abs(Z[mm]) ** 2
            P /= max(float(np.quantile(P, 0.995)), 1e-15)
            P = np.clip(P, 0, 1)
            im = ax.pcolormesh(
                tt[0] + ts, f[mm], P, shading="auto", cmap="magma", vmin=0, vmax=1
            )
            for fr in B.eff_freq:
                ax.axhline(fr, color="white", ls=(0, (3, 3)), lw=0.36, alpha=0.28)
        ax.text(
            0.82,
            0.90,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=7.8,
            fontweight="bold",
            zorder=20,
        )
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlim(0, TF_TMAX)
        ax.set_ylim(0.7, 2.6)
        panel(ax, f"({chr(97 + row)})", x=-0.085, y=1.01)
        if row < N_SITES - 1:
            ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    if im is not None:
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Per-site normalized STFT power")
        cb.ax.tick_params(labelsize=6.8)
    handle = Line2D(
        [0],
        [0],
        color="0.45",
        ls=(0, (3, 3)),
        lw=0.8,
        label=rf"N=3 transferred modes; Hann window {STFT_WINDOW_S:.2f} s",
    )
    fig.legend(
        handles=[handle],
        loc="upper center",
        bbox_to_anchor=(0.69, 0.997),
        frameon=False,
        fontsize=6.1,
    )
    fig.subplots_adjust(left=0.105, right=0.94, top=0.975, bottom=0.055)
    save_fig(fig, SUPP_DIR, "chain_seven_stft")


def fig_s05_quality_bootstrap(B):
    fig = plt.figure(figsize=(9.45, 3.55))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.05, 1.45], wspace=0.44)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(
        B.mac.T, vmin=0, vmax=1, cmap="Greys", origin="upper", aspect="equal"
    )
    for j in range(N_SITES):
        for i in range(N_SITES):
            v = B.mac[i, j]
            ax.text(
                i,
                j,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=4.8,
                color="white" if v > 0.55 else "black",
            )
    ax.set_xticks(range(N_SITES), [f"E{i}" for i in range(1, N_SITES + 1)])
    ax.set_yticks(range(N_SITES), [f"T{i}" for i in range(1, N_SITES + 1)])
    ax.set_xlabel("Experimental mode")
    ax.set_ylabel("Theory mode")
    panel(ax, "(a)")
    cb = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cb.set_label("MAC")
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.12)
    q = B.quality.sort_values("site")
    xb = np.arange(N_SITES)
    a1 = fig.add_subplot(sub[0, 0])
    corr = q.omega_tracker_vs_sg_r.to_numpy(float)
    a1.bar(xb, corr, width=0.60, color="#4C78A8", alpha=0.90)
    lo = max(0.0, min(0.75, float(np.nanmin(corr)) - 0.03))
    a1.set_ylim(lo, 1.01)
    a1.set_ylabel("Correlation", labelpad=5)
    for xx, vv in zip(xb, corr):
        a1.text(
            xx,
            min(vv + 0.006, 1.006),
            f"{vv:.3f}",
            ha="center",
            va="bottom",
            fontsize=4.6,
            color=".25",
        )
    a1.set_xticks(xb)
    a1.tick_params(labelbottom=False)
    clean_ax(a1, True)
    panel(a1, "(b)", x=-0.16, y=1.04)
    a2 = fig.add_subplot(sub[1, 0])
    a2.bar(xb, q.omega_tracker_vs_sg_rmse_deg_s, width=0.60, color=".58", alpha=0.78)
    a2.set_ylabel(r"RMSE (deg s$^{-1}$)", labelpad=5)
    a2.set_xticks(xb, [f"M{i}" for i in range(1, N_SITES + 1)])
    clean_ax(a2, True)
    ax = fig.add_subplot(gs[0, 2])
    if len(B.modal_boot):
        for j in range(N_SITES):
            e = B.mac_assignment[j]
            col = f"f{e + 1}_Hz"
            if col not in B.modal_boot:
                continue
            vals = B.modal_boot[col].to_numpy(float)
            parts = ax.violinplot(
                vals, positions=[j + 1], widths=0.58, showextrema=False
            )
            for body in parts["bodies"]:
                body.set_alpha(0.28)
                body.set_facecolor(MODE_COLORS[j])
                body.set_edgecolor(MODE_COLORS[j])
            ax.scatter(
                j + 1,
                B.modal_fit["freq_theory_order"][j],
                s=25,
                facecolor="white",
                edgecolor=MODE_COLORS[j],
                linewidth=1.0,
                zorder=3,
                label="Experiment" if j == 0 else None,
            )
            ax.scatter(
                j + 1,
                B.eff_freq[j],
                marker="D",
                s=21,
                color=THEORY_COLOR,
                zorder=3,
                label="Transferred theory" if j == 0 else None,
            )
    ax.set_xticks(range(1, N_SITES + 1), [str(i) for i in range(1, N_SITES + 1)])
    ax.set_xlabel("Theory mode")
    ax.set_ylabel("Frequency (Hz)")
    clean_ax(ax, True)
    panel(ax, "(c)")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.94, bottom=0.18)
    save_fig(fig, SUPP_DIR, "chain_seven_modal_mac_quality_bootstrap")


def fig_s06_mode_shape_comparison(B):
    """Complex-MAC comparison with a signed, phase-aligned real-component display.

    MAC itself is computed from the full complex vectors.  The plotted circles
    show only the real component after one global phase alignment, so the axis
    label states this explicitly rather than calling it an absolute mode shape.
    """
    E = B.modal_fit["complex_modes"]
    Tobs, _ = observation_modes(B.eff_eq, B.eff_modes)
    fig = plt.figure(figsize=(9.0, 5.15))
    gs = GridSpec(2, 8, figure=fig, wspace=0.55, hspace=0.42)
    axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[0, 4:6]),
        fig.add_subplot(gs[0, 6:8]),
        fig.add_subplot(gs[1, 1:3]),
        fig.add_subplot(gs[1, 3:5]),
        fig.add_subplot(gs[1, 5:7]),
    ]
    x = np.arange(1, N_SITES + 1)
    for j, ax in enumerate(axes):
        eidx = B.mac_assignment[j]
        ev = E[:, eidx].copy()
        tv = Tobs[:, j].astype(complex)
        tv = tv / max(np.linalg.norm(tv), 1e-30)
        ev = ev / max(np.linalg.norm(ev), 1e-30)
        phase = np.angle(np.vdot(tv, ev))
        ev = ev * np.exp(-1j * phase)
        er = np.real(ev)
        tr = np.real(tv)
        sc = max(np.max(np.abs(er)), np.max(np.abs(tr)), 1e-12)
        er /= sc
        tr /= sc
        imag_ratio = float(np.linalg.norm(np.imag(ev)) / max(np.linalg.norm(ev), 1e-30))
        ax.axhline(0, color=".75", lw=0.5)
        ax.plot(x, tr, "-D", ms=3.2, lw=1.05, color=THEORY_COLOR, label="Theory")
        ax.plot(
            x,
            er,
            "o",
            ms=4.0,
            mfc="white",
            mec=MODE_COLORS[j],
            mew=1.0,
            label="Experiment, phase-aligned real part",
        )
        ax.set_title(f"Mode {j + 1}   MAC={B.mac_assigned[j]:.3f}", fontsize=7.2)
        ax.text(
            0.98,
            0.04,
            f"imaginary fraction = {imag_ratio:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=4.9,
            color=".38",
        )
        ax.set_ylim(-1.15, 1.15)
        ax.set_xticks(x)
        clean_ax(ax, True)
        if j in (0, 4):
            ax.set_ylabel("Phase-aligned real component")
        if j >= 4:
            ax.set_xlabel("Magnet site")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995)
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.10)
    save_fig(fig, SUPP_DIR, "chain_seven_mode_shape_comparison")


def save_summary(B):
    # Complex experimental mode vectors and observation-space theory vectors.
    E = B.modal_fit["complex_modes"]
    Tobs, _ = observation_modes(B.eff_eq, B.eff_modes)
    rows = []
    for n in range(N_SITES):
        eidx = B.mac_assignment[n]
        for k, s in enumerate(SITE_ORDER):
            rows.append(
                {
                    "theory_mode": n + 1,
                    "assigned_experimental_mode": int(eidx + 1),
                    "site": s,
                    "exp_mode_real": float(np.real(E[k, eidx])),
                    "exp_mode_imag": float(np.imag(E[k, eidx])),
                    "theory_observation_mode": float(Tobs[k, n]),
                }
            )
    write_table(pd.DataFrame(rows), "chain_seven_mode_shapes.csv")

    write_table(
        pd.DataFrame(
            {
                "site": SITE_ORDER,
                "release_eta_deg": np.rad2deg(B.eff_theory["eta0"]),
                "release_theta_deg": np.rad2deg(B.eff_theory["theta0"]),
                "release_xi_deg": np.rad2deg(B.eff_theory["xi0"]),
                "source": B.eff_theory["release_source"],
            }
        ),
        "chain_seven_release_state.csv",
    )

    with open(CSV_DIR / "chain_seven_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"release_time_s = {B.tr:.9f}\n")
        f.write(f"release_time_uncertainty_s = {B.tr_unc:.9f}\n")
        f.write(f"release_detection_meta = {B.tr_meta}\n")
        f.write(f"lambda_transferred_from_N3 = {LAMBDA_FROM_N3:.9f}\n")
        f.write(
            "raw_theory_freq_Hz = " + np.array2string(B.raw_freq, precision=6) + "\n"
        )
        f.write(
            "effective_theory_freq_Hz = "
            + np.array2string(B.eff_freq, precision=6)
            + "\n"
        )
        f.write(
            "experimental_freq_theory_order_Hz = "
            + np.array2string(B.modal_fit["freq_theory_order"], precision=6)
            + "\n"
        )
        f.write("assigned_MAC = " + np.array2string(B.mac_assigned, precision=6) + "\n")
        f.write(f"joint_seven_mode_fit_RMS_deg = {B.modal_fit['rms_deg']:.6f}\n")
        f.write(
            f"modal_AIC = {B.modal_fit['AIC']:.6f}\nmodal_BIC = {B.modal_fit['BIC']:.6f}\n"
        )
        f.write(
            f"modal_common_window_s = [{B.modal_t.min():.6f}, {B.modal_t.max():.6f}] relative to release\n"
        )
        f.write(f"bootstrap_successes = {len(B.modal_boot)}/{BOOTSTRAP_N}\n")
        f.write(
            "release_initial_condition_rule: unavailable release sites are reconstructed only by constrained static equilibrium dV/dtheta_i=0 with measured sites fixed; no backward interpolation.\n"
        )
        f.write(
            "trajectory comparison: absolute experimental time; no temporal alignment and no amplitude rescaling.\n"
        )


def print_summary(B):
    print("\n" + "=" * 96)
    print("N=7, a=60 mm | rigorous N=3 -> N=7 cross-chain finite-cylinder validation")
    print("=" * 96)
    print(f"Core: {CORE_PATH}")
    print(f"Release time t_r = {B.tr:.6f} +/- {B.tr_unc:.6f} s")
    print(f"lambda_m transferred from N=3 = {LAMBDA_FROM_N3:.6f}  [NOT re-fitted]")
    print("Independent theory frequencies [Hz] =", np.round(B.raw_freq, 6))
    print("Transferred effective theory [Hz]    =", np.round(B.eff_freq, 6))
    print(
        "Experimental frequencies [theory order, Hz] =",
        np.round(B.modal_fit["freq_theory_order"], 6),
    )
    print(
        "Relative frequency errors [%] =",
        np.round(
            100
            * (B.eff_freq - B.modal_fit["freq_theory_order"])
            / B.modal_fit["freq_theory_order"],
            3,
        ),
    )
    print("Assigned complex MAC =", np.round(B.mac_assigned, 5))
    ferr = (
        100
        * (B.eff_freq - B.modal_fit["freq_theory_order"])
        / B.modal_fit["freq_theory_order"]
    )
    print(f"Mean absolute relative frequency error = {np.mean(np.abs(ferr)):.3f}%")
    print(f"RMS relative frequency error = {np.sqrt(np.mean(ferr * ferr)):.3f}%")
    print(
        f"Mean assigned MAC = {np.mean(B.mac_assigned):.5f}; minimum assigned MAC = {np.min(B.mac_assigned):.5f}"
    )
    print(f"Joint seven-mode fit RMS = {B.modal_fit['rms_deg']:.4f} deg")
    print(f"Bootstrap successes = {len(B.modal_boot)}/{BOOTSTRAP_N}")
    print(
        "Effective-model release state eta0 [deg] =",
        np.round(np.rad2deg(B.eff_theory["eta0"]), 4),
    )
    print("Release-state sources =", B.eff_theory["release_source"])
    print("\nData quality:")
    cols = [
        "site",
        "t_min_s",
        "t_max_s",
        "release_relative_start_s",
        "fs_Hz",
        "missing_frame_gaps",
        "invalid_points",
        "tail_equilibrium_deg",
        "omega_tracker_vs_sg_r",
        "omega_tracker_vs_sg_rmse_deg_s",
    ]
    print(B.quality[cols].to_string(index=False))
    print("\nFirst-major-turn table:")
    print(B.turns.to_string(index=False))


# 14. MAIN


def main():
    set_style()
    print("=" * 96)
    print("N=7, a=60 mm | rigorous theory-experiment cross-chain figure system")
    print("=" * 96)

    print(
        "lambda_m is transferred unchanged from N=3; N=7 is an independent chain-length validation."
    )
    if QUICK:
        print(
            "WARNING: QUICK mode uses a coarse 7x7 / 4x8 finite-cylinder lookup for smoke/layout testing only; do not interpret QUICK theory frequencies, MAC or trajectories physically."
        )
    B = run_analysis()
    print("\nGenerating main-text figures ...")
    fig01_time_comparison(B)
    fig03_modal_consistency(B)
    fig04_wavelet(B)
    fig05_spatiotemporal(B)
    print("Generating supplementary figures ...")
    fig_s01_phase_portraits(B)
    fig_s02_modal_coordinates(B)
    fig_s03_energy(B)
    fig_s04_stft(B)
    fig_s05_quality_bootstrap(B)
    fig_s06_mode_shape_comparison(B)
    save_summary(B)
    print_summary(B)
    print(f"\nSaved to: {OUT_ROOT}")


if __name__ == "__main__":
    main()
