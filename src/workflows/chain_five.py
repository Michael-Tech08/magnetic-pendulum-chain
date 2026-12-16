# -*- coding: utf-8 -*-
"""5-pendulum trajectories, modes and energy transport.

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

OUT_ROOT = FIGURES_DIR / "chain_five"
MAIN_DIR = OUT_ROOT / "main"
SUPP_DIR = OUT_ROOT / "supplementary"
CSV_DIR = OUT_ROOT / "tables"
CACHE_DIR = CACHE_DIR
for _p in (OUT_ROOT, MAIN_DIR, SUPP_DIR, CSV_DIR, CACHE_DIR):
    _p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("CHAIN_FIVE_QUICK", "0").strip() == "1"
SAVE_PNG_DPI = 260 if QUICK else 600
RNG_SEED = 20260829

FILE_CANDIDATES = {
    i: [
        DATA_DIR / f"5个摆摆动视频{i}号磁铁运动数据.txt",
        (PAPER_DATA_DIR / "代码" / f"5个摆摆动视频{i}号磁铁运动数据.txt"),
        (PAPER_DATA_DIR / "代码" / f"5个摆摆动视频{i}号磁铁运动数据(2).txt"),
        (PAPER_DATA_DIR / "代码" / f"5个摆摆动视频{i}号磁铁运动数据(1).txt"),
    ]
    for i in range(1, 6)
}

SITE_ORDER = [1, 2, 3, 4, 5]  # physical left -> right
PLOT_ORDER = [5, 4, 3, 2, 1]  # propagation narrative
RELEASE_SITE = 5
OBS_ORIGIN_SITE = 3  # fixed Tracker polar origin pivot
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

# Independent field-scan magnetizations, magnets 1..5.
M_KA_M = {
    1: 376.0716,
    2: 337.7114,
    3: 447.5570,
    4: 434.1561,
    5: 451.2323,
}
M_VALUES = np.array([M_KA_M[i] for i in SITE_ORDER], float) * 1e3
EPS_VALUES = np.array([+1.0, -1.0, +1.0, -1.0, +1.0], float)

LAMBDA_FROM_N3 = 0.473305

# Lookup fidelity.  Full mode reproduces the N=3 81 x 81 / 8 x 16 audit setting.
THETA_MAX_DEG = 24.0
THETA_GRID_N = 9 if QUICK else 81
QUAD_N_R = 8
QUAD_N_PHI = 16

# Experiment processing.
TAIL_EQUILIBRIUM_DURATION = 8.0
SG_WINDOW = 7
SG_POLY = 3
SPIKE_RESIDUAL_DEG = 4.0
SPIKE_OMEGA_DEG_S = 180.0
EXP_SCATTER_EVERY = 2
RELEASE_SEARCH_WINDOW_S = (2.80, 3.50)
SET_INITIAL_VELOCITY_ZERO = True

# Time windows relative to release.
MAIN_TMAX = 8.0
EARLY_TMAX = 1.45
TF_TMAX = 20.0
PHASE_TMAX = 8.0
ENERGY_TMAX = 8.0
METRIC_WINDOWS = [0.5, 1.0, 1.5, 2.4, 4.0, 8.0]

# Modal fit uses only the five-channel common window.
MODAL_TMIN_AFTER_COMMON_START = 0.05
MODAL_TMAX_REL = 16.5
MODAL_FREQ_RANGE = (1.10, 2.35)
BOOTSTRAP_N = 4 if QUICK else 160
BOOTSTRAP_BLOCK_S = 0.55

# ODE tolerances.
SOLVER_MAX_STEP = 0.004 if QUICK else 0.0025
SOLVER_RTOL = 1e-9 if QUICK else 2e-10
SOLVER_ATOL = 1e-11 if QUICK else 2e-12

# First-major-turn definition, matching the N=3 operational event idea.
TURN_TMAX = 1.35
TURN_MIN_EXCURSION_DEG = 0.75
TURN_NOISE_MULTIPLIER = 3.0
TURN_MIN_DISTANCE_S = 0.12

# Time-frequency settings.
WAVELET_W0 = 6.0
WAVELET_COI_EFOLD = np.sqrt(2.0)
WAVELET_FREQS = np.linspace(0.7, 2.7, 64 if QUICK else 260)
STFT_WINDOW_S = 4.22

SITE_COLOR = {
    1: "#38598C",
    2: "#2F7F79",
    3: "#B18A2B",
    4: "#C56B2A",
    5: "#8C2F39",
}
THEORY_COLOR = "#111111"
RAW_MODEL_COLOR = "#A9A9A9"
MODE_COLORS = ["#3568A8", "#2A8C82", "#B88C1D", "#B85C2B", "#9A365B"]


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
    spec = importlib.util.spec_from_file_location("chain_five_cylinder", path)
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


def load_tracker_txt(path: Path, sign=1.0) -> pd.DataFrame:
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
        raise ValueError(f"Too few numeric samples in {path}")
    dt = np.diff(df.t.to_numpy(float))
    dt = dt[dt > 0]
    df.attrs["dt_median"] = float(np.median(dt))
    df.attrs["fs"] = 1.0 / df.attrs["dt_median"]
    df.attrs["path"] = str(path)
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
    th_clean[~good] = np.interp(out.loc[~good, "t"], out.loc[good, "t"], th_clean[good])
    dt = float(out.attrs["dt_median"])
    w = min(SG_WINDOW, len(out) - (1 - len(out) % 2))
    w = max(w, 5)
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


def robust_tail_equilibrium(df: pd.DataFrame):
    tmax = float(df.t.max())
    x = df.loc[df.t >= tmax - TAIL_EQUILIBRIUM_DURATION, "theta_clean_deg"].to_numpy(
        float
    )
    med = float(np.median(x))
    sig = float(1.4826 * np.median(np.abs(x - med)))
    return med, sig


def detect_release_time(df: pd.DataFrame):
    lo, hi = RELEASE_SEARCH_WINDOW_S
    w = df[(df.t >= lo) & (df.t <= hi)]
    if len(w) < 8:
        raise ValueError("Release search window has too few points")
    t = w.t.to_numpy(float)
    y = w.theta_sg_deg.to_numpy(float)
    pks, _ = find_peaks(y, distance=max(2, int(0.12 / df.attrs["dt_median"])))
    j = int(pks[np.argmax(y[pks])]) if len(pks) else int(np.argmax(y))
    if 1 <= j < len(y) - 1:
        tt = t[j - 1 : j + 2]
        yy = y[j - 1 : j + 2]
        co = np.polyfit(tt, yy, 2)
        if co[0] < 0:
            tv = -co[1] / (2 * co[0])
            if tt[0] <= tv <= tt[-1]:
                return float(tv)
    return float(t[j])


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
    tr = detect_release_time(data[RELEASE_SITE])
    for d in data.values():
        d["tau"] = d.t - tr
    return data, tr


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
    theta_eq = np.asarray(theta_eq, float).reshape(5)
    eta = np.asarray(eta, float)
    squeeze = eta.ndim == 1
    E = eta.reshape(5, 1) if squeeze else eta
    if E.shape[0] != 5:
        raise ValueError(E.shape)
    ED = None
    if eta_dot is not None:
        ed = np.asarray(eta_dot, float)
        ED = ed.reshape(5, 1) if squeeze else ed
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


# 5. FINITE-CYLINDER N=5 MODEL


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
        d_values=[A, 2 * A, 3 * A, 4 * A],
        theta_max=np.deg2rad(THETA_MAX_DEG),
        theta_n=THETA_GRID_N,
    )
    return kernel, lookup


def build_model(lookup, scale):
    mdl = CouplingScaledChainModel(lookup, MechFixed(), M_VALUES, EPS_VALUES, A, scale)
    eq_info = mdl.solve_equilibrium()
    eq = np.asarray(eq_info["theta"], float)
    w2, freq, modes, H = mdl.normal_modes(eq)
    return mdl, eq_info, eq, np.asarray(freq), np.asarray(modes), np.asarray(H)


# 6. FIVE-CHANNEL EXPERIMENTAL MODAL IDENTIFICATION


def common_modal_grid(data, tr):
    starts = [float(d.t.min() - tr) for d in data.values()]
    ends = [float(d.t.max() - tr) for d in data.values()]
    t0 = max(starts) + MODAL_TMIN_AFTER_COMMON_START
    t1 = min(min(ends), MODAL_TMAX_REL)
    if t1 - t0 < 8.0:
        raise RuntimeError(f"Common modal window too short: [{t0:.3f},{t1:.3f}] s")
    dt = float(np.median([d.attrs["dt_median"] for d in data.values()]))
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


def initial_frequency_guesses(t, Y, theory_freq):
    """Data-driven five-frequency starts from the common five-channel spectrum.

    First retain resolved local peaks.  Then fill unresolved/shoulder modes from
    the strongest remaining spectrum bins, enforcing only a 0.050 Hz minimum
    separation.  This is important for the low pair near 1.37--1.46 Hz.
    """
    fs = 1.0 / np.median(np.diff(t))
    specs = []
    for y in Y:
        f, p = periodogram(y - np.mean(y), fs=fs, window="hann", scaling="spectrum")
        specs.append(p)
    P = np.mean(specs, axis=0)
    mask = (f >= MODAL_FREQ_RANGE[0]) & (f <= MODAL_FREQ_RANGE[1])
    fm, pm = f[mask], P[mask]
    df = float(np.median(np.diff(fm)))
    pk, _ = find_peaks(
        pm,
        distance=max(1, int(round(0.075 / df))),
        prominence=max(np.max(pm) * 0.001, 1e-15),
    )
    chosen = []
    # Strong local peaks first.
    for idx in pk[np.argsort(pm[pk])[::-1]]:
        ff = float(fm[idx])
        if all(abs(ff - g) >= 0.050 for g in chosen):
            chosen.append(ff)
        if len(chosen) == 5:
            break
    # Then allow a spectral shoulder to supply a closely spaced unresolved mode.
    if len(chosen) < 5:
        for idx in np.argsort(pm)[::-1]:
            ff = float(fm[idx])
            if all(abs(ff - g) >= 0.050 for g in chosen):
                chosen.append(ff)
            if len(chosen) == 5:
                break
    if len(chosen) == 5:
        return np.sort(np.asarray(chosen, float))
    th = np.sort(np.asarray(theory_freq, float))
    if np.all(np.isfinite(th)) and np.all(
        (th > MODAL_FREQ_RANGE[0]) & (th < MODAL_FREQ_RANGE[1])
    ):
        return th
    return np.array([1.37, 1.46, 1.66, 1.89, 2.09], float)


def fit_shared_modes(t, Y, f0):
    f0 = np.sort(np.asarray(f0, float))
    # Non-overlapping bounds centered halfway between initial guesses.
    mids = 0.5 * (f0[:-1] + f0[1:])
    lo = np.r_[MODAL_FREQ_RANGE[0], mids]
    hi = np.r_[mids, MODAL_FREQ_RANGE[1]]
    # Slightly widen each interior sector but keep ordering guaranteed.
    lo = np.minimum(lo, f0 - 0.02)
    hi = np.maximum(hi, f0 + 0.02)
    lo[0] = max(lo[0], MODAL_FREQ_RANGE[0])
    hi[-1] = min(hi[-1], MODAL_FREQ_RANGE[1])

    def solve_linear(freqs, Yin):
        X = modal_design(t, freqs)
        coef = np.linalg.lstsq(X, Yin.T, rcond=None)[0]  # columns=sites
        fit = (X @ coef).T
        return coef, fit

    def residual(freqs):
        _, fit = solve_linear(freqs, Y)
        return (fit - Y).ravel()

    res = least_squares(
        residual, f0, bounds=(lo, hi), xtol=2e-12, ftol=2e-12, gtol=2e-12, max_nfev=3000
    )
    freqs = np.sort(res.x)
    coef, fit = solve_linear(freqs, Y)
    # Complex spatial mode amplitudes: A cos + B sin -> A - iB.
    C = np.empty((5, 5), complex)
    for n in range(5):
        Acoef = coef[2 + 2 * n, :]
        Bcoef = coef[3 + 2 * n, :]
        C[:, n] = Acoef - 1j * Bcoef
        norm = np.linalg.norm(C[:, n])
        if norm > 0:
            C[:, n] /= norm
    rms = float(np.sqrt(np.mean((fit - Y) ** 2)))
    return {
        "freq": freqs,
        "coef": coef,
        "fit": fit,
        "complex_modes": C,
        "rms_deg": rms,
        "result": res,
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
            # same variable projection, with fixed baseline frequencies as starts
            modal_design(t, fit0["freq"])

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
                rr, f0, bounds=(lo, hi), max_nfev=1200, xtol=1e-9, ftol=1e-9, gtol=1e-9
            )
            f = np.sort(r.x)
            rows.append([b, *f])
        except Exception:
            continue
    cols = ["bootstrap"] + [f"f{i}_Hz" for i in range(1, 6)]
    df = pd.DataFrame(rows, columns=cols)
    return df


# 7. RELEASE-STATE INITIALIZATION AND FULL NONLINEAR SIMULATION


def measured_release_eta(data, tr):
    """Measured centered Tracker observations at release; missing sites stay NaN."""
    eta = np.full(5, np.nan, float)
    src = ["missing_at_release"] * 5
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
    for i in range(5):
        for j in range(i + 1, 5):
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
    om0 = np.zeros(5)

    def rhs(_, y):
        th = y[:5]
        om = y[5:]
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
    th = sol.y[:5]
    om = sol.y[5:]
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
    starts = [d.t.min() - tr for d in data.values()]
    ends = [d.t.max() - tr for d in data.values()]
    lo = max(starts) if start is None else max(max(starts), start)
    hi = min(min(ends), tmax)
    dt = float(np.median([d.attrs["dt_median"] for d in data.values()]))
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
    J = np.eye(5) * I_EFF
    Q = modes.T @ J @ xi
    Qd = modes.T @ J @ om
    Qt = (
        modes.T
        @ J
        @ np.vstack([np.interp(t, theory["t"], theory["xi"][k]) for k in range(5)])
    )
    Qdt = (
        modes.T
        @ J
        @ np.vstack([np.interp(t, theory["t"], theory["omega"][k]) for k in range(5)])
    )
    return t, Q, Qd, Qt, Qdt, audit


# 9. LOCAL ENERGY AND PAIRWISE ENERGY TRANSPORT

#
# Local-energy convention

# For a pairwise potential V = sum_i Vg_i + sum_{i<j} U_ij, define
#
#   E_i = 1/2 I omega_i^2
#         + [Vg_i(theta_i)-Vg_i(theta_i*)]
#         + 1/2 sum_{j != i} [U_ij(theta_i,theta_j)-U_ij(theta_i*,theta_j*)].
#
# The half-pair partition is symmetric and gives exactly
#   sum_i E_i = T + V(theta) - V(theta*).
#
# For i<j, define the signed pair current
#
#   J_{i->j} = 1/2 [ (dU_ij/dtheta_i) omega_i
#                    - (dU_ij/dtheta_j) omega_j ].
#
# Positive J_{i->j} means energy is transferred from the left/site-i local
# energy budget to the right/site-j budget.  With local viscous dissipation
# P_i^diss = C_ROT omega_i^2,
#
#   dE_i/dt + sum_j J_{i->j} + P_i^diss = 0,
#
# where J_{j->i}=-J_{i->j}.  This identity is exact for the model and remains
# valid for a general pair potential U_ij(theta_i,theta_j); it does not require
# a nearest-neighbour or difference-coordinate interaction.
#
# The experimental reconstruction uses the N=3-transferred effective model
# (lambda_m fixed at 0.473305) to evaluate U_ij and its angular derivatives at
# the measured, observation-inverted physical states.  No N=5 energy fit is
# performed.

PAIR_INDEX = [(i, j) for i in range(5) for j in range(i + 1, 5)]


def _pair_quantities(model, i, j, ti, tj):
    """Return U_ij, dU/dtheta_i and dU/dtheta_j for one physical pair."""
    d = (j - i) * model.a
    fac = model.pair_factor(i, j)
    U = fac * model.lookup.G(d, float(ti), float(tj))
    dUi = fac * model.lookup.dG_dti(d, float(ti), float(tj))
    dUj = fac * model.lookup.dG_dtj(d, float(ti), float(tj))
    return float(U), float(dUi), float(dUj)


def local_energy_transport(model, theta_eq, t, theta, omega):
    """Evaluate site energies and pair currents for synchronized physical states.

    Parameters
    ----------
    model
        Effective finite-cylinder chain model.  Its pair_factor already contains
        the transferred lambda_m scale when CouplingScaledChainModel is used.
    theta_eq : (N,) array
        Equilibrium generalized coordinates used as the zero of excess energy.
    t : (T,) array
        Time relative to release.
    theta, omega : (N,T) arrays
        Physical generalized coordinates and angular velocities.

    Returns
    -------
    dict
        E_site_J               local excess energy E_i(t)
        E_total_J              sum_i E_i(t)
        P_diss_site_W          local viscous dissipation C_ROT*omega_i^2
        J_pair_W               dict[(site_i,site_j)] -> J_{i->j}(t), i<j
        Q_pair_J               time integral of each J_{i->j}
        cut_flux_W             net left-to-right current across cuts 1|2,...,4|5
        cut_transfer_J         time integral of each cut flux
        continuity_residual_W  dE_i/dt + outflow_i + P_i^diss
        system_residual_W      d(sum E_i)/dt + sum_i P_i^diss

    Notes
    -----
    E_i is an excess energy relative to the equilibrium configuration.  Because
    pair energy is shared equally between its two sites, an individual E_i can
    be signed even when the total excess mechanical energy is positive.
    """
    t = np.asarray(t, float)
    theta_eq = np.asarray(theta_eq, float).reshape(-1)
    theta = np.asarray(theta, float)
    omega = np.asarray(omega, float)

    if theta.ndim != 2 or omega.shape != theta.shape:
        raise ValueError("theta and omega must have identical shape (N,T)")
    N, nt = theta.shape
    if N != len(theta_eq) or len(t) != nt:
        raise ValueError("Incompatible theta_eq / t / state dimensions")
    if N != model.N:
        raise ValueError("State dimension does not match chain model")
    if nt < 3:
        raise ValueError("At least three synchronized samples are required")

    # Local kinetic and gravitational excess energies.
    E_site = 0.5 * I_EFF * omega**2
    E_site += K_G * (np.cos(theta_eq)[:, None] - np.cos(theta))

    pair_U_excess = {}
    pair_J = {}
    pair_Q = {}
    outflow = np.zeros_like(E_site)

    # Equilibrium pair energies are constants and set the local-energy zero.
    Ueq = {}
    for i, j in PAIR_INDEX:
        U0, _, _ = _pair_quantities(model, i, j, theta_eq[i], theta_eq[j])
        Ueq[(i, j)] = U0

    for i, j in PAIR_INDEX:
        dU = np.empty(nt, float)
        Jij = np.empty(nt, float)
        for n in range(nt):
            U, dUi, dUj = _pair_quantities(model, i, j, theta[i, n], theta[j, n])
            dU[n] = U - Ueq[(i, j)]
            # Positive sign is i -> j.
            Jij[n] = 0.5 * (dUi * omega[i, n] - dUj * omega[j, n])

        # Symmetric half-pair local-energy partition.
        E_site[i] += 0.5 * dU
        E_site[j] += 0.5 * dU

        # Continuity convention: positive Jij leaves site i and enters site j.
        outflow[i] += Jij
        outflow[j] -= Jij

        key = (i + 1, j + 1)  # physical site labels, 1-based
        pair_U_excess[key] = dU
        pair_J[key] = Jij
        pair_Q[key] = np.r_[0.0, cumulative_trapezoid(Jij, t)]

    P_diss = C_ROT * omega**2
    E_total = np.sum(E_site, axis=0)
    P_diss_total = np.sum(P_diss, axis=0)

    # Long-range-aware flux across each geometrical cut.  For cut k|k+1,
    # sum every pair i->j with i<=k<j, not just the nearest-neighbour bond.
    cut_flux = np.zeros((N - 1, nt), float)
    for cut in range(1, N):  # physical cut after site=cut
        for (si, sj), Jij in pair_J.items():
            if si <= cut < sj:
                cut_flux[cut - 1] += Jij
    cut_transfer = np.vstack(
        [np.r_[0.0, cumulative_trapezoid(cut_flux[k], t)] for k in range(N - 1)]
    )

    # Numerical continuity audit.  For experimental data this residual measures
    # consistency of the reconstructed state with the transferred model and
    # differentiation noise; it is not forced to zero.
    dE_dt = np.gradient(E_site, t, axis=1, edge_order=2)
    continuity_residual = dE_dt + outflow + P_diss
    dEtot_dt = np.gradient(E_total, t, edge_order=2)
    system_residual = dEtot_dt + P_diss_total

    D_total = np.r_[0.0, cumulative_trapezoid(P_diss_total, t)]
    energy_closure = E_total + D_total - E_total[0]

    return {
        "t": t,
        "theta": theta,
        "omega": omega,
        "E_site_J": E_site,
        "E_total_J": E_total,
        "P_diss_site_W": P_diss,
        "P_diss_total_W": P_diss_total,
        "pair_U_excess_J": pair_U_excess,
        "J_pair_W": pair_J,
        "Q_pair_J": pair_Q,
        "cut_flux_W": cut_flux,
        "cut_transfer_J": cut_transfer,
        "continuity_residual_W": continuity_residual,
        "system_residual_W": system_residual,
        "D_total_J": D_total,
        "energy_closure_J": energy_closure,
    }


def experimental_energy_transport(data, tr, model, theta_eq, tmax=ENERGY_TMAX):
    """Experimental E_i(t), J_i->j(t) on the genuine five-channel common window."""
    t, xi, om, audit = physical_experiment(data, tr, theta_eq, tmax=tmax, start=None)
    theta = np.asarray(theta_eq, float)[:, None] + xi
    out = local_energy_transport(model, theta_eq, t, theta, om)
    out["observation_inverse_audit"] = audit
    out["source"] = "experiment_five_channel_common_window"
    return out


def theory_energy_transport(theory, model, theta_eq, tmax=ENERGY_TMAX):
    """Transferred-model E_i(t), J_i->j(t) on its full forward trajectory."""
    m = theory["t"] <= float(tmax)
    t = np.asarray(theory["t"][m], float)
    theta = np.asarray(theory["theta"][:, m], float)
    omega = np.asarray(theory["omega"][:, m], float)
    out = local_energy_transport(model, theta_eq, t, theta, omega)
    out["source"] = "theory"
    return out


def transport_dataframe(T):
    """Wide SI-unit table for reproducible energy-transport analysis."""
    df = pd.DataFrame(
        {
            "t_s": T["t"],
            "E_total_J": T["E_total_J"],
            "P_diss_total_W": T["P_diss_total_W"],
            "system_residual_W": T["system_residual_W"],
            "energy_closure_J": T["energy_closure_J"],
        }
    )
    for k, site in enumerate(SITE_ORDER):
        df[f"E{site}_J"] = T["E_site_J"][k]
        df[f"P_diss_{site}_W"] = T["P_diss_site_W"][k]
        df[f"continuity_residual_{site}_W"] = T["continuity_residual_W"][k]
    for (i, j), arr in T["J_pair_W"].items():
        df[f"J_{i}_to_{j}_W"] = arr
        df[f"Q_{i}_to_{j}_J"] = T["Q_pair_J"][(i, j)]
    for cut in range(1, 5):
        df[f"Phi_cut_{cut}_{cut + 1}_W"] = T["cut_flux_W"][cut - 1]
        df[f"Qcut_{cut}_{cut + 1}_J"] = T["cut_transfer_J"][cut - 1]
    return df


def save_energy_transport_csv(expT, thT):
    write_table(transport_dataframe(expT), "chain_five_energy_transport_experiment.csv")
    write_table(transport_dataframe(thT), "chain_five_energy_transport_theory.csv")

    # Compact pairwise integrated-transfer table over each available window.
    rows = []
    for source, T in [("experiment", expT), ("theory", thT)]:
        for (i, j), Q in T["Q_pair_J"].items():
            rows.append(
                {
                    "source": source,
                    "site_i": i,
                    "site_j": j,
                    "t_start_s": float(T["t"][0]),
                    "t_end_s": float(T["t"][-1]),
                    "net_pair_transfer_J": float(Q[-1]),
                    "peak_abs_current_W": float(np.max(np.abs(T["J_pair_W"][(i, j)]))),
                }
            )
    write_table(pd.DataFrame(rows), "chain_five_pair_energy_transfer_summary.csv")


# 10. DATA QUALITY AUDIT


def data_quality_audit(data, tr):
    rows = []
    for s in SITE_ORDER:
        d = data[s]
        lo = max(float(d.t.min()), tr + 2.7)
        hi = min(float(d.t.max()), tr + 16.5)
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
                "t_min_s": d.t.min(),
                "t_max_s": d.t.max(),
                "fs_Hz": d.attrs["fs"],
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
    exp_transport: dict
    theory_transport: dict


def run_analysis():
    data, tr = prepare_experiment()
    print(f"Detected release time t_r = {tr:.6f} s")
    kernel, lookup = build_lookup()
    raw_model, raw_info, raw_eq, raw_freq, raw_modes, Hraw = build_model(lookup, 1.0)
    eff_model, eff_info, eff_eq, eff_freq, eff_modes, Heff = build_model(
        lookup, LAMBDA_FROM_N3
    )

    eff_obs_modes, Hobs = observation_modes(eff_eq, eff_modes)
    mt, mY = common_modal_grid(data, tr)
    f0 = initial_frequency_guesses(mt, mY, eff_freq)
    mf = fit_shared_modes(mt, mY, f0)
    mac = complex_mac(mf["complex_modes"], eff_obs_modes)
    ass, macv = assign_mac(mac)
    boot = bootstrap_modal_fit(mt, mY, mf)

    # Theory mode order <- assigned experiment rows.
    mf["freq_theory_order"] = np.array([mf["freq"][ass[j]] for j in range(5)])
    mf["mac_assignment_theory_to_exp"] = ass
    mf["mac_assigned"] = macv

    raw_th = simulate_model(raw_model, raw_eq, data, tr, max(MAIN_TMAX, PHASE_TMAX))
    eff_th = simulate_model(eff_model, eff_eq, data, tr, max(TF_TMAX, PHASE_TMAX))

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

    # Experimental energy transport is reconstructed only where all five
    # Tracker channels overlap.  The same transferred effective model is used
    # to evaluate both experimental and theoretical energies/currents.
    exp_transport = experimental_energy_transport(
        data, tr, eff_model, eff_eq, tmax=ENERGY_TMAX
    )
    theory_transport = theory_energy_transport(
        eff_th, eff_model, eff_eq, tmax=ENERGY_TMAX
    )

    # Persist core numeric results immediately.
    write_table(quality, "chain_five_data_quality.csv")
    write_table(metrics, "chain_five_waveform_metrics.csv")
    write_table(turns, "chain_five_turning_times.csv")
    write_table(boot, "chain_five_modal_bootstrap.csv")
    write_table(
        pd.DataFrame(
            {
                "theory_mode": np.arange(1, 6),
                "f_exp_Hz": mf["freq_theory_order"],
                "f_raw_Hz": raw_freq,
                "f_effective_Hz": eff_freq,
                "rel_error_effective_pct": 100
                * (eff_freq - mf["freq_theory_order"])
                / mf["freq_theory_order"],
                "MAC": macv,
            }
        ),
        "chain_five_modal_identification.csv",
    )
    save_energy_transport_csv(exp_transport, theory_transport)

    return Bundle(
        data,
        tr,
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
        exp_transport,
        theory_transport,
    )


# 11. FIGURES -- MAIN TEXT


def fig01_time_comparison(B):
    fig = plt.figure(figsize=(7.35, 8.15))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[3.35, 1.15], hspace=0.17, wspace=0.15)
    full_axes = []

    for row, s in enumerate(PLOT_ORDER):
        ax = fig.add_subplot(gs[row, 0])
        ae = fig.add_subplot(gs[row, 1])
        full_axes.append(ax)
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        data_start = max(0.0, float(np.nanmin(tau)))
        k = SITE_ORDER.index(s)

        # Explicitly mark intervals with no experiment.  Theory remains a
        # forward prediction there, but the background prevents it from being
        # mistaken for a theory-experiment comparison.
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
            s=9,
            facecolors="none",
            edgecolors=SITE_COLOR[s],
            linewidths=0.6,
            alpha=0.75,
            label="Experiment",
        )
        ax.plot(
            B.raw_theory["t"],
            np.rad2deg(B.raw_theory["eta"][k]),
            ls="--",
            lw=1.0,
            color=RAW_MODEL_COLOR,
            label=r"Independent $\lambda_m=1$",
        )
        ax.plot(
            B.eff_theory["t"],
            np.rad2deg(B.eff_theory["eta"][k]),
            lw=1.65,
            color=THEORY_COLOR,
            label=rf"Theory ($\lambda_m={LAMBDA_FROM_N3:.3f}$)",
        )
        ax.axhline(0, color="0.75", lw=0.5)
        ax.set_xlim(0, MAIN_TMAX)
        label_y = 0.955 if s == 1 else 0.90
        ax.text(
            0.985,
            label_y,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color=SITE_COLOR[s],
            fontweight="bold",
        )
        if row == 2:
            ax.set_ylabel(r"$\eta_i$ (deg)")
        if row < 4:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$t-t_r$ (s)")
        clean_ax(ax)

        # Early-response panel.  If a site's experiment starts after this
        # entire window (M1), make that fact visually explicit.
        if data_start >= EARLY_TMAX - 1e-9:
            ae.set_facecolor("#E6E6E6")
        elif data_start > 1e-9:
            ae.axvspan(
                0.0,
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
                s=8,
                facecolors="none",
                edgecolors=SITE_COLOR[s],
                linewidths=0.55,
                alpha=0.72,
            )
        ae.plot(
            B.raw_theory["t"],
            np.rad2deg(B.raw_theory["eta"][k]),
            ls="--",
            lw=0.9,
            color=RAW_MODEL_COLOR,
        )
        ae.plot(
            B.eff_theory["t"],
            np.rad2deg(B.eff_theory["eta"][k]),
            lw=1.4,
            color=THEORY_COLOR,
        )
        ae.axhline(0, color="0.75", lw=0.45)
        ae.set_xlim(0, EARLY_TMAX)
        ae.set_ylim(ax.get_ylim())
        if row < 4:
            ae.set_xticklabels([])
        else:
            ae.set_xlabel(r"$t-t_r$ (s)")
        clean_ax(ae)

    panel(full_axes[0], "(a)")
    fig.text(0.835, 0.974, "Early response", ha="center", va="top", fontsize=8.2)
    h, l = full_axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="upper center", bbox_to_anchor=(0.48, 0.995), ncol=3, frameon=False
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.958, bottom=0.065)
    save_fig(fig, MAIN_DIR, "chain_five_time_prediction")


def fig03_modal_consistency(B):
    """Main-text frequencies and modal time evolution.

    The MAC matrix is kept in FigS05.  Modal traces are independently
    normalized within each mode and vertically offset only for readability;
    their vertical positions are therefore not absolute modal amplitudes.
    """
    fig = plt.figure(figsize=(7.25, 5.75))
    gs = GridSpec(
        2, 2, figure=fig, height_ratios=[0.82, 1.18], hspace=0.43, wspace=0.30
    )

    # (a) Five modal frequencies.
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(1, 6)
    fe = B.modal_fit["freq_theory_order"]
    lo, hi = [], []
    for j in range(5):
        e = B.mac_assignment[j]
        col = f"f{e + 1}_Hz"
        if len(B.modal_boot):
            lo.append(np.percentile(B.modal_boot[col], 2.5))
            hi.append(np.percentile(B.modal_boot[col], 97.5))
        else:
            lo.append(np.nan)
            hi.append(np.nan)
    lo, hi = np.asarray(lo), np.asarray(hi)
    ax.errorbar(
        x - 0.08,
        fe,
        yerr=np.vstack([fe - lo, hi - fe]),
        fmt="o",
        mfc="white",
        mec="#8C2F39",
        ecolor="#8C2F39",
        capsize=2.2,
        ms=4.6,
        label="Experiment",
    )
    ax.scatter(
        x + 0.08, B.eff_freq, marker="D", s=27, color=THEORY_COLOR, label="Theory"
    )
    ax.scatter(
        x + 0.08,
        B.raw_freq,
        marker="x",
        s=30,
        color=RAW_MODEL_COLOR,
        label="Independent theory",
    )
    for i in range(5):
        er = 100 * (B.eff_freq[i] - fe[i]) / fe[i]
        ax.text(
            x[i],
            max(B.eff_freq[i], fe[i]) + 0.035,
            f"{er:+.1f}%",
            ha="center",
            fontsize=6.5,
        )
    ax.set_xticks(x, [f"Mode {i}" for i in range(1, 6)])
    ax.set_ylabel("Frequency (Hz)")
    clean_ax(ax, True)
    panel(ax, "(a)")
    ax.legend(frameon=False, fontsize=6.6, ncol=3, loc="upper left")

    # Five-channel common-window modal coordinates.
    t, Q, Qd, Qt, Qdt, audit = modal_coordinates(
        B.data, B.tr, B.eff_eq, B.eff_modes, B.eff_theory, tmax=8.0
    )
    groups = [(0, 1), (2, 3, 4)]
    labels = ["(b)", "(c)"]
    modal_axes = []
    for col, grp in enumerate(groups):
        ax = fig.add_subplot(gs[1, col])
        modal_axes.append(ax)
        offsets = np.arange(len(grp))[::-1] * 2.35
        for kk, n in enumerate(grp):
            sc = max(np.max(np.abs(Q[n])), np.max(np.abs(Qt[n])), 1e-12)
            off = offsets[kk]
            # Thin zero reference for each vertically offset modal trace.
            ax.axhline(off, color="0.82", lw=0.45, zorder=0)
            ax.scatter(
                t[::2],
                Q[n, ::2] / sc + off,
                s=7,
                facecolors="none",
                edgecolors=MODE_COLORS[n],
                linewidths=0.50,
                alpha=0.70,
            )
            ax.plot(t, Qt[n] / sc + off, color=MODE_COLORS[n], lw=1.30)
            ax.text(
                t.min() + 0.03,
                off + 0.76,
                rf"$Q_{n + 1}$",
                color=MODE_COLORS[n],
                fontweight="bold",
            )
        ax.set_yticks([])
        ax.set_xlim(t.min(), min(8.0, t.max()))
        ax.set_xlabel(r"$t-t_r$ (s)")
        if col == 0:
            ax.set_ylabel("Normalized modal coordinate\n(vertical offset)")
        clean_ax(ax)
        panel(ax, labels[col])

    # One graphical grammar for both lower panels.
    modal_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=4.0,
            markerfacecolor="none",
            markeredgecolor="0.45",
            markeredgewidth=0.7,
            label="Experiment",
        ),
        Line2D([0], [0], color=THEORY_COLOR, lw=1.35, label="Theory"),
    ]
    fig.legend(
        handles=modal_handles,
        loc="center",
        bbox_to_anchor=(0.73, 0.535),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handlelength=2.0,
    )

    fig.subplots_adjust(left=0.085, right=0.985, top=0.965, bottom=0.095)
    save_fig(fig, MAIN_DIR, "chain_five_modal_consistency")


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
    fig = plt.figure(figsize=(7.25, 7.45))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[1.0, 0.026], hspace=0.10, wspace=0.08)
    axes = [fig.add_subplot(gs[r, 0]) for r in range(5)]
    cax = fig.add_subplot(gs[:, 1])
    im = None

    for row, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        m = (tau >= max(0.0, float(tau.min()))) & (tau <= TF_TMAX)
        tt = tau[m]
        yy = d.eta_sg_deg.to_numpy(float)[m]
        ax = axes[row]
        ax.set_facecolor("#D9D9D9")
        if len(tt) < 32:
            continue

        fs = 1.0 / np.median(np.diff(tt))
        C = morlet_cwt(yy, fs, WAVELET_FREQS)
        P = np.abs(C) ** 2
        # Each site is normalized independently.  This preserves within-site
        # time-frequency structure and deliberately does not encode absolute
        # power comparisons between different magnets.
        P /= max(float(np.quantile(P, 0.995)), 1e-15)
        P = np.clip(P, 0.0, 1.0)

        fcoi = morlet_coi_frequency(tt)
        valid = WAVELET_FREQS[:, None] >= fcoi[None, :]
        p_valid = np.ma.array(P, mask=~valid)
        im = ax.pcolormesh(
            tt, WAVELET_FREQS, p_valid, shading="auto", cmap="magma", vmin=0, vmax=1
        )

        # COI boundary and explicit low-frequency unreliable region.
        coi_clip = np.clip(fcoi, WAVELET_FREQS.min(), WAVELET_FREQS.max())
        ax.plot(tt, coi_clip, color="white", lw=0.55, alpha=0.72, ls=(0, (2, 2)))
        ax.fill_between(
            tt,
            WAVELET_FREQS.min(),
            coi_clip,
            facecolor="#D9D9D9",
            alpha=0.95,
            hatch="/",
            edgecolor="white",
            linewidth=0.0,
            zorder=5,
        )

        for f in B.eff_freq:
            ax.axhline(f, color="white", ls=(0, (3, 3)), lw=0.42, alpha=0.38)
        ax.set_xlim(0, TF_TMAX)
        ax.set_ylim(WAVELET_FREQS.min(), WAVELET_FREQS.max())
        ax.set_ylabel("Frequency (Hz)")
        ax.text(
            0.89,
            0.91,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=8.0,
            fontweight="bold",
            zorder=20,
        )
        panel(ax, f"({chr(97 + row)})", x=-0.085, y=1.015)
        if row < 4:
            ax.tick_params(labelbottom=False)

    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Per-site normalized wavelet power")
    cb.ax.tick_params(labelsize=6.9)
    fig.subplots_adjust(left=0.105, right=0.94, top=0.975, bottom=0.07)
    save_fig(fig, MAIN_DIR, "chain_five_wavelet_time_frequency")


def fig05_spatiotemporal(B):
    t = np.linspace(0, MAIN_TMAX, 420)
    E = np.full((5, len(t)), np.nan)
    missing_intervals = {}
    for k, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        start = max(0.0, float(np.nanmin(tau)))
        end = min(MAIN_TMAX, float(np.nanmax(tau)))
        valid = (t >= start) & (t <= end)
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
    vmax = np.nanpercentile(np.abs(np.r_[E[np.isfinite(E)], T.ravel()]), 98)
    rmax = np.nanpercentile(np.abs(R[np.isfinite(R)]), 98)

    fig = plt.figure(figsize=(7.55, 3.35))
    gs = GridSpec(
        2, 3, figure=fig, height_ratios=[1.0, 0.055], hspace=0.42, wspace=0.08
    )
    axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    cax_state = fig.add_subplot(gs[1, 0:2])
    cax_res = fig.add_subplot(gs[1, 2])
    cm = mpl.colormaps["RdBu_r"].copy()
    cm.set_bad("#D9D9D9")

    dt = t[1] - t[0]
    t_edges = np.r_[max(0.0, t[0] - 0.5 * dt), 0.5 * (t[:-1] + t[1:]), t[-1] + 0.5 * dt]
    site_edges = np.arange(6, dtype=float)
    ims = []
    for j, (ax, Z, title, vm) in enumerate(
        zip(
            axes,
            [E, T, R],
            ["Experiment", "Theory", "Experiment - theory"],
            [vmax, vmax, rmax],
        )
    ):
        im = ax.pcolormesh(
            t_edges, site_edges, Z, shading="flat", cmap=cm, vmin=-vm, vmax=vm
        )
        ims.append(im)
        ax.set_xlim(0, MAIN_TMAX)
        ax.set_ylim(5, 0)
        ax.set_yticks(np.arange(5) + 0.5)
        ax.set_yticklabels([str(s) for s in PLOT_ORDER])
        ax.set_title(title, pad=5)
        ax.set_xlabel(r"$t-t_r$ (s)")
        panel(ax, f"({chr(97 + j)})", x=-0.12 if j == 0 else -0.09, y=1.035)
        if j > 0:
            ax.tick_params(labelleft=False)

        # Hatch genuinely missing experimental support in Experiment and
        # residual panels.  The theory panel remains a continuous prediction.
        if j in (0, 2):
            for row, s in enumerate(PLOT_ORDER):
                start, end = missing_intervals[s]
                if start > 1e-9:
                    ax.add_patch(
                        Rectangle(
                            (0.0, row),
                            min(start, MAIN_TMAX),
                            1.0,
                            facecolor="#D9D9D9",
                            alpha=0.82,
                            hatch="//",
                            edgecolor="white",
                            linewidth=0.0,
                            zorder=6,
                        )
                    )
                if end < MAIN_TMAX - 1e-9:
                    ax.add_patch(
                        Rectangle(
                            (end, row),
                            MAIN_TMAX - end,
                            1.0,
                            facecolor="#D9D9D9",
                            alpha=0.82,
                            hatch="//",
                            edgecolor="white",
                            linewidth=0.0,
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
    save_fig(fig, MAIN_DIR, "chain_five_spatiotemporal_triptych")


def fig06_energy_transport(B):
    """Experimental local energy and pair-current transport with theory overlay.

    Panel (a): site-resolved excess energy E_i(t), symmetric half-pair partition.
    Panel (b): nearest-neighbour components J_{i->i+1}(t).
    Panel (c): net left-to-right cut flux Phi_k(t), including every long-range
               pair that crosses each cut.
    """
    E = B.exp_transport
    T = B.theory_transport
    te = E["t"]
    tt = T["t"]

    # Use mJ / mW for readable publication axes.
    EJ = 1e3
    PW = 1e3

    fig, axes = plt.subplots(3, 1, figsize=(7.35, 7.15), sharex=False)

    # (a) Local excess energies.
    ax = axes[0]
    for k, s in enumerate(SITE_ORDER):
        ax.plot(
            te,
            EJ * E["E_site_J"][k],
            color=SITE_COLOR[s],
            lw=1.55,
            label=rf"$E_{s}^{{\rm exp}}$",
        )
        ax.plot(
            tt, EJ * T["E_site_J"][k], color=SITE_COLOR[s], lw=0.95, ls="--", alpha=0.72
        )
    ax.axhline(0, color="0.72", lw=0.55)
    ax.set_ylabel(r"Local excess energy $E_i$ (mJ)")
    ax.set_xlim(0, ENERGY_TMAX)
    clean_ax(ax, grid=True)
    panel(ax, "(a)")
    # Site colors carry identity; line-style legend states data source.
    site_handles = [
        Line2D([0], [0], color=SITE_COLOR[s], lw=1.6, label=f"Site {s}")
        for s in SITE_ORDER
    ]
    source_handles = [
        Line2D([0], [0], color="0.2", lw=1.55, ls="-", label="Experiment"),
        Line2D([0], [0], color="0.2", lw=0.95, ls="--", label="Theory"),
    ]
    leg1 = ax.legend(
        handles=site_handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=6.3,
        handlelength=1.7,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=source_handles,
        frameon=False,
        ncol=2,
        loc="upper right",
        fontsize=6.3,
        handlelength=2.2,
    )

    # (b) Nearest-neighbour pair-current components.
    ax = axes[1]
    nn_pairs = [(1, 2), (2, 3), (3, 4), (4, 5)]
    cut_colors = ["#3D5A80", "#2A7F62", "#B07A25", "#9B3D4A"]
    for c, pair in zip(cut_colors, nn_pairs):
        ax.plot(
            te,
            PW * E["J_pair_W"][pair],
            color=c,
            lw=1.45,
            label=rf"$J_{{{pair[0]}\to {pair[1]}}}$",
        )
        ax.plot(tt, PW * T["J_pair_W"][pair], color=c, lw=0.9, ls="--", alpha=0.72)
    ax.axhline(0, color="0.55", lw=0.6)
    ax.set_ylabel(r"Pair current $J_{i\to j}$ (mW)")
    ax.set_xlim(0, ENERGY_TMAX)
    clean_ax(ax, grid=True)
    panel(ax, "(b)")
    ax.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=6.5,
    )

    # (c) Net current through chain cuts; this includes non-nearest pairs.
    ax = axes[2]
    for cut, c in zip(range(1, 5), cut_colors):
        ax.plot(
            te,
            PW * E["cut_flux_W"][cut - 1],
            color=c,
            lw=1.45,
            label=rf"$\Phi_{{{cut}|{cut + 1}}}$",
        )
        ax.plot(tt, PW * T["cut_flux_W"][cut - 1], color=c, lw=0.9, ls="--", alpha=0.72)
    ax.axhline(0, color="0.55", lw=0.6)
    ax.set_xlabel(r"$t-t_r$ (s)")
    ax.set_ylabel("Net cut flux (mW)")
    ax.set_xlim(0, ENERGY_TMAX)
    clean_ax(ax, grid=True)
    panel(ax, "(c)")
    ax.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=6.5,
    )

    # Mark the experimentally unavailable early interval caused by the
    # five-channel-common-window requirement.
    exp_start = float(te[0])
    if exp_start > 1e-9:
        for ax in axes:
            ax.axvspan(
                0.0,
                min(exp_start, ENERGY_TMAX),
                facecolor="#E6E6E6",
                alpha=0.58,
                zorder=-10,
            )

    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.075, hspace=0.34)
    save_fig(fig, MAIN_DIR, "chain_five_energy_transport_experiment")


# 12. SUPPLEMENTARY FIGURES


def fig_s01_phase_portraits(B):
    fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.6))
    for ax, s in zip(axes, PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        t0 = max(0.0, float(np.nanmin(tau)))
        m = (tau >= t0) & (tau <= PHASE_TMAX)

        eta = np.zeros((5, np.sum(m)))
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
            linewidths=0.55,
            alpha=0.78,
            label="Experiment",
        )

        # Plot theory only over the interval with experimental support for that
        # site.  This prevents M1's unobserved early prediction from appearing
        # as if it had experimental phase-space support.
        th = B.eff_theory
        mm = (th["t"] >= t0) & (th["t"] <= PHASE_TMAX)
        ax.plot(
            np.rad2deg(th["xi"][k, mm]),
            np.rad2deg(th["omega"][k, mm]),
            color=THEORY_COLOR,
            lw=0.85,
            alpha=0.88,
            label="Theory",
        )
        ax.set_title(f"Magnet {s}")
        ax.set_xlabel(r"$\xi_i$ (deg)")
        clean_ax(ax)

    axes[0].set_ylabel(r"$\dot\theta_i$ (deg s$^{-1}$)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.79, bottom=0.2, wspace=0.28)
    save_fig(fig, SUPP_DIR, "chain_five_phase_portraits")


def fig_s02_modal_coordinates(B):
    t, Q, Qd, Qt, Qdt, audit = modal_coordinates(
        B.data, B.tr, B.eff_eq, B.eff_modes, B.eff_theory, tmax=12.0
    )
    fig, axes = plt.subplots(5, 1, figsize=(7.0, 7.0), sharex=True)
    for n, ax in enumerate(axes):
        sc = max(np.max(np.abs(Q[n])), np.max(np.abs(Qt[n])), 1e-12)
        ax.scatter(
            t[::2],
            Q[n, ::2] / sc,
            s=8,
            facecolors="none",
            edgecolors=MODE_COLORS[n],
            linewidths=0.5,
            alpha=0.65,
            label="Experiment",
        )
        ax.plot(t, Qt[n] / sc, color=MODE_COLORS[n], lw=1.35, label="Theory")
        ax.set_ylabel(rf"$Q_{n + 1}/Q_{{ref}}$")
        clean_ax(ax)
    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    axes[0].legend(frameon=False, ncol=2)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.97, bottom=0.07, hspace=0.12)
    save_fig(fig, SUPP_DIR, "chain_five_modal_coordinates")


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
            for n in range(5)
        ]
    )
    frac = E2 / np.maximum(np.sum(E2, axis=0), 1e-30)
    te, E, D = nonlinear_energy(B.eff_theory, B.eff_model, B.eff_eq, 8.0)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.15), sharex=False)
    axes[0].stackplot(
        t,
        *frac,
        colors=MODE_COLORS,
        alpha=0.82,
        labels=[f"Mode {i}" for i in range(1, 6)],
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Quadratic modal fraction")
    axes[0].set_xlabel(r"$t-t_r$ (s)")
    axes[0].legend(
        frameon=False,
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=6.2,
        borderaxespad=0,
    )
    clean_ax(axes[0])
    panel(axes[0], "(a)")

    E0 = max(abs(E[0]), 1e-30)
    axes[1].plot(te, E / E0, label="mechanical energy", lw=1.4)
    axes[1].plot(te, D / E0, label="cumulative dissipation", lw=1.4)
    axes[1].plot(te, (E + D) / E0, label=r"$(E+D)/E_0$", lw=1.2, color="black")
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
    save_fig(fig, SUPP_DIR, "chain_five_nonlinear_energy_balance")


def fig_s04_stft(B):
    fig = plt.figure(figsize=(7.20, 7.10))
    gs = GridSpec(5, 2, figure=fig, width_ratios=[1.0, 0.026], hspace=0.10, wspace=0.08)
    axes = [fig.add_subplot(gs[r, 0]) for r in range(5)]
    cax = fig.add_subplot(gs[:, 1])
    im = None

    for row, s in enumerate(PLOT_ORDER):
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        m = (tau >= max(0.0, float(tau.min()))) & (tau <= TF_TMAX)
        tt = tau[m]
        y = d.eta_sg_deg.to_numpy(float)[m]
        ax = axes[row]
        ax.set_facecolor("#D9D9D9")
        if len(tt) < 16:
            continue

        fs = 1.0 / np.median(np.diff(tt))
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
        mm = (f >= 0.7) & (f <= 2.7)
        P = np.abs(Z[mm]) ** 2
        P /= max(float(np.quantile(P, 0.995)), 1e-15)
        P = np.clip(P, 0, 1)
        im = ax.pcolormesh(
            tt[0] + ts, f[mm], P, shading="auto", cmap="magma", vmin=0, vmax=1
        )
        for fr in B.eff_freq:
            ax.axhline(fr, color="white", ls=(0, (3, 3)), lw=0.42, alpha=0.36)
        ax.text(
            0.89,
            0.91,
            f"Magnet {s}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=8.0,
            fontweight="bold",
            zorder=20,
        )
        ax.set_ylabel("Frequency (Hz)")
        ax.set_xlim(0, TF_TMAX)
        ax.set_ylim(0.7, 2.7)
        panel(ax, f"({chr(97 + row)})", x=-0.085, y=1.015)
        if row < 4:
            ax.tick_params(labelbottom=False)

    axes[-1].set_xlabel(r"$t-t_r$ (s)")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Per-site normalized STFT power")
    cb.ax.tick_params(labelsize=6.9)
    fig.subplots_adjust(left=0.105, right=0.94, top=0.975, bottom=0.07)
    save_fig(fig, SUPP_DIR, "chain_five_stft")


def fig_s05_quality_bootstrap(B):
    """supplementary modal identity, Tracker derivative quality and bootstrap audit."""
    fig = plt.figure(figsize=(9.15, 3.25))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 1.35], wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(
        B.mac.T, vmin=0, vmax=1, cmap="Greys", origin="upper", aspect="equal"
    )
    for j in range(5):
        for i in range(5):
            v = B.mac[i, j]
            ax.text(
                i,
                j,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=5.7,
                color="white" if v > 0.55 else "black",
            )
    ax.set_xticks(range(5), [f"E{i}" for i in range(1, 6)])
    ax.set_yticks(range(5), [f"T{i}" for i in range(1, 6)])
    ax.set_xlabel("Experimental mode")
    ax.set_ylabel("Theory mode")
    panel(ax, "(a)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("MAC")

    # Panel (b): two stacked axes instead of a twin-y axis, eliminating label collisions.
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.12)
    q = B.quality.sort_values("site")
    xb = np.arange(5)
    axb1 = fig.add_subplot(sub[0, 0])
    corr_vals = q.omega_tracker_vs_sg_r.to_numpy(float)
    axb1.bar(xb, corr_vals, width=0.58, color="#4C78A8", alpha=0.90)
    axb1.set_ylim(0.96, 1.003)
    axb1.set_ylabel("Correlation", labelpad=5)
    for xx, vv in zip(xb, corr_vals):
        axb1.text(
            xx,
            min(vv + 0.00055, 1.0022),
            f"{vv:.3f}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            color="0.25",
        )
    axb1.set_xticks(xb)
    axb1.tick_params(labelbottom=False)
    clean_ax(axb1, grid=True)
    panel(axb1, "(b)", x=-0.16, y=1.04)

    axb2 = fig.add_subplot(sub[1, 0])
    axb2.bar(xb, q.omega_tracker_vs_sg_rmse_deg_s, width=0.58, color=".58", alpha=0.78)
    axb2.set_ylabel(r"RMSE (deg s$^{-1}$)", labelpad=5)
    axb2.set_xticks(xb, [f"M{i}" for i in range(1, 6)])
    clean_ax(axb2, grid=True)

    ax = fig.add_subplot(gs[0, 2])
    if len(B.modal_boot):
        for j in range(5):
            e = B.mac_assignment[j]
            vals = B.modal_boot[f"f{e + 1}_Hz"].to_numpy(float)
            parts = ax.violinplot(
                vals, positions=[j + 1], widths=0.62, showextrema=False
            )
            for body in parts["bodies"]:
                body.set_alpha(0.30)
                body.set_facecolor(MODE_COLORS[j])
                body.set_edgecolor(MODE_COLORS[j])
            ax.scatter(
                j + 1,
                B.modal_fit["freq_theory_order"][j],
                s=28,
                facecolor="white",
                edgecolor=MODE_COLORS[j],
                linewidth=1.1,
                zorder=3,
                label="Experiment" if j == 0 else None,
            )
            ax.scatter(
                j + 1,
                B.eff_freq[j],
                marker="D",
                s=24,
                color=THEORY_COLOR,
                zorder=3,
                label="Theory" if j == 0 else None,
            )
    ax.set_xticks(range(1, 6), [f"Mode {i}" for i in range(1, 6)])
    ax.set_ylabel("Frequency (Hz)")
    clean_ax(ax, True)
    panel(ax, "(c)")
    ax.legend(frameon=False, fontsize=5.9, loc="upper left", ncol=1)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.94, bottom=0.18)
    save_fig(fig, SUPP_DIR, "chain_five_modal_mac_quality_bootstrap")


def fig_s06_parity_residual(B):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    allx = []
    ally = []
    for s in SITE_ORDER:
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        m = (tau >= 0) & (tau <= MAIN_TMAX) & (~d.invalid_tracker.to_numpy(bool))
        te = tau[m]
        ye = d.eta_raw_deg.to_numpy(float)[m]
        yt = theory_eta_deg(B.eff_theory, s, te)
        ax.scatter(
            ye[::2],
            yt[::2],
            s=8,
            facecolors="none",
            edgecolors=SITE_COLOR[s],
            linewidths=0.5,
            alpha=0.6,
            label=f"M{s}",
        )
        allx.extend(ye)
        ally.extend(yt)
    lim = max(np.max(np.abs(allx)), np.max(np.abs(ally))) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="black", lw=0.8, ls="--")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"Experiment $\eta$ (deg)")
    ax.set_ylabel(r"Theory $\eta$ (deg)")
    ax.legend(frameon=False, ncol=3, fontsize=5.8, loc="upper left")
    clean_ax(ax)
    panel(ax, "(a)")
    ax = axes[1]
    for s in PLOT_ORDER:
        d = B.data[s]
        tau = d.t.to_numpy(float) - B.tr
        m = (tau >= 0) & (tau <= MAIN_TMAX) & (~d.invalid_tracker.to_numpy(bool))
        te = tau[m]
        ye = d.eta_raw_deg.to_numpy(float)[m]
        yt = theory_eta_deg(B.eff_theory, s, te)
        ax.plot(te, ye - yt, color=SITE_COLOR[s], lw=1.0, label=f"M{s}")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel(r"$t-t_r$ (s)")
    ax.set_ylabel("Experiment - theory (deg)")
    ax.legend(frameon=False, ncol=3, fontsize=5.8, loc="upper center")
    clean_ax(ax)
    panel(ax, "(b)")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.95, bottom=0.18, wspace=0.32)
    save_fig(fig, SUPP_DIR, "chain_five_parity_residual")


def fig_s07_all_pair_energy_currents(B):
    """Pair-current structure on the experimental common window.

    Publication-layout version:
    - experiment and theory use the same colour scale;
    - the colourbar has its own manually positioned axis on the far right;
    - panel labels, titles, y labels and colourbar never share the same layout area.
    """
    E = B.exp_transport
    T = B.theory_transport
    pairs = list(E["J_pair_W"].keys())
    labels = [rf"${i}\to{j}$" for i, j in pairs]

    # Genuine five-channel experimental common grid.
    te = np.asarray(E["t"], float)
    Je = np.vstack([E["J_pair_W"][p] for p in pairs]) * 1e3  # mW
    Jt = np.vstack([np.interp(te, T["t"], T["J_pair_W"][p]) for p in pairs]) * 1e3

    # One robust symmetric colour scale for both panels.
    vals = np.r_[np.abs(Je).ravel(), np.abs(Jt).ravel()]
    vals = vals[np.isfinite(vals)]
    vmax = max(float(np.percentile(vals, 98.0)), 1e-12)

    # Manual layout: reserve the entire right side for the colourbar.
    # This is intentionally not handled by fig.colorbar(..., ax=axes),
    # because automatic shrinking can overlap the right panel and label.

    fig = plt.figure(figsize=(8.25, 3.55))
    gs = GridSpec(
        1,
        2,
        figure=fig,
        left=0.105,
        right=0.865,
        bottom=0.185,
        top=0.875,
        wspace=0.125,
    )
    ax_exp = fig.add_subplot(gs[0, 0])
    ax_th = fig.add_subplot(gs[0, 1], sharey=ax_exp)

    # Dedicated colourbar axis placed well to the right of panel (b).
    cax = fig.add_axes([0.905, 0.205, 0.020, 0.630])

    extent = [float(te[0]), float(te[-1]), len(pairs) - 0.5, -0.5]
    im = ax_exp.imshow(
        Je,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
    )
    ax_th.imshow(
        Jt,
        aspect="auto",
        interpolation="nearest",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
    )

    # Titles are centered over their own panels only.
    ax_exp.set_title("Experiment", pad=8.0)
    ax_th.set_title("Theory", pad=8.0)

    # Left panel carries the pair labels; the right panel suppresses duplicates.
    ypos = np.arange(len(pairs))
    ax_exp.set_yticks(ypos)
    ax_exp.set_yticklabels(labels)
    ax_exp.set_ylabel(r"Pair current $J_{i\to j}$", labelpad=8)
    ax_th.set_yticks(ypos)
    ax_th.tick_params(axis="y", labelleft=False)

    for ax in (ax_exp, ax_th):
        ax.set_xlabel(r"$t-t_r$ (s)", labelpad=5)
        ax.set_xlim(float(te[0]), float(te[-1]))
        ax.tick_params(direction="out", length=3.2, width=0.72, pad=3)
        for spine in ax.spines.values():
            spine.set_linewidth(0.82)

    # Panel labels remain outside plotting regions but inside the figure canvas.
    panel(ax_exp, "(a)", x=-0.145, y=1.040)
    panel(ax_th, "(b)", x=-0.105, y=1.040)

    # Dedicated colourbar: enough horizontal gap for ticks and vertical label.
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$J_{i\to j}$ (mW)", rotation=90, labelpad=13)
    cb.ax.tick_params(labelsize=6.9, direction="out", length=3.0, width=0.68, pad=3)
    cb.outline.set_linewidth(0.82)

    # Do not call tight_layout/constrained_layout here: the explicit positions
    # above are the publication layout and prevent overlap deterministically.
    save_fig(fig, SUPP_DIR, "chain_five_pair_energy_currents")


# 13. SUMMARY / REPORT


def save_summary(B):
    # Experimental mode parity audit under spatial reflection.
    C = B.modal_fit["complex_modes"]
    parity = []
    for n in range(5):
        v = C[:, n]
        rv = v[::-1]
        parity.append(float(np.real(np.vdot(v, rv)) / np.vdot(v, v).real))
    write_table(
        pd.DataFrame(
            {
                "spectral_mode": np.arange(1, 6),
                "frequency_Hz": B.modal_fit["freq"],
                "reflection_parity": parity,
            }
        ),
        "chain_five_experimental_mode_parity.csv",
    )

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
        "chain_five_release_state.csv",
    )

    with open(CSV_DIR / "chain_five_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"release_time_s = {B.tr:.9f}\n")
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
        f.write(f"joint_modal_fit_RMS_deg = {B.modal_fit['rms_deg']:.6f}\n")
        f.write(
            f"modal_common_window_s = [{B.modal_t.min():.6f}, {B.modal_t.max():.6f}] relative to release\n"
        )
        f.write(f"bootstrap_successes = {len(B.modal_boot)}/{BOOTSTRAP_N}\n")
        f.write(
            "release_initial_condition_rule: missing site 1 -> constrained static equilibrium dV/dtheta_1=0 with measured sites 2--5 fixed; no backward interpolation.\n"
        )
        f.write(
            "trajectory comparison: absolute experimental time; no temporal alignment and no amplitude rescaling.\n"
        )
        f.write(
            f"experimental_energy_common_window_s = [{B.exp_transport['t'][0]:.6f}, {B.exp_transport['t'][-1]:.6f}]\n"
        )
        f.write(
            f"experimental_system_continuity_RMS_W = {np.sqrt(np.mean(B.exp_transport['system_residual_W'] ** 2)):.9e}\n"
        )
        f.write(
            f"theory_system_continuity_RMS_W = {np.sqrt(np.mean(B.theory_transport['system_residual_W'] ** 2)):.9e}\n"
        )
        f.write(
            f"theory_max_energy_closure_J = {np.max(np.abs(B.theory_transport['energy_closure_J'])):.9e}\n"
        )


def print_summary(B):
    print("\n" + "=" * 96)
    print("N=5, a=60 mm | v6 energy-transport cross-chain finite-cylinder validation")
    print("=" * 96)
    print(f"Core: {CORE_PATH}")
    print(f"Release time t_r = {B.tr:.6f} s")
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
    print(f"Joint five-mode fit RMS = {B.modal_fit['rms_deg']:.4f} deg")
    print(f"Bootstrap successes = {len(B.modal_boot)}/{BOOTSTRAP_N}")
    print(
        "Effective-model release state eta0 [deg] =",
        np.round(np.rad2deg(B.eff_theory["eta0"]), 4),
    )
    print("Release-state sources =", B.eff_theory["release_source"])
    print("\nData quality:")
    print(
        B.quality[
            [
                "site",
                "t_min_s",
                "t_max_s",
                "fs_Hz",
                "invalid_points",
                "tail_equilibrium_deg",
                "omega_tracker_vs_sg_r",
                "omega_tracker_vs_sg_rmse_deg_s",
            ]
        ].to_string(index=False)
    )
    print("\nFirst-major-turn table:")
    print(B.turns.to_string(index=False))
    print("\nWaveform metrics:")
    print(B.metrics.to_string(index=False))
    print("\nExperimental energy transport:")
    print(
        f"- five-channel common window = [{B.exp_transport['t'][0]:.4f}, {B.exp_transport['t'][-1]:.4f}] s after release"
    )
    print(
        f"- system continuity residual RMS = {np.sqrt(np.mean(B.exp_transport['system_residual_W'] ** 2)):.3e} W"
    )
    print(
        f"- transferred-theory continuity residual RMS = {np.sqrt(np.mean(B.theory_transport['system_residual_W'] ** 2)):.3e} W"
    )
    print("- J_i->j > 0 denotes energy transfer from site i to site j.")
    print("- cut flux Phi_k sums every long-range pair crossing cut k|k+1.")


# 14. MAIN


def main():
    set_style()
    print("=" * 96)
    print("N=5, a=60 mm | v7 energy-transport low-error figure system")
    print("=" * 96)

    print(
        "lambda_m is transferred unchanged from N=3; N=5 is a cross-chain validation."
    )
    if QUICK:
        print(
            "WARNING: QUICK mode uses a deliberately coarse 9x9 finite-cylinder lookup for layout/smoke testing only; do not interpret QUICK-mode theory frequencies, MAC or trajectories physically."
        )
    B = run_analysis()
    print("\nGenerating main-text figures ...")
    fig01_time_comparison(B)
    fig03_modal_consistency(B)
    fig04_wavelet(B)
    fig05_spatiotemporal(B)
    fig06_energy_transport(B)
    print("Generating supplementary figures ...")
    fig_s01_phase_portraits(B)
    fig_s02_modal_coordinates(B)
    fig_s03_energy(B)
    fig_s04_stft(B)
    fig_s05_quality_bootstrap(B)
    fig_s06_parity_residual(B)
    fig_s07_all_pair_energy_currents(B)
    save_summary(B)
    print_summary(B)
    print(f"\nSaved to: {OUT_ROOT}")


if __name__ == "__main__":
    main()
