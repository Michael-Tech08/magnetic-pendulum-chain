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

from project_config import project_path

from project_config import PROJECT_ROOT, PAPER_DATA_DIR, FIGURES_DIR

import importlib.util
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.colors import Normalize, TwoSlopeNorm

from scipy.integrate import solve_ivp, cumulative_trapezoid
from scipy.signal import stft, fftconvolve
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment

# 0. PROJECT / USER CONFIGURATION

ROOT = PAPER_DATA_DIR
CODE_DIR = ROOT / "代码"

SCRIPT_DIR = Path(__file__).resolve().parent


def backend_paths():
    return (
        PROJECT_ROOT / "src/backends/chain_three.py",
        PROJECT_ROOT / "src/backends/cylinder_chain.py",
    )


OUT_ROOT = FIGURES_DIR / "chain_three"
MAIN_DIR = OUT_ROOT / "main"
SUPP_DIR = OUT_ROOT / "supplementary"
CSV_DIR = OUT_ROOT / "tables"
MC_DIR = OUT_ROOT / "uncertainty"
for _d in (MAIN_DIR, SUPP_DIR, CSV_DIR, MC_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _ensure_output_dirs():
    """Create the output directories."""
    for _d in (OUT_ROOT, MAIN_DIR, SUPP_DIR, CSV_DIR, MC_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    return True


def write_csv(df, path, **kwargs):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # pandas 3.x compatibility: keep every option keyword-only.
    df.to_csv(path_or_buf=path, **kwargs)


def write_npz(path, **arrays):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


# Experiment is confirmed: physical order left -> right = 3, 4, 5; magnet 5
# is pulled OUTWARD and released from rest.
SITE_ORDER = [3, 4, 5]
PLOT_ORDER = [5, 4, 3]
RELEASE_SITE = 5

# Geometry confirmed by the experiment description.
A_NOMINAL = 0.060  # m, pivot spacing
L_NOMINAL = 0.200  # m, pivot -> bob-housing centre
BOB_DIAMETER = 0.035  # m, magnet + housing assembly diameter
MAGNET_DIAMETER = 0.025  # m, internal permanent magnet diameter
MAGNET_THICKNESS = 0.003  # m

# Ruler reading model.  1 mm is an assumption based on a common mm ruler.
# Change this if the actual smallest division was different.
RULER_SMALLEST_DIVISION_MM = 1.0
A_HALF_WIDTH_MM = 0.5 * RULER_SMALLEST_DIVISION_MM
L_HALF_WIDTH_MM = 0.5 * RULER_SMALLEST_DIVISION_MM

# Conditional 95% magnetization intervals from the existing finite-cylinder fit.
M_KA_M = {3: 447.55695008680703, 4: 434.15606221953186, 5: 451.23229439120524}
M_U95_KA_M = {3: 8.251334657163293, 4: 20.668208323279465, 5: 19.476752864002346}
M_SIGMA_KA_M = {k: M_U95_KA_M[k] / 1.959963984540054 for k in M_U95_KA_M}

LAMBDA_NOMINAL_EXPECTED = 0.473305
LAMBDA_CI95 = (0.467260, 0.479810)
LAMBDA_SIGMA = (LAMBDA_CI95[1] - LAMBDA_CI95[0]) / (2 * 1.959963984540054)
# lambda_m is reidentified for each sample. It is a derived
# calibration parameter.  Every MC realization re-identifies lambda_m from
# modes 2 and 3 after drawing the independent magnetic parameters and the
# experimental modal-frequency bootstrap realization.
RECALIBRATE_LAMBDA_PER_MC = True
INCLUDE_LAMBDA_STAT_UNCERTAINTY = False

# Release-state processing uncertainty.  This is intentionally small and is NOT
# chosen by minimising waveform error.  The default 0.10 deg is comparable to
# the Tracker angular readout scale / SG-window release-state sensitivity.
RELEASE_ETA_SIGMA_DEG = 0.10
RELEASE_XI_SIGMA_DEG = RELEASE_ETA_SIGMA_DEG  # backward-compatible alias

# Conditional Monte Carlo.  240 is a good publication default with the cached
# finite-cylinder lookup.  Set environment CHAIN_THREE_QUICK=1 for testing.
QUICK = os.environ.get("CHAIN_THREE_QUICK", "0") == "1"
MC_N = 4 if QUICK else 240
MC_SEED = 20260829
MC_TMAX = 2.40
MC_DT = 0.010
MC_SAVE_SAMPLES = False

# Building +/-a and +/-l exact finite-cylinder lookups is expensive only once;
RUN_GEOMETRY_SENSITIVITY = not QUICK

# Time windows / display.
MAIN_TMAX = 2.40
INSET_TMAX = 0.75
TF_TMAX = 12.0
PHASE_TMAX = 2.40
MODAL_TMAX = 4.0
STFT_TMAX = 12.0
STFT_NPERSEG = 128
STFT_OVERLAP_FRACTION = 0.88
WAVELET_W0 = 6.0
WAVELET_COI_EFOLD = np.sqrt(2.0)
SCATTER_EVERY = 2
SAVE_PNG_DPI = 160 if QUICK else 600

# Prediction-band quantiles.
Q95 = (0.025, 0.975)
Q68 = (0.16, 0.84)

# Plot colors.
SITE_COLOR = {5: "#A8333A", 4: "#C9882B", 3: "#2B638F"}
SITE_LIGHT = {5: "#E2A3A7", 4: "#E8C786", 3: "#92B7D4"}
THEORY_COLOR = "#151515"
RAW_MODEL_COLOR = "#A7A7A7"
BAND95_COLOR = "#77859C"
BAND68_COLOR = "#4F657F"
RESIDUAL_CMAP = "RdBu_r"
FIELD_CMAP = "coolwarm"
WAVELET_CMAP = "magma"
ENERGY_COLORS = ["#294A73", "#B8702A", "#8D3A43"]


def load_backend():
    backend_path, embedded_core_path = backend_paths()

    parent = str(backend_path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    module_name = "chain_three_backend"
    spec = importlib.util.spec_from_file_location(module_name, backend_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import analysis backend: {backend_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    return mod, backend_path, embedded_core_path


B, BACKEND_PATH, EMBEDDED_CORE_PATH = load_backend()
if QUICK:
    B.BOOTSTRAP_N = min(int(getattr(B, "BOOTSTRAP_N", 160)), 6)

# Plot settings.


def set_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 8.4,
            "axes.labelsize": 9.2,
            "axes.titlesize": 9.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.linewidth": 0.78,
            "lines.linewidth": 1.35,
            "xtick.major.width": 0.68,
            "ytick.major.width": 0.68,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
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
    ax.tick_params(direction="out")
    if grid:
        ax.grid(True, axis="y", lw=0.45, alpha=0.16, zorder=0)


def panel(ax, label, x=-0.105, y=1.035):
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
    """Robust figure writer for long Windows runs.

    Re-creates the target directory immediately before EACH write and retries
    once if the directory is externally removed between the PDF and PNG save.
    """
    folder = Path(folder)
    pdf_path = folder / f"{stem}.pdf"
    png_path = folder / f"{stem}.png"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        export_figure(fig, pdf_path)
        folder.mkdir(parents=True, exist_ok=True)
        export_figure(fig, png_path, dpi=SAVE_PNG_DPI)
    except FileNotFoundError:
        folder.mkdir(parents=True, exist_ok=True)
        export_figure(fig, pdf_path)
        folder.mkdir(parents=True, exist_ok=True)
        export_figure(fig, png_path, dpi=SAVE_PNG_DPI)
    finally:
        plt.close(fig)


def gradient_line(ax, x, y, c, cmap="viridis", lw=1.6, alpha=0.95, zorder=3):
    pts = np.column_stack([x, y])
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    norm = Normalize(np.nanmin(c), np.nanmax(c))
    lc = LineCollection(
        seg, cmap=cmap, norm=norm, linewidth=lw, alpha=alpha, zorder=zorder
    )
    lc.set_array(np.asarray(c[:-1]))
    ax.add_collection(lc)
    ax.autoscale_view()
    return lc


# 2B. EXPERIMENTAL OBSERVATION COORDINATE

# Tracker polar angles are measured about the FIXED pivot of magnet 4.
# Therefore the raw polar angle of sites 3 and 5 is not the pendulum generalized
# coordinate theta_i.  The rigorous comparison is performed in observation
# space after subtracting each trace's robust late-time equilibrium value:
#
#     eta_i(t) = alpha_i(t) - median_tail(alpha_i).
#
# The nonlinear theory is pushed through the SAME fixed-origin observation map
# before comparison:
#
#     alpha_i^th(theta_i) =
#         atan2(X_i + l sin(theta_i), l cos(theta_i)),
#     eta_i^th = alpha_i^th(theta_i) - alpha_i^th(theta_i^eq),
#
# with X_3=-a, X_4=0, X_5=+a.  A rigid rotation of Tracker's coordinate axes
# adds a constant to alpha and therefore cancels exactly in eta.
#
# No amplitude rescaling is used.


def _site_X(site, a=A_NOMINAL):
    return (int(site) - 4) * float(a)


def observation_angle(theta, site, a=A_NOMINAL, l=L_NOMINAL):
    """Fixed-P4-pivot observation polar angle, measured from vertical-down.

    Any fixed Tracker zero-axis rotation differs only by an additive constant
    and is therefore irrelevant after equilibrium centering.
    """
    theta = np.asarray(theta, dtype=float)
    X = _site_X(site, a)
    return np.arctan2(X + float(l) * np.sin(theta), float(l) * np.cos(theta))


def observation_delta(theta, theta_eq, site, a=A_NOMINAL, l=L_NOMINAL):
    """Equilibrium-centred observed angle eta = alpha(theta)-alpha(theta_eq)."""
    aa = observation_angle(theta, site, a=a, l=l)
    a0 = float(observation_angle(float(theta_eq), site, a=a, l=l))
    d = aa - a0
    # All present trajectories are well within +/-pi, but wrapping makes the
    # mapping robust if a future dataset crosses the branch cut.
    return np.arctan2(np.sin(d), np.cos(d))


def observation_jacobian(theta, site, a=A_NOMINAL, l=L_NOMINAL):
    """Exact d alpha / d theta of the fixed-origin observation map."""
    theta = np.asarray(theta, dtype=float)
    X = _site_X(site, a)
    ll = float(l)
    num = ll * ll + X * ll * np.sin(theta)
    den = X * X + ll * ll + 2.0 * X * ll * np.sin(theta)
    return num / den


def observation_modes(theta_eq, physical_modes, a=A_NOMINAL, l=L_NOMINAL):
    """Linearized theoretical mode shapes in Tracker observation space."""
    Hobs = np.diag(
        [
            float(observation_jacobian(theta_eq[k], site, a=a, l=l))
            for k, site in enumerate(SITE_ORDER)
        ]
    )
    return Hobs @ np.asarray(physical_modes, dtype=float), Hobs


def physical_xi_from_observed_release(theta_eq, eta0, a=A_NOMINAL, l=L_NOMINAL):
    """Exact nonlinear conversion of equilibrium-centred release observation to physical xi."""
    xi, _, _ = physical_state_from_observed_eta(
        theta_eq, eta0, eta_dot=None, a=a, l=l, validate=True
    )
    return np.asarray(xi, dtype=float)


def physical_state_from_observed_eta(
    theta_eq, eta, eta_dot=None, a=A_NOMINAL, l=L_NOMINAL, validate=True
):
    """Exact equilibrium-anchored inverse of the fixed-origin observation map.

    Parameters
    ----------
    theta_eq : (3,) array
        Physical equilibrium angles used as the common local reference.
    eta : (3,N) or (3,) array [rad]
        Equilibrium-centred Tracker observable,
            eta_i = alpha_i - alpha_{i,eq}.
        A fixed Tracker zero-axis rotation cancels in eta.
    eta_dot : same shape as eta, optional [rad/s]
        Time derivative of eta.  When supplied, physical angular velocity is
        recovered exactly from
            eta_dot = (d alpha / d theta) theta_dot.
    a, l : float [m]
        Pivot spacing and pivot-to-bob-centre length.
    validate : bool
        If True, verify monotonicity and forward/inverse closure.

    Returns
    -------
    xi : same shape as eta [rad]
        Physical local pendulum displacement theta-theta_eq.
    omega : same shape as eta [rad/s] or None
        Physical angular velocity.
    audit : dict
        Minimum observation Jacobian and maximum forward/inverse closure error.

    Notes
    -----
    For the fixed magnet-4 pivot observation geometry

        alpha = atan2(X + l sin(theta), l cos(theta)),

    the physical branch has the analytic inverse

        theta = alpha - asin[(X/l) cos(alpha)].

    Because only equilibrium-centred Tracker angles are used, the absolute
    Tracker zero is not required.  The inversion is anchored at the effective
    model equilibrium: alpha = alpha(theta_eq) + eta.  This removes the small-
    amplitude observation-Jacobian approximation used in v6.3 while preserving
    the experimentally measured equilibrium-centred observable.
    """
    theta_eq = np.asarray(theta_eq, dtype=float).reshape(3)
    eta_in = np.asarray(eta, dtype=float)
    squeeze = eta_in.ndim == 1
    if squeeze:
        eta2 = eta_in.reshape(3, 1)
    elif eta_in.ndim == 2 and eta_in.shape[0] == 3:
        eta2 = eta_in
    else:
        raise ValueError(f"eta must have shape (3,) or (3,N), got {eta_in.shape}")

    if eta_dot is not None:
        ed_in = np.asarray(eta_dot, dtype=float)
        if squeeze:
            ed2 = ed_in.reshape(3, 1)
        elif ed_in.shape == eta2.shape:
            ed2 = ed_in
        else:
            raise ValueError(
                f"eta_dot shape {ed_in.shape} is incompatible with eta {eta2.shape}"
            )
    else:
        ed2 = None

    xi = np.empty_like(eta2)
    omega = None if ed2 is None else np.empty_like(eta2)
    min_jac = np.inf
    max_closure = 0.0
    max_arg_excess = 0.0

    for k, site in enumerate(SITE_ORDER):
        X = _site_X(site, a)
        alpha_eq = float(observation_angle(theta_eq[k], site, a=a, l=l))
        alpha = alpha_eq + eta2[k]

        arg_raw = (X / float(l)) * np.cos(alpha)
        max_arg_excess = max(max_arg_excess, float(np.max(np.abs(arg_raw)) - 1.0))
        if np.any(np.abs(arg_raw) > 1.0 + 1e-10):
            raise RuntimeError(
                f"Observation inverse has no real physical branch for site {site}: "
                f"max |(X/l) cos(alpha)|={np.max(np.abs(arg_raw)):.12g}"
            )
        arg = np.clip(arg_raw, -1.0, 1.0)
        th0 = alpha - np.arcsin(arg)

        # Select, sample by sample, the 2*pi-equivalent branch nearest the
        # equilibrium configuration.  In the present experiment this is unique
        # because the complete angular excursion stays far below pi.
        nwrap = np.round((theta_eq[k] - th0) / (2.0 * np.pi))
        th = th0 + 2.0 * np.pi * nwrap
        xi[k] = th - theta_eq[k]

        jac = observation_jacobian(th, site, a=a, l=l)
        min_jac = min(min_jac, float(np.min(jac)))
        if validate and np.any(jac <= 0.0):
            raise RuntimeError(
                f"Non-monotone observation map encountered for site {site}: "
                f"min d(alpha)/d(theta)={np.min(jac):.6g}"
            )
        if ed2 is not None:
            omega[k] = ed2[k] / jac

        if validate:
            eta_back = observation_delta(th, theta_eq[k], site, a=a, l=l)
            resid = np.arctan2(np.sin(eta_back - eta2[k]), np.cos(eta_back - eta2[k]))
            max_closure = max(max_closure, float(np.max(np.abs(resid))))

    audit = {
        "min_observation_jacobian": float(min_jac),
        "max_forward_inverse_closure_rad": float(max_closure),
        "max_forward_inverse_closure_deg": float(np.rad2deg(max_closure)),
        "max_inverse_domain_excess": float(max(0.0, max_arg_excess)),
    }

    if squeeze:
        xi = xi[:, 0]
        if omega is not None:
            omega = omega[:, 0]
    return xi, omega, audit


def _attach_observation_fields(theory, theta_eq, a=A_NOMINAL, l=L_NOMINAL):
    """Attach eta and eta_dot to a physical-theory trajectory dictionary."""
    th = np.asarray(theory["theta"], dtype=float)
    om = np.asarray(theory["omega"], dtype=float)
    eta = np.empty_like(th)
    eta_om = np.empty_like(om)
    for k, site in enumerate(SITE_ORDER):
        eta[k] = observation_delta(th[k], theta_eq[k], site, a=a, l=l)
        eta_om[k] = observation_jacobian(th[k], site, a=a, l=l) * om[k]
    theory["eta"] = eta
    theory["eta_omega"] = eta_om
    theory["observation_a_m"] = float(a)
    theory["observation_l_m"] = float(l)
    return theory


def _simulate_from_centered_observation(
    model, theta_eq, data, tr, tmax, a=A_NOMINAL, l=L_NOMINAL
):
    """Full nonlinear simulation initialized from measured centred observer angle."""
    eta0 = []
    for site in SITE_ORDER:
        d = data[site]
        eta0.append(np.interp(tr, d["t"], d["eta_sg_deg"]))
    eta0 = np.deg2rad(np.asarray(eta0, dtype=float))
    xi0_phys = physical_xi_from_observed_release(theta_eq, eta0, a=a, l=l)

    t_eval = np.linspace(0.0, float(tmax), int(np.ceil(float(tmax) * 500.0)) + 1)
    xi, om = simulate_custom(model, theta_eq, xi0_phys, t_eval, omega0=np.zeros(3))
    theta = np.asarray(theta_eq)[:, None] + xi
    theory = {
        "t": t_eval,
        "theta": theta,
        "xi": xi,
        "omega": om,
        "theta0": theta[:, 0].copy(),
        "xi0": xi0_phys.copy(),
        "om0_used": np.zeros(3),
        "om0_measured": np.full(3, np.nan),
        "eta0_measured": eta0.copy(),
    }
    return _attach_observation_fields(theory, theta_eq, a=a, l=l)


def _theory_observation_proxy(theory):
    """Proxy used by the audited backend's metric/turning routines."""
    q = dict(theory)
    q["xi"] = np.asarray(theory["eta"], dtype=float)
    q["omega"] = np.asarray(theory["eta_omega"], dtype=float)
    return q


# 3. RUN THE SAME RIGOROUS ANALYSIS ONCE


def _complex_mac(exp_complex_modes, theory_modes):
    """Complex MAC, invariant to arbitrary complex modal phase and amplitude."""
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


def _assign_mac(mac):
    """Theory-column -> experimental-row assignment from maximum complex MAC."""
    erow, tcol = linear_sum_assignment(-np.asarray(mac, float))
    assignment = np.full(mac.shape[1], -1, dtype=int)
    for e, th in zip(erow, tcol):
        assignment[th] = e
    assigned = np.array([mac[assignment[j], j] for j in range(mac.shape[1])], float)
    return assignment, assigned


@dataclass
class AnalysisBundle:
    data: dict
    tr: float
    lookup: object
    raw_model: object
    raw_eq: np.ndarray
    raw_freq: np.ndarray
    raw_modes: np.ndarray
    modal_fit: dict
    exp_freq_order: np.ndarray
    lambda_m: float
    cal_model: object
    cal_eq: np.ndarray
    cal_freq: np.ndarray
    cal_modes: np.ndarray
    raw_theory: dict
    cal_theory: dict
    metrics: pd.DataFrame
    turns: pd.DataFrame


def run_analysis() -> AnalysisBundle:
    data, tr = B.prepare_experiment()

    # Explicitly expose the robust tail-centred experimental observable eta.
    # B.prepare_experiment already estimates the final equilibrium by the median
    # of the final tail window; we retain that estimator and only make the
    # observation-space meaning explicit here.
    for site, d in data.items():
        eq = float(d.attrs["theta_eq_exp_deg"])
        d["eta_raw_deg"] = d["theta_raw_deg"] - eq
        d["eta_clean_deg"] = d["theta_clean_deg"] - eq
        d["eta_sg_deg"] = d["theta_sg_deg"] - eq
        d.attrs["alpha_tail_eq_deg"] = eq

    kernel, lookup, raw_model, _, raw_eq, raw_freq, raw_modes, _ = B.build_model()

    # Modal identification is performed in the same observation space as the
    # experiment.  Frequencies are unchanged by this smooth coordinate map, but
    # spatial mode amplitudes are multiplied by the observation Jacobian.
    raw_obs_modes, Hobs_raw = observation_modes(raw_eq, raw_modes)
    modal_fit = B.identify_experimental_modes(data, tr, raw_obs_modes)
    exp_freq_order = B.experimental_freq_in_theory_order(modal_fit)

    cal = B.calibrate_coupling_scale(raw_model, exp_freq_order)
    lambda_m = float(cal["lambda_m"])

    eff_obs_modes, Hobs_eff = observation_modes(cal["theta_eq"], cal["modes"])
    mac_eff = _complex_mac(modal_fit["complex_modes"], eff_obs_modes)
    ass_eff, mac_assigned_eff = _assign_mac(mac_eff)
    modal_fit["mac_independent_observation"] = np.asarray(
        modal_fit["mac"], float
    ).copy()
    modal_fit["mac_assigned_independent_observation"] = np.asarray(
        modal_fit["mac_assigned"], float
    ).copy()
    modal_fit["mac_effective_observation"] = mac_eff
    modal_fit["assignment_effective_theory_to_exp"] = ass_eff
    modal_fit["mac_assigned_effective_observation"] = mac_assigned_eff
    modal_fit["Hobs_raw"] = Hobs_raw
    modal_fit["Hobs_effective"] = Hobs_eff
    modal_fit["effective_observation_modes"] = eff_obs_modes

    raw_theory = _simulate_from_centered_observation(
        raw_model, raw_eq, data, tr, max(MAIN_TMAX, 3.0), a=A_NOMINAL, l=L_NOMINAL
    )
    cal_theory = _simulate_from_centered_observation(
        cal["model"],
        cal["theta_eq"],
        data,
        tr,
        max(TF_TMAX, 3.0),
        a=A_NOMINAL,
        l=L_NOMINAL,
    )

    # Reuse the audited metric/event algorithms, but compare experiment and
    # theory in the SAME equilibrium-centred observation coordinate eta.
    raw_proxy = _theory_observation_proxy(raw_theory)
    cal_proxy = _theory_observation_proxy(cal_theory)
    metrics = B.metrics_for_models(
        data, {"independent": raw_proxy, "effective": cal_proxy}, [0.5, 1.0, 1.5, 2.4]
    )
    turns = B.major_turning_times(data, raw_proxy, cal_proxy)

    # Export the actual tail baselines used; these are removed only as additive
    # observation-coordinate offsets, never fitted to the theory trajectory.
    _ensure_output_dirs()
    write_csv(
        pd.DataFrame(
            [
                {
                    "site": site,
                    "tracker_tail_equilibrium_deg": float(
                        data[site].attrs["alpha_tail_eq_deg"]
                    ),
                    "tail_sigma_deg": float(data[site].attrs["tail_sigma_deg"]),
                    "definition": "eta = Tracker polar angle - robust final-tail median",
                }
                for site in SITE_ORDER
            ]
        ),
        CSV_DIR / "chain_three_observation_tail_centres.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return AnalysisBundle(
        data=data,
        tr=tr,
        lookup=lookup,
        raw_model=raw_model,
        raw_eq=np.asarray(raw_eq),
        raw_freq=np.asarray(raw_freq),
        raw_modes=np.asarray(raw_modes),
        modal_fit=modal_fit,
        exp_freq_order=np.asarray(exp_freq_order),
        lambda_m=lambda_m,
        cal_model=cal["model"],
        cal_eq=np.asarray(cal["theta_eq"]),
        cal_freq=np.asarray(cal["freq"]),
        cal_modes=np.asarray(cal["modes"]),
        raw_theory=raw_theory,
        cal_theory=cal_theory,
        metrics=metrics,
        turns=turns,
    )


# 4. SYNCHRONISED EXPERIMENT / MODAL COORDINATES


def synchronized_experiment(bundle: AnalysisBundle, tmax, dt=None):
    if dt is None:
        dt = float(np.median([bundle.data[s].attrs["dt_median"] for s in SITE_ORDER]))
    t = np.arange(0.0, tmax + 0.5 * dt, dt)
    eta = np.empty((3, len(t)))
    eta_dot = np.empty_like(eta)
    raw = np.empty_like(eta)
    for k, site in enumerate(SITE_ORDER):
        d = bundle.data[site]
        tt = bundle.tr + t
        eta[k] = np.interp(tt, d["t"], d["eta_sg_deg"])
        raw[k] = np.interp(tt, d["t"], d["eta_clean_deg"])
        # Tracker omega is the time derivative of the observed polar angle.
        eta_dot[k] = np.interp(tt, d["t"], d["omega_sg_deg_s"])
    return t, eta, eta_dot, raw


def theory_on_grid(theory, t, quantity="xi"):
    """Interpolate theory; 'xi'/'omega' aliases mean observed eta/eta_dot here."""
    if quantity in ("xi", "eta"):
        arr = theory["eta"]
        out = np.vstack([np.interp(t, theory["t"], arr[k]) for k in range(3)])
        return np.rad2deg(out)
    if quantity in ("omega", "eta_omega"):
        arr = theory["eta_omega"]
        out = np.vstack([np.interp(t, theory["t"], arr[k]) for k in range(3)])
        return np.rad2deg(out)
    if quantity == "xi_phys":
        arr = theory["xi"]
        return np.vstack([np.interp(t, theory["t"], arr[k]) for k in range(3)])
    raise ValueError(f"Unknown theory quantity: {quantity}")


def modal_coordinates(bundle: AnalysisBundle, tmax=MODAL_TMAX):
    """Physical modal coordinates after exact nonlinear observation inversion.

    v6.4 removes the v6.3 approximation

        eta ~= H_obs Phi q.

    Instead, at every experimental time sample we perform the exact nonlinear
    equilibrium-anchored observation inversion

        eta_i -> theta_i -> xi_i = theta_i-theta_i^eq,

    then project the physical generalized coordinates onto the mass-normalized
    effective eigenbasis returned by scipy.linalg.eigh(H, J):

        q = Phi^T J xi,        q_dot = Phi^T J theta_dot.

    Since the model uses the same independently calibrated inertia for all three
    pendula, J = I_eff I.  No per-mode or per-site amplitude fit is introduced.
    """
    t, eta_deg, eta_dot_deg, _ = synchronized_experiment(bundle, tmax)
    eta = np.deg2rad(eta_deg)
    eta_dot = np.deg2rad(eta_dot_deg)

    xi_exp, om_exp, audit = physical_state_from_observed_eta(
        bundle.cal_eq, eta, eta_dot=eta_dot, a=A_NOMINAL, l=L_NOMINAL, validate=True
    )

    # Theoretical trajectory is already available in the physical generalized
    # coordinates, so no observation-space inversion is needed for theory.
    xi_th = np.vstack(
        [
            np.interp(t, bundle.cal_theory["t"], bundle.cal_theory["xi"][k])
            for k in range(3)
        ]
    )
    om_th = np.vstack(
        [
            np.interp(t, bundle.cal_theory["t"], bundle.cal_theory["omega"][k])
            for k in range(3)
        ]
    )

    Phi = np.asarray(bundle.cal_modes, dtype=float)
    J = np.eye(3) * float(B.I_EFF)

    # Generalized eigenvectors from eigh(H,J) satisfy Phi.T @ J @ Phi = I.
    gram = Phi.T @ J @ Phi
    gram_err = float(np.max(np.abs(gram - np.eye(3))))
    if gram_err > 1e-7:
        raise RuntimeError(
            f"Effective eigenmodes are not J-orthonormal: max error={gram_err:.3e}"
        )

    q_exp = Phi.T @ J @ xi_exp
    qd_exp = Phi.T @ J @ om_exp
    q_th = Phi.T @ J @ xi_th
    qd_th = Phi.T @ J @ om_th

    audit = dict(audit)
    audit["max_J_orthonormality_error"] = gram_err
    return t, q_exp, qd_exp, q_th, qd_th, xi_exp, om_exp, audit


def remove_stale_figure(stem: str):
    """Delete stale PDF/PNG outputs when a figure is intentionally removed."""
    for folder in (MAIN_DIR, SUPP_DIR):
        for ext in (".pdf", ".png"):
            path = folder / f"{stem}{ext}"
            try:
                path.unlink()
            except FileNotFoundError:
                pass


# 5. CONDITIONAL MONTE CARLO PREDICTION BAND


def simulate_custom(model, theta_eq, xi0, t_grid, omega0=None):
    xi0 = np.asarray(xi0, float)
    if omega0 is None:
        omega0 = np.zeros(3)
    theta0 = np.asarray(theta_eq) + xi0
    lim = np.deg2rad(B.THETA_MAX_DEG)

    def rhs(_, y):
        th = y[:3]
        om = y[3:]
        if np.any(np.abs(th) >= 0.995 * lim):
            raise RuntimeError("MC trajectory left angular lookup domain")
        grad = model.gradient(th)
        acc = -(B.C_ROT * om + grad) / B.I_EFF
        return np.r_[om, acc]

    sol = solve_ivp(
        rhs,
        (float(t_grid[0]), float(t_grid[-1])),
        np.r_[theta0, omega0],
        t_eval=t_grid,
        method="DOP853",
        rtol=5e-9,
        atol=5e-11,
        max_step=0.004,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:3] - np.asarray(theta_eq)[:, None], sol.y[3:]


def build_custom_geometry_model(a, l, M_values, lambda_m):
    # Exact-distance lookup: no interpolation in d.
    kernel = B.CORE.CylinderKernel(
        R=B.R_MAG,
        thickness=B.T_MAG,
        l=float(l),
        n_r=B.QUAD_N_R,
        n_phi=B.QUAD_N_PHI,
    )
    lookup = B.CORE.GeometryLookup(
        kernel,
        d_values=[float(a), 2.0 * float(a)],
        theta_max=np.deg2rad(B.THETA_MAX_DEG),
        theta_n=B.THETA_GRID_N,
    )

    class MechFixed:
        def __init__(self):
            self.l = float(l)
            self.inertia = B.I_EFF
            self.beta = B.BETA
            self.kg = B.K_G

    model = B.CouplingScaledChainModel(
        lookup,
        MechFixed(),
        np.asarray(M_values, float),
        B.EPS_VALUES,
        float(a),
        coupling_scale=float(lambda_m),
    )
    eq_info = model.solve_equilibrium()
    eq = np.asarray(eq_info["theta"], float)
    return model, eq


def _calibrate_model_for_inputs(raw_model, exp_freq_order):
    """Re-identify the single effective coupling scale from modes 2 and 3."""
    cal = B.calibrate_coupling_scale(raw_model, np.asarray(exp_freq_order, float))
    return (
        cal["model"],
        np.asarray(cal["theta_eq"], float),
        float(cal["lambda_m"]),
        np.asarray(cal["freq"], float),
    )


def _raw_model_with_M(bundle: AnalysisBundle, M_values):
    return B.CouplingScaledChainModel(
        bundle.lookup,
        bundle.raw_model.mech,
        np.asarray(M_values, float),
        B.EPS_VALUES,
        bundle.raw_model.a,
        coupling_scale=1.0,
    )


def _bootstrap_frequency_draw_in_theory_order(bundle: AnalysisBundle, rng):
    """Draw one joint modal-frequency bootstrap realization, preserving mode assignment."""
    boot = np.asarray(bundle.modal_fit.get("bootstrap_freq", []), float)
    assignment = np.asarray(
        bundle.modal_fit.get("assignment_theory_to_exp", np.arange(3)), int
    )
    if boot.ndim == 2 and len(boot) >= 5:
        row = boot[rng.integers(0, len(boot))]
        return np.array([row[assignment[j]] for j in range(3)], float)
    # Fallback only if bootstrap samples are unavailable.
    sd = np.asarray(bundle.modal_fit.get("freq_sd", [np.nan] * 3), float)
    base = np.asarray(bundle.exp_freq_order, float)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 0.0)
    return rng.normal(base, sd)


def geometry_sensitivity(bundle: AnalysisBundle, t_grid, eta0):
    """Central-difference geometry sensitivity in equilibrium-centred observation space.

    At every +/- geometry endpoint lambda_m is re-identified from modes 2 and 3.
    The measured release state is held fixed in OBSERVATION space, then mapped
    through the endpoint geometry to the physical pendulum coordinate.
    """
    if not RUN_GEOMETRY_SENSITIVITY:
        z = np.zeros((3, len(t_grid)))
        return z, z, {"enabled": False, "dlam_da_per_m": 0.0, "dlam_dl_per_m": 0.0}

    da = A_HALF_WIDTH_MM * 1e-3
    dl = L_HALF_WIDTH_MM * 1e-3
    Mnom = np.array([M_KA_M[s] for s in SITE_ORDER]) * 1e3
    fexp = np.asarray(bundle.exp_freq_order, float)
    eta0 = np.asarray(eta0, float)

    def endpoint(a, l):
        raw, _ = build_custom_geometry_model(a, l, Mnom, 1.0)
        mdl, eq, lam, _ = _calibrate_model_for_inputs(raw, fexp)
        xi0 = physical_xi_from_observed_release(eq, eta0, a=a, l=l)
        xphys, _ = simulate_custom(mdl, eq, xi0, t_grid)
        th = eq[:, None] + xphys
        eta = np.vstack(
            [
                observation_delta(th[k], eq[k], site, a=a, l=l)
                for k, site in enumerate(SITE_ORDER)
            ]
        )
        return eta, lam

    print(
        "  building +/-a exact-distance geometry audit lookups (observation-space, lambda re-calibrated) ..."
    )
    ea_p, la_p = endpoint(A_NOMINAL + da, L_NOMINAL)
    ea_m, la_m = endpoint(A_NOMINAL - da, L_NOMINAL)
    deta_da = (ea_p - ea_m) / (2 * da)

    print(
        "  building +/-l exact-distance geometry audit lookups (observation-space, lambda re-calibrated) ..."
    )
    el_p, ll_p = endpoint(A_NOMINAL, L_NOMINAL + dl)
    el_m, ll_m = endpoint(A_NOMINAL, L_NOMINAL - dl)
    deta_dl = (el_p - el_m) / (2 * dl)

    meta = {
        "enabled": True,
        "a_half_width_mm": A_HALF_WIDTH_MM,
        "l_half_width_mm": L_HALF_WIDTH_MM,
        "lambda_a_plus": la_p,
        "lambda_a_minus": la_m,
        "lambda_l_plus": ll_p,
        "lambda_l_minus": ll_m,
        "dlam_da_per_m": (la_p - la_m) / (2 * da),
        "dlam_dl_per_m": (ll_p - ll_m) / (2 * dl),
        "meaning": "observation-space central geometry sensitivity conditional on re-identifying lambda from modes 2 and 3",
    }
    return deta_da, deta_dl, meta


def prediction_band(bundle: AnalysisBundle):
    """Conditional post-calibration propagation in the measured observation coordinate eta."""
    rng = np.random.default_rng(MC_SEED)
    t_grid = np.arange(0.0, MC_TMAX + 0.5 * MC_DT, MC_DT)

    eta0_nom = []
    for site in SITE_ORDER:
        d = bundle.data[site]
        eta0_nom.append(np.interp(bundle.tr, d["t"], d["eta_sg_deg"]))
    eta0_nom = np.deg2rad(np.asarray(eta0_nom, dtype=float))

    deta_da, deta_dl, geom_meta = geometry_sensitivity(bundle, t_grid, eta0_nom)

    Mmu = np.array([M_KA_M[s] for s in SITE_ORDER]) * 1e3
    Msig = np.array([M_SIGMA_KA_M[s] for s in SITE_ORDER]) * 1e3

    samples = np.empty((MC_N, 3, len(t_grid)), dtype=np.float32)
    input_rows = []
    failures = 0

    print(
        f"  nonlinear conditional Monte Carlo in equilibrium-centred observation space: N={MC_N}"
    )
    for b in range(MC_N):
        Mdraw = np.maximum(rng.normal(Mmu, Msig), 0.1 * Mmu)
        fexp_draw = _bootstrap_frequency_draw_in_theory_order(bundle, rng)

        da = rng.uniform(-A_HALF_WIDTH_MM, A_HALF_WIDTH_MM) * 1e-3
        dl = rng.uniform(-L_HALF_WIDTH_MM, L_HALF_WIDTH_MM) * 1e-3
        deta0 = np.deg2rad(rng.normal(0.0, RELEASE_ETA_SIGMA_DEG, 3))

        try:
            raw_draw = _raw_model_with_M(bundle, Mdraw)
            model, eq, lam, fcal = _calibrate_model_for_inputs(raw_draw, fexp_draw)

            # Experimental release uncertainty is defined in the same centred
            # observer coordinate that is plotted.
            xi0_phys = physical_xi_from_observed_release(
                eq, eta0_nom + deta0, a=A_NOMINAL, l=L_NOMINAL
            )
            xi_phys, _ = simulate_custom(model, eq, xi0_phys, t_grid)
            th = eq[:, None] + xi_phys
            eta_mc = np.vstack(
                [
                    observation_delta(th[k], eq[k], site, a=A_NOMINAL, l=L_NOMINAL)
                    for k, site in enumerate(SITE_ORDER)
                ]
            )

            # First-order geometry correction; endpoint models were themselves
            # recalibrated and initialized in observation space.
            eta_mc = eta_mc + deta_da * da + deta_dl * dl
            lam_total = (
                lam
                + float(geom_meta.get("dlam_da_per_m", 0.0)) * da
                + float(geom_meta.get("dlam_dl_per_m", 0.0)) * dl
            )
        except Exception as exc:
            failures += 1
            if failures <= 5:
                warnings.warn(f"MC sample {b} failed: {exc}")
            samples[b] = np.nan
            continue

        samples[b] = np.rad2deg(eta_mc).astype(np.float32)
        input_rows.append(
            {
                "sample": b,
                "M3_kA_m": Mdraw[0] / 1e3,
                "M4_kA_m": Mdraw[1] / 1e3,
                "M5_kA_m": Mdraw[2] / 1e3,
                "fexp1_draw_Hz": fexp_draw[0],
                "fexp2_draw_Hz": fexp_draw[1],
                "fexp3_draw_Hz": fexp_draw[2],
                "lambda_m_derived_nominal_geometry": lam,
                "lambda_m_derived_total_geometry": lam_total,
                "fcal1_Hz": fcal[0],
                "fcal2_Hz": fcal[1],
                "fcal3_Hz": fcal[2],
                "delta_a_mm": da * 1e3,
                "delta_l_mm": dl * 1e3,
                "delta_eta3_deg": np.rad2deg(deta0[0]),
                "delta_eta4_deg": np.rad2deg(deta0[1]),
                "delta_eta5_deg": np.rad2deg(deta0[2]),
            }
        )

    good = np.all(np.isfinite(samples), axis=(1, 2))
    samples = samples[good]

    if len(samples) == 0:
        raise RuntimeError(f"No Monte Carlo trajectory was computed ({MC_N} attempts).")
    inputs_df = pd.DataFrame(input_rows).reset_index(drop=True)

    q = {
        "lo95": np.quantile(samples, Q95[0], axis=0),
        "lo68": np.quantile(samples, Q68[0], axis=0),
        "median": np.quantile(samples, 0.5, axis=0),
        "hi68": np.quantile(samples, Q68[1], axis=0),
        "hi95": np.quantile(samples, Q95[1], axis=0),
    }

    rows = []
    for k, site in enumerate(SITE_ORDER):
        for j, tt in enumerate(t_grid):
            rows.append(
                {
                    "site": site,
                    "t_after_release_s": tt,
                    "q025_eta_deg": q["lo95"][k, j],
                    "q16_eta_deg": q["lo68"][k, j],
                    "q50_eta_deg": q["median"][k, j],
                    "q84_eta_deg": q["hi68"][k, j],
                    "q975_eta_deg": q["hi95"][k, j],
                }
            )
    _ensure_output_dirs()
    write_csv(
        pd.DataFrame(rows),
        MC_DIR / "chain_three_observation_space_parameter_band.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_csv(
        inputs_df,
        MC_DIR / "chain_three_mc_inputs_and_derived_lambda.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if MC_SAVE_SAMPLES:
        write_npz(
            MC_DIR / "chain_three_mc_observation_trajectory_samples.npz",
            t=t_grid,
            samples_eta_deg=samples,
        )

    return t_grid, q, samples, inputs_df, geom_meta


# 6. MORLET CWT WITHOUT EXTERNAL WAVELET DEPENDENCY


def morlet_cwt(y, fs, freqs, w0=WAVELET_W0):
    """Complex Morlet CWT using the standard Fourier-factor scale mapping."""
    y = np.asarray(y, float)
    y = y - np.nanmean(y)
    dt = 1.0 / float(fs)
    # Torrence-Compo Morlet Fourier factor: period = factor * scale.
    fourier_factor = 4.0 * np.pi / (w0 + np.sqrt(2.0 + w0 * w0))
    scales = 1.0 / (np.asarray(freqs, float) * fourier_factor)
    out = np.empty((len(scales), len(y)), dtype=complex)
    # Reflection padding suppresses artificial step discontinuities at the edge.
    pad_n = min(
        len(y) - 1, max(8, int(np.ceil(WAVELET_COI_EFOLD * np.max(scales) / dt)) + 4)
    )
    yp = np.pad(y, pad_n, mode="reflect")
    for j, s in enumerate(scales):
        half = max(4, int(np.ceil(4.5 * s / dt)))
        tau = np.arange(-half, half + 1) * dt
        psi = (
            (np.pi ** (-0.25))
            * np.exp(1j * w0 * tau / s)
            * np.exp(-0.5 * (tau / s) ** 2)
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
    fourier_factor = 4.0 * np.pi / (w0 + np.sqrt(2.0 + w0 * w0))
    # edge_dist = efold * scale at the COI boundary.
    return efold / (fourier_factor * edge_dist)


# 7. MAIN-TEXT FIGURES


def fig01_time_prediction_band(bundle, band_t, band_q):
    """Main time-domain comparison with a dedicated early-response column.

    VISUAL-ONLY revision: no physics/data/calibration logic is changed.
    The former overlay insets are replaced by a true 3x2 GridSpec so no
    trajectory, band, annotation, or legend can be hidden by an inset axis.
    """
    fig = plt.figure(figsize=(7.10, 6.25))
    gs = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[3.55, 1.25],
        hspace=0.12,
        wspace=0.16,
    )
    main_axes, early_axes = [], []

    for row, site in enumerate(PLOT_ORDER):
        ax = fig.add_subplot(gs[row, 0], sharex=main_axes[0] if main_axes else None)
        ex = fig.add_subplot(
            gs[row, 1], sharex=early_axes[0] if early_axes else None, sharey=ax
        )
        main_axes.append(ax)
        early_axes.append(ex)

        k = SITE_ORDER.index(site)
        d = bundle.data[site]
        mask = (
            (d["t"] >= bundle.tr)
            & (d["t"] <= bundle.tr + MAIN_TMAX)
            & (~d["invalid_tracker"])
        )
        te = d.loc[mask, "t"].to_numpy() - bundle.tr
        ye = d.loc[mask, "eta_clean_deg"].to_numpy()

        # Full-time panel.
        ax.fill_between(
            band_t,
            band_q["lo95"][k],
            band_q["hi95"][k],
            color=BAND95_COLOR,
            alpha=0.13,
            lw=0,
            zorder=0,
        )
        ax.fill_between(
            band_t,
            band_q["lo68"][k],
            band_q["hi68"][k],
            color=BAND68_COLOR,
            alpha=0.22,
            lw=0,
            zorder=1,
        )
        ax.plot(
            bundle.raw_theory["t"],
            np.rad2deg(bundle.raw_theory["eta"][k]),
            color=RAW_MODEL_COLOR,
            lw=1.00,
            ls=(0, (3.0, 2.4)),
            zorder=2,
            label="Independent cylinder" if row == 0 else None,
        )
        ax.plot(
            bundle.cal_theory["t"],
            np.rad2deg(bundle.cal_theory["eta"][k]),
            color=THEORY_COLOR,
            lw=1.65,
            zorder=4,
            label="Effective finite-cylinder theory" if row == 0 else None,
        )
        ax.scatter(
            te[::SCATTER_EVERY],
            ye[::SCATTER_EVERY],
            s=13,
            facecolors="none",
            edgecolors=SITE_COLOR[site],
            linewidths=0.72,
            alpha=0.82,
            zorder=5,
            label="Experiment" if row == 0 else None,
        )
        ax.axhline(0, color="#777777", lw=0.52, alpha=0.40, zorder=0)
        ax.set_ylabel(r"$\eta_{%d}$ (deg)" % site)
        label_y = 0.955 if site == 3 else 0.90
        ax.text(
            0.985,
            label_y,
            f"Magnet {site}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.1,
            color=SITE_COLOR[site],
            fontweight="bold",
        )
        clean_ax(ax)
        panel(ax, f"({chr(97 + row)})", x=-0.105, y=1.035)
        ax.set_xlim(0, MAIN_TMAX)

        # Dedicated early-response panel (no overlay, no hidden data).
        im = band_t <= INSET_TMAX
        ex.fill_between(
            band_t[im],
            band_q["lo95"][k, im],
            band_q["hi95"][k, im],
            color=BAND95_COLOR,
            alpha=0.13,
            lw=0,
            zorder=0,
        )
        ex.fill_between(
            band_t[im],
            band_q["lo68"][k, im],
            band_q["hi68"][k, im],
            color=BAND68_COLOR,
            alpha=0.22,
            lw=0,
            zorder=1,
        )
        rm = bundle.raw_theory["t"] <= INSET_TMAX
        ex.plot(
            bundle.raw_theory["t"][rm],
            np.rad2deg(bundle.raw_theory["eta"][k, rm]),
            color=RAW_MODEL_COLOR,
            lw=0.90,
            ls=(0, (3.0, 2.4)),
            zorder=2,
        )
        tm = bundle.cal_theory["t"] <= INSET_TMAX
        ex.plot(
            bundle.cal_theory["t"][tm],
            np.rad2deg(bundle.cal_theory["eta"][k, tm]),
            color=THEORY_COLOR,
            lw=1.40,
            zorder=4,
        )
        em = te <= INSET_TMAX
        ex.scatter(
            te[em][::SCATTER_EVERY],
            ye[em][::SCATTER_EVERY],
            s=10,
            facecolors="none",
            edgecolors=SITE_COLOR[site],
            linewidths=0.62,
            alpha=0.86,
            zorder=5,
        )
        ex.axhline(0, color="#777777", lw=0.48, alpha=0.34, zorder=0)
        ex.set_xlim(-0.005, INSET_TMAX + 0.015)
        ex.tick_params(labelleft=False)
        clean_ax(ex)
        if row == 0:
            ex.set_title("Early response", fontsize=8.0, pad=4.0)

    # Only the bottom row carries x labels; upper labels are suppressed.
    for ax in main_axes[:-1] + early_axes[:-1]:
        ax.tick_params(labelbottom=False)
    main_axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    early_axes[-1].set_xlabel(r"$t-t_r$ (s)")

    # Reorder legend by visual importance. Two-row figure legend, outside data.
    handles, labels = main_axes[0].get_legend_handles_labels()
    hmap = {lab: h for h, lab in zip(handles, labels)}
    order = ["Experiment", "Effective finite-cylinder theory", "Independent cylinder"]
    fig.legend(
        [hmap[o] for o in order if o in hmap],
        [o for o in order if o in hmap],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        columnspacing=1.10,
        handlelength=2.0,
        handletextpad=0.55,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(top=0.895, left=0.095, right=0.987, bottom=0.075)
    save_fig(fig, MAIN_DIR, "chain_three_time_prediction_band")


def fig02_waterfall(bundle):
    tmax = MAIN_TMAX
    fig, ax = plt.subplots(figsize=(7.10, 4.12))
    offset_step = 24.0
    ybase = {5: 2 * offset_step, 4: offset_step, 3: 0.0}

    turn_pts = []
    for site in PLOT_ORDER:
        k = SITE_ORDER.index(site)
        d = bundle.data[site]
        m = (
            (d["t"] >= bundle.tr)
            & (d["t"] <= bundle.tr + tmax)
            & (~d["invalid_tracker"])
        )
        te = d.loc[m, "t"].to_numpy() - bundle.tr
        ye = d.loc[m, "eta_clean_deg"].to_numpy() + ybase[site]
        ax.scatter(
            te[::SCATTER_EVERY],
            ye[::SCATTER_EVERY],
            s=12,
            facecolors="none",
            edgecolors=SITE_COLOR[site],
            linewidths=0.70,
            alpha=0.78,
            zorder=4,
        )
        th = np.rad2deg(bundle.cal_theory["eta"][k]) + ybase[site]
        ax.plot(bundle.cal_theory["t"], th, color=THEORY_COLOR, lw=1.65, zorder=3)
        ax.axhline(ybase[site], color="#B8B8B8", lw=0.48, alpha=0.42)
        ax.text(
            0.018,
            ybase[site] + 3.0,
            f"M{site}",
            ha="left",
            va="bottom",
            color=SITE_COLOR[site],
            fontweight="bold",
            fontsize=8.4,
        )

        row = bundle.turns[bundle.turns.site == site]
        if len(row):
            tt = float(row.first_turn_exp_s.iloc[0])
            yy = np.interp(tt, te, ye)
            ax.scatter(
                [tt],
                [yy],
                s=38,
                marker="o",
                facecolor="white",
                edgecolor=SITE_COLOR[site],
                lw=1.20,
                zorder=7,
            )
            ax.plot(
                [tt, tt],
                [ybase[site] - 8, yy],
                color=SITE_COLOR[site],
                lw=0.60,
                ls=(0, (2, 2)),
                alpha=0.52,
                zorder=2,
            )
            turn_pts.append((tt, yy, site))

    # Thin event connector with labels placed on opposite sides of the two
    # segments.  No explanatory arrow is used, eliminating annotation overlap.
    if len(turn_pts) == 3:
        turn_pts = sorted(turn_pts, key=lambda z: PLOT_ORDER.index(z[2]))
        xs = [p[0] for p in turn_pts]
        ys = [p[1] for p in turn_pts]
        ax.plot(xs, ys, color="#666666", lw=0.72, alpha=0.64, zorder=2)
        offsets = [(0.025, 3.8), (0.020, -4.8)]
        for idx, (p0, p1) in enumerate(zip(turn_pts[:-1], turn_pts[1:])):
            dt_ms = (p1[0] - p0[0]) * 1e3
            xm, ym = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            dx, dy = offsets[idx]
            ax.text(
                xm + dx,
                ym + dy,
                rf"$\Delta t_{{\rm FMT}}={dt_ms:.0f}$ ms",
                fontsize=7.0,
                ha="left",
                va="center",
                color="#333333",
                rotation=-7 if idx == 0 else -5,
            )

    ax.set_xlim(-0.02, tmax)
    ax.set_ylim(-17, 67)
    ax.set_yticks([])
    ax.set_xlabel(r"Time after release, $t-t_r$ (s)")
    ax.set_ylabel("Vertically offset response", labelpad=8)
    clean_ax(ax)
    panel(ax, "(a)", x=-0.065, y=1.02)

    # Legend completely outside the plotting region.
    ax.plot([], [], color=THEORY_COLOR, lw=1.65, label="effective theory")
    ax.scatter(
        [], [], s=14, facecolors="none", edgecolors="#555555", label="experiment"
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        frameon=False,
        ncol=2,
        borderaxespad=0.0,
        columnspacing=1.5,
    )
    fig.subplots_adjust(left=0.09, right=0.985, top=0.90, bottom=0.13)
    save_fig(fig, MAIN_DIR, "chain_three_waterfall_propagation")


def fig03_modal_consistency(bundle):
    fig = plt.figure(figsize=(7.10, 4.95))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.0, 1.0],
        height_ratios=[0.82, 1.18],
        hspace=0.44,
        wspace=0.35,
    )

    # (a) modal frequencies, now spanning the full top row after removing panel (b).
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(1, 4)
    fexp = np.asarray(bundle.exp_freq_order, float)
    assignment = np.asarray(bundle.modal_fit["assignment_theory_to_exp"], int)
    lo_sorted = np.asarray(bundle.modal_fit["freq_ci_low"], float)
    hi_sorted = np.asarray(bundle.modal_fit["freq_ci_high"], float)
    lo = np.array([lo_sorted[assignment[j]] for j in range(3)])
    hi = np.array([hi_sorted[assignment[j]] for j in range(3)])
    ax.errorbar(
        x - 0.09,
        fexp,
        yerr=np.vstack([fexp - lo, hi - fexp]),
        fmt="o",
        ms=5.0,
        mfc="white",
        mec="#8C2F39",
        ecolor="#8C2F39",
        elinewidth=1.0,
        capsize=2.5,
        label="experiment",
    )
    ax.scatter(
        x + 0.09,
        bundle.cal_freq,
        marker="D",
        s=31,
        facecolor=THEORY_COLOR,
        edgecolor=THEORY_COLOR,
        label="effective theory",
        zorder=4,
    )
    ax.scatter(
        x + 0.09,
        bundle.raw_freq,
        marker="x",
        s=34,
        color=RAW_MODEL_COLOR,
        linewidths=1.25,
        label="independent theory",
        zorder=3,
    )
    for i in range(3):
        err = 100 * (bundle.cal_freq[i] - fexp[i]) / fexp[i]
        ax.text(
            x[i],
            max(bundle.cal_freq[i], fexp[i]) + 0.052,
            f"{err:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.0,
        )
    ax.set_xticks(x, ["Mode 1", "Mode 2", "Mode 3"])
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(1.15, 2.35)
    clean_ax(ax, grid=True)
    panel(ax, "(a)")
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=3,
        borderaxespad=0.15,
        handletextpad=0.5,
        columnspacing=1.2,
        labelspacing=0.35,
    )

    # (c,d) modal-coordinate comparisons; panel (b) is intentionally removed.
    t, qe, _, qt, _, _, _, _ = modal_coordinates(bundle, tmax=3.0)
    fig03_mode_colors = {0: ENERGY_COLORS[0], 1: "#2B6CB0", 2: "#C53030"}
    panel_labels = ["(c)", "(d)"]
    for col, modes_to_plot in enumerate([(0,), (1, 2)]):
        ax = fig.add_subplot(gs[1, col])
        for n in modes_to_plot:
            c = fig03_mode_colors[n]
            scale = max(np.nanmax(np.abs(qe[n])), np.nanmax(np.abs(qt[n])), 1e-12)
            ax.scatter(
                t[::2],
                (qe[n] / scale)[::2],
                s=9,
                facecolors="none",
                edgecolors=c,
                linewidths=0.66,
                alpha=0.82,
                label=rf"$Q_{n + 1}^{{exp}}$",
            )
            ax.plot(t, qt[n] / scale, color=c, lw=1.60, label=rf"$Q_{n + 1}^{{th}}$")
        ax.axhline(0, color="#888888", lw=0.5, alpha=0.45)
        ax.set_xlim(0, 3.0)
        ax.set_ylim(-1.12, 1.12)
        ax.set_xlabel(r"$t-t_r$ (s)")
        if col == 0:
            ax.set_ylabel("Normalized modal coordinate")
        clean_ax(ax)
        panel(ax, panel_labels[col])
        ax.legend(
            frameon=False,
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            borderaxespad=0.0,
            columnspacing=0.9,
            handletextpad=0.45,
            fontsize=6.7,
        )

    fig.subplots_adjust(left=0.095, right=0.975, top=0.955, bottom=0.105)
    save_fig(fig, MAIN_DIR, "chain_three_modal_consistency")


def fig04_wavelet(bundle):
    fig, axes = plt.subplots(
        3, 1, figsize=(7.10, 6.00), sharex=True, gridspec_kw={"hspace": 0.14}
    )
    freqs = np.linspace(0.75, 2.55, 48 if QUICK else 128)
    prepared = []
    for site in PLOT_ORDER:
        d = bundle.data[site]
        dt = d.attrs["dt_median"]
        fs = 1 / dt
        t = np.arange(0, TF_TMAX, dt)
        y = np.interp(bundle.tr + t, d["t"], d["eta_sg_deg"])
        c = morlet_cwt(y, fs, freqs)
        p = np.abs(c) ** 2
        p /= max(np.quantile(p, 0.995), 1e-15)
        prepared.append((t, p))

    im = None
    for row, site in enumerate(PLOT_ORDER):
        ax = axes[row]
        t, p = prepared[row]
        im = ax.pcolormesh(
            t, freqs, p, shading="auto", cmap=WAVELET_CMAP, vmin=0, vmax=1, alpha=0.28
        )
        fcoi = morlet_coi_frequency(t)
        valid = freqs[:, None] >= fcoi[None, :]
        p_valid = np.ma.array(p, mask=~valid)
        ax.pcolormesh(
            t, freqs, p_valid, shading="auto", cmap=WAVELET_CMAP, vmin=0, vmax=1
        )
        coi_clip = np.clip(fcoi, freqs.min(), freqs.max())
        ax.plot(t, coi_clip, color="white", lw=0.58, alpha=0.62, ls=(0, (2, 2)))
        ax.fill_between(
            t,
            freqs.min(),
            coi_clip,
            facecolor="white",
            alpha=0.045,
            hatch="/",
            edgecolor="white",
            linewidth=0.0,
            zorder=5,
        )
        for fn in bundle.cal_freq:
            ax.axhline(fn, color="white", lw=0.58, ls=(0, (3, 3)), alpha=0.68)
        ax.set_ylim(0.75, 2.55)
        ax.set_ylabel("Frequency (Hz)")
        label_y = 0.935 if site == 3 else 0.90
        ax.text(
            0.985,
            label_y,
            f"Magnet {site}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=8.1,
            fontweight="bold",
        )
        panel(ax, f"({chr(97 + row)})", x=-0.09, y=1.03)
    axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    cax = fig.add_axes([0.905, 0.17, 0.014, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Normalized wavelet power", fontsize=8.0)
    cb.ax.tick_params(labelsize=6.8)
    fig.subplots_adjust(left=0.10, right=0.885, top=0.97, bottom=0.08)
    save_fig(fig, MAIN_DIR, "chain_three_wavelet_time_frequency")


def fig05_spatiotemporal(bundle):
    t, xi_exp, _, _ = synchronized_experiment(bundle, MAIN_TMAX)
    xi_th = theory_on_grid(bundle.cal_theory, t, "xi")
    res = xi_exp - xi_th
    vmax = max(np.quantile(np.abs(xi_exp), 0.985), np.quantile(np.abs(xi_th), 0.985))
    rmax = np.quantile(np.abs(res), 0.985)

    fig, axes = plt.subplots(
        1, 3, figsize=(7.10, 3.15), sharey=True, gridspec_kw={"wspace": 0.16}
    )
    ims = []
    for j, (arr, title) in enumerate(
        [(xi_exp, "Experiment"), (xi_th, "Effective theory")]
    ):
        im = axes[j].imshow(
            arr,
            aspect="auto",
            origin="lower",
            extent=[t[0], t[-1], 2.5, 5.5],
            cmap=FIELD_CMAP,
            norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax),
            interpolation="nearest",
        )
        axes[j].set_title(title, pad=4, fontsize=8.8)
        ims.append(im)
        panel(axes[j], f"({chr(97 + j)})", x=-0.13)
    imr = axes[2].imshow(
        res,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], 2.5, 5.5],
        cmap=RESIDUAL_CMAP,
        norm=TwoSlopeNorm(vcenter=0, vmin=-rmax, vmax=rmax),
        interpolation="nearest",
    )
    axes[2].set_title("Experiment - theory", pad=4, fontsize=8.8)
    panel(axes[2], "(c)", x=-0.13)
    for ax in axes:
        ax.set_yticks([3, 4, 5])
        ax.tick_params(axis="x", pad=2)
    axes[0].set_ylabel("Magnet site")

    # One common x label prevents three labels from colliding with colorbars.
    fig.supxlabel(r"$t-t_r$ (s)", y=0.185, fontsize=9.0)
    c1 = fig.add_axes([0.17, 0.060, 0.46, 0.022])
    cb1 = fig.colorbar(ims[0], cax=c1, orientation="horizontal")
    cb1.set_label(r"$\eta$ (deg)", fontsize=7.3, labelpad=2)
    cb1.ax.tick_params(labelsize=6.4, pad=1)
    c2 = fig.add_axes([0.72, 0.060, 0.20, 0.022])
    cb2 = fig.colorbar(imr, cax=c2, orientation="horizontal")
    cb2.set_label("residual (deg)", fontsize=7.3, labelpad=2)
    cb2.ax.tick_params(labelsize=6.4, pad=1)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.89, bottom=0.285)
    save_fig(fig, MAIN_DIR, "chain_three_spatiotemporal_triptych")


def fig_s01_phase_portraits(bundle):
    """True local pendulum phase portraits after exact observation inversion."""
    t, eta_deg, eta_dot_deg, _ = synchronized_experiment(bundle, PHASE_TMAX)
    eta = np.deg2rad(eta_deg)
    eta_dot = np.deg2rad(eta_dot_deg)
    xi_exp, om_exp, audit = physical_state_from_observed_eta(
        bundle.cal_eq, eta, eta_dot=eta_dot, a=A_NOMINAL, l=L_NOMINAL, validate=True
    )
    xi_th = np.vstack(
        [
            np.interp(t, bundle.cal_theory["t"], bundle.cal_theory["xi"][k])
            for k in range(3)
        ]
    )
    om_th = np.vstack(
        [
            np.interp(t, bundle.cal_theory["t"], bundle.cal_theory["omega"][k])
            for k in range(3)
        ]
    )
    xi_exp_deg = np.rad2deg(xi_exp)
    om_exp_deg = np.rad2deg(om_exp)
    xi_th_deg = np.rad2deg(xi_th)
    om_th_deg = np.rad2deg(om_th)

    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.85), gridspec_kw={"wspace": 0.30})
    mappable = None
    for j, site in enumerate(PLOT_ORDER):
        k = SITE_ORDER.index(site)
        ax = axes[j]
        mappable = gradient_line(
            ax, xi_th_deg[k], om_th_deg[k], t, cmap="viridis", lw=1.8, zorder=3
        )
        edge_rgba = mpl.colormaps["viridis"](Normalize(t.min(), t.max())(t[::2]))
        edge_rgba[:, 3] = 0.78
        ax.scatter(
            xi_exp_deg[k, ::2],
            om_exp_deg[k, ::2],
            s=10,
            facecolors="none",
            edgecolors=edge_rgba,
            linewidths=0.55,
            zorder=4,
        )
        ax.scatter(
            [xi_exp_deg[k, 0]],
            [om_exp_deg[k, 0]],
            marker="o",
            s=30,
            facecolor="white",
            edgecolor="#111111",
            lw=0.9,
            zorder=5,
        )
        ax.set_xlabel(rf"$\xi_{{{site}}}$ (deg)")
        if j == 0:
            ax.set_ylabel(r"$\dot{\theta}$ (deg s$^{-1}$)")
        ax.set_title(f"Magnet {site}", pad=4, color=SITE_COLOR[site])
        clean_ax(ax)
        panel(ax, f"({chr(97 + j)})", x=-0.14)

    # Figure-level glyph legend, placed above panel titles.
    proxies = [
        mpl.lines.Line2D(
            [0], [0], color="#333333", lw=1.6, label="theory (time colored)"
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            mfc="none",
            mec="#555555",
            markersize=4.5,
            label="experiment",
        ),
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            mfc="white",
            mec="#111111",
            markersize=5.0,
            label="initial state",
        ),
    ]
    fig.legend(
        handles=proxies,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        columnspacing=1.35,
        handletextpad=0.55,
    )
    cax = fig.add_axes([0.35, 0.055, 0.32, 0.022])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(r"$t-t_r$ (s)", fontsize=7.3, labelpad=2)
    cb.ax.tick_params(labelsize=6.3, pad=1)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.83, bottom=0.245)
    save_fig(fig, SUPP_DIR, "chain_three_phase_portraits")
    return audit


def fig_s02_modal_coordinates(bundle):
    t, qe, _, qt, _, _, _, _ = modal_coordinates(bundle, tmax=MODAL_TMAX)
    fig, axes = plt.subplots(
        3, 1, figsize=(7.10, 5.05), sharex=True, gridspec_kw={"hspace": 0.11}
    )
    for n, ax in enumerate(axes):
        scale = max(np.nanmax(np.abs(qe[n])), np.nanmax(np.abs(qt[n])), 1e-12)
        ax.scatter(
            t[::2],
            (qe[n] / scale)[::2],
            s=10,
            facecolors="none",
            edgecolors=ENERGY_COLORS[n],
            linewidths=0.6,
            alpha=0.78,
            label="experiment",
        )
        ax.plot(t, qt[n] / scale, color=THEORY_COLOR, lw=1.55, label="effective theory")
        ax.axhline(0, color="#888888", lw=0.5, alpha=0.45)
        ax.set_ylabel(rf"$Q_{n + 1}/Q_{{\rm ref}}$")
        clean_ax(ax)
        panel(ax, f"({chr(97 + n)})")
        if n < 2:
            ax.tick_params(labelbottom=False)
    axes[0].legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        borderaxespad=0.0,
        columnspacing=1.2,
    )
    axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    axes[-1].set_xlim(0, MODAL_TMAX)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.09)
    save_fig(fig, SUPP_DIR, "chain_three_modal_coordinates")


def _true_nonlinear_energy(bundle, tmax=MODAL_TMAX):
    """Mechanical energy of the full nonlinear damped effective model."""
    m = bundle.cal_theory["t"] <= tmax
    t = np.asarray(bundle.cal_theory["t"][m], float)
    xi = np.asarray(bundle.cal_theory["xi"][:, m], float)
    om = np.asarray(bundle.cal_theory["omega"][:, m], float)
    theta = np.asarray(bundle.cal_eq)[:, None] + xi
    V0 = bundle.cal_model.total_potential(np.asarray(bundle.cal_eq, float))
    V = (
        np.array(
            [
                bundle.cal_model.total_potential(theta[:, j])
                for j in range(theta.shape[1])
            ]
        )
        - V0
    )
    T = 0.5 * B.I_EFF * np.sum(om**2, axis=0)
    E = T + V
    pdiss = B.C_ROT * np.sum(om**2, axis=0)
    D = cumulative_trapezoid(pdiss, t, initial=0.0)
    return t, T, V, E, D


def fig_s03_modal_energy(bundle):
    t, _, _, q, qd, _, _, _ = modal_coordinates(bundle, tmax=MODAL_TMAX)
    omega = 2 * np.pi * bundle.cal_freq[:, None]
    Elin = 0.5 * (qd**2 + (omega * q) ** 2)
    Etlin = np.sum(Elin, axis=0)
    frac = np.divide(Elin, Etlin, where=Etlin > 1e-30, out=np.zeros_like(Elin))

    te, T, V, E, D = _true_nonlinear_energy(bundle, MODAL_TMAX)
    E0 = float(E[0])
    closure = (E + D) / E0
    max_closure = float(np.max(np.abs(closure - 1.0)))

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.10, 4.55),
        sharex=True,
        gridspec_kw={"height_ratios": [1.45, 0.95], "hspace": 0.21},
    )
    axes[0].stackplot(
        t, frac, labels=["Mode 1", "Mode 2", "Mode 3"], colors=ENERGY_COLORS, alpha=0.88
    )
    axes[0].set_ylabel("Linear modal-energy fraction")
    axes[0].set_ylim(0, 1)
    clean_ax(axes[0])
    panel(axes[0], "(a)")
    axes[0].legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        borderaxespad=0.0,
        columnspacing=1.4,
    )

    axes[1].plot(
        te, E / E0, color=THEORY_COLOR, lw=1.55, label="nonlinear mechanical energy"
    )
    axes[1].plot(
        te,
        D / E0,
        color=ENERGY_COLORS[1],
        lw=1.15,
        label="cumulative viscous dissipation",
    )
    axes[1].plot(
        te, closure, color="#777777", lw=0.95, ls=(0, (3, 2)), label=r"$(E+D)/E_0$"
    )
    axes[1].axhline(1, color="#BBBBBB", lw=0.55, zorder=0)
    axes[1].set_ylabel("Normalized energy")
    axes[1].set_xlabel(r"$t-t_r$ (s)")
    clean_ax(axes[1])
    panel(axes[1], "(b)")
    axes[1].legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        fontsize=6.5,
        borderaxespad=0.0,
        columnspacing=1.05,
    )
    axes[1].text(
        0.99,
        0.055,
        rf"max closure error $={100 * max_closure:.3g}\%$",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        color="#666666",
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.94, bottom=0.10)
    save_fig(fig, SUPP_DIR, "chain_three_nonlinear_energy_balance")

    pd.DataFrame(
        {
            "t_after_release_s": te,
            "kinetic_J": T,
            "potential_above_equilibrium_J": V,
            "mechanical_energy_J": E,
            "cumulative_dissipation_J": D,
            "energy_plus_dissipation_over_E0": closure,
        }
    ).to_csv(
        CSV_DIR / "chain_three_nonlinear_energy_balance.csv",
        index=False,
        encoding="utf-8-sig",
    )


def fig_s04_stft(bundle):
    fig, axes = plt.subplots(
        3, 1, figsize=(7.10, 5.95), sharex=True, gridspec_kw={"hspace": 0.14}
    )
    im = None
    df_bin_values = []
    enbw_values = []
    tw_values = []
    for row, site in enumerate(PLOT_ORDER):
        d = bundle.data[site]
        dt = d.attrs["dt_median"]
        fs = 1 / dt
        t = np.arange(0, STFT_TMAX, dt)
        y = np.interp(bundle.tr + t, d["t"], d["eta_sg_deg"])
        nper = min(len(y), STFT_NPERSEG)
        nover = int(STFT_OVERLAP_FRACTION * nper)
        f, tt, Z = stft(
            y - np.mean(y),
            fs=fs,
            window="hann",
            nperseg=nper,
            noverlap=nover,
            nfft=1024,
            detrend=False,
            boundary=None,
            padded=False,
        )
        df_bin = fs / nper
        enbw = 1.5 * df_bin
        Tw = nper / fs
        df_bin_values.append(df_bin)
        enbw_values.append(enbw)
        tw_values.append(Tw)
        sel = (f >= 0.75) & (f <= 2.55)
        P = np.abs(Z[sel]) ** 2
        P /= max(np.quantile(P, 0.995), 1e-15)
        im = axes[row].pcolormesh(
            tt, f[sel], P, shading="auto", cmap="plasma", vmin=0, vmax=1
        )
        for fn in bundle.cal_freq:
            axes[row].axhline(fn, color="white", lw=0.55, ls=(0, (3, 3)), alpha=0.55)
        axes[row].set_ylabel("Frequency (Hz)")
        label_y = 0.935 if site == 3 else 0.90
        axes[row].text(
            0.985,
            label_y,
            f"Magnet {site}",
            transform=axes[row].transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=8.0,
            fontweight="bold",
        )
        panel(axes[row], f"({chr(97 + row)})")
    axes[-1].set_xlabel(r"Time after release, $t-t_r$ (s)")
    cax = fig.add_axes([0.905, 0.17, 0.014, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Normalized STFT power", fontsize=8.0)
    cb.ax.tick_params(labelsize=6.7)
    fig.subplots_adjust(left=0.10, right=0.885, top=0.97, bottom=0.08)
    save_fig(fig, SUPP_DIR, "chain_three_stft")

    write_csv(
        pd.DataFrame(
            [
                {
                    "site": site,
                    "window_s": tw,
                    "fft_bin_spacing_Hz": df,
                    "hann_ENBW_Hz": enbw,
                }
                for site, tw, df, enbw in zip(
                    PLOT_ORDER, tw_values, df_bin_values, enbw_values
                )
            ]
        ),
        CSV_DIR / "chain_three_stft_resolution.csv",
        index=False,
        encoding="utf-8-sig",
    )


def fig_s05_uncertainty_sensitivity(bundle, mc_inputs, mc_samples, band_t):
    """Sensitivity to independent inputs; no cbar/y-axis/legend overlap."""
    if len(mc_inputs) == 0 or len(mc_samples) == 0:
        return
    n = min(len(mc_inputs), len(mc_samples))
    inp = mc_inputs.iloc[:n].reset_index(drop=True)
    t_idx = [int(np.argmin(np.abs(band_t - x))) for x in (0.35, 0.60, 1.00)]
    Y = np.column_stack(
        [
            mc_samples[:, SITE_ORDER.index(5), t_idx[0]],
            mc_samples[:, SITE_ORDER.index(4), t_idx[1]],
            mc_samples[:, SITE_ORDER.index(3), t_idx[1]],
            np.sqrt(
                np.mean(mc_samples[:, SITE_ORDER.index(3), band_t <= 1.0] ** 2, axis=1)
            ),
        ]
    )
    ylabels = [
        r"$\eta_5(0.35s)$",
        r"$\eta_4(0.60s)$",
        r"$\eta_3(0.60s)$",
        r"$\eta_{3,\mathrm{RMS}}(0-1s)$",
    ]
    xcols = [
        "M3_kA_m",
        "M4_kA_m",
        "M5_kA_m",
        "delta_a_mm",
        "delta_l_mm",
        "delta_eta3_deg",
        "delta_eta4_deg",
        "delta_eta5_deg",
    ]
    xlabels = [
        r"$M_3$",
        r"$M_4$",
        r"$M_5$",
        r"$a$",
        r"$l$",
        r"$\delta\eta_{3,0}$",
        r"$\delta\eta_{4,0}$",
        r"$\delta\eta_{5,0}$",
    ]
    R = np.zeros((len(xcols), Y.shape[1]))
    for i, c in enumerate(xcols):
        for j in range(Y.shape[1]):
            R[i, j] = spearmanr(inp[c].to_numpy(), Y[:, j], nan_policy="omit").statistic

    fig = plt.figure(figsize=(7.10, 4.05))
    # Wider histogram + dedicated narrow colorbar column.
    gs = GridSpec(1, 3, figure=fig, width_ratios=[3.20, 0.085, 1.52], wspace=0.34)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(
        R, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-1, vmax=1)
    )
    ax.set_xticks(range(len(ylabels)), ylabels)
    ax.set_yticks(range(len(xlabels)), xlabels)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            ax.text(
                j,
                i,
                f"{R[i, j]:+.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if abs(R[i, j]) > 0.55 else "#222222",
            )
    ax.set_title("Input sensitivity", pad=5)
    panel(ax, "(a)", x=-0.08, y=1.02)

    cax = fig.add_subplot(gs[0, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$\rho_S$", fontsize=8.0, labelpad=3)
    cb.ax.tick_params(labelsize=6.4, pad=1)

    ax2 = fig.add_subplot(gs[0, 2])
    lam = inp["lambda_m_derived_total_geometry"].to_numpy()
    ax2.hist(
        lam,
        bins=max(8, int(np.sqrt(len(lam)))),
        density=True,
        color=BAND68_COLOR,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.45,
    )
    ax2.axvline(bundle.lambda_m, color=THEORY_COLOR, lw=1.25, label="nominal")
    qlo, qmed, qhi = np.quantile(lam, [0.025, 0.5, 0.975])
    ax2.axvspan(qlo, qhi, color=BAND95_COLOR, alpha=0.18, label="MC 95%")
    ax2.set_xlabel(r"derived $\lambda_m$")
    # Put the histogram y axis on the RIGHT so it can never collide with cbar.
    ax2.set_ylabel("Probability density", labelpad=6)
    ax2.yaxis.set_label_position("right")
    ax2.yaxis.tick_right()
    ax2.tick_params(axis="y", labelright=True, labelleft=False, pad=2)
    ax2.set_title("Derived coupling scale", pad=5)
    clean_ax(ax2)
    # clean_ax hides right spine; re-enable it because the y axis is intentionally on the right.
    ax2.spines["right"].set_visible(True)
    ax2.spines["left"].set_visible(False)
    panel(ax2, "(b)", x=-0.12, y=1.02)
    ax2.margins(y=0.05)
    ymax = ax2.get_ylim()[1]
    ax2.set_ylim(0, ymax * 1.28)
    ax2.legend(
        frameon=False,
        fontsize=5.9,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        borderaxespad=0.0,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.subplots_adjust(left=0.12, right=0.955, top=0.90, bottom=0.14)
    save_fig(fig, SUPP_DIR, "chain_three_uncertainty_sensitivity")

    _ensure_output_dirs()
    pd.DataFrame(R, index=xlabels, columns=ylabels).to_csv(
        CSV_DIR / "chain_three_mc_spearman_independent_inputs.csv", encoding="utf-8-sig"
    )
    pd.DataFrame({"lambda_m_derived": lam}).describe(
        percentiles=[0.025, 0.5, 0.975]
    ).to_csv(CSV_DIR / "chain_three_derived_lambda_summary.csv", encoding="utf-8-sig")


def fig_s06_parity_residual(bundle):
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 3.15), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    allx = []
    ally = []
    for site in PLOT_ORDER:
        k = SITE_ORDER.index(site)
        d = bundle.data[site]
        dt = d.attrs["dt_median"]
        t = np.arange(0, 1.0, dt)
        exp = np.interp(bundle.tr + t, d["t"], d["eta_sg_deg"])
        th = np.rad2deg(
            np.interp(t, bundle.cal_theory["t"], bundle.cal_theory["eta"][k])
        )
        ax.scatter(
            exp,
            th,
            s=16,
            facecolors="none",
            edgecolors=SITE_COLOR[site],
            linewidths=0.65,
            alpha=0.78,
            label=f"M{site}",
        )
        allx.extend(exp)
        ally.extend(th)
    lim = max(np.max(np.abs(allx)), np.max(np.abs(ally))) * 1.06
    ax.plot([-lim, lim], [-lim, lim], color="#555555", lw=0.9, ls=(0, (3, 2)))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental response (deg)")
    ax.set_ylabel("Theoretical response (deg)")
    clean_ax(ax)
    panel(ax, "(a)")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.0,
    )

    ax = axes[1]
    t, xe, _, _ = synchronized_experiment(bundle, MAIN_TMAX)
    xt = theory_on_grid(bundle.cal_theory, t, "xi")
    for site in PLOT_ORDER:
        k = SITE_ORDER.index(site)
        res = xe[k] - xt[k]
        ax.plot(t, res, color=SITE_COLOR[site], lw=1.05, label=f"M{site}")
    ax.axhline(0, color="#555555", lw=0.75)
    ax.set_xlabel(r"$t-t_r$ (s)")
    ax.set_ylabel("Experiment - theory (deg)")
    clean_ax(ax)
    panel(ax, "(b)")
    ax.legend(
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        borderaxespad=0.0,
        columnspacing=1.0,
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.87, bottom=0.14)
    save_fig(fig, SUPP_DIR, "chain_three_parity_residual")


def save_summary(bundle, band_t, band_q, geom_meta):
    _ensure_output_dirs()
    bundle.metrics.to_csv(
        CSV_DIR / "chain_three_observation_waveform_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bundle.turns.to_csv(
        CSV_DIR / "chain_three_first_major_turns.csv", index=False, encoding="utf-8-sig"
    )
    ass = np.asarray(bundle.modal_fit["assignment_theory_to_exp"], int)
    lo_s = np.asarray(bundle.modal_fit["freq_ci_low"], float)
    hi_s = np.asarray(bundle.modal_fit["freq_ci_high"], float)
    lo_o = np.array([lo_s[ass[j]] for j in range(3)])
    hi_o = np.array([hi_s[ass[j]] for j in range(3)])
    fexp_o = np.asarray(bundle.exp_freq_order, float)
    pd.DataFrame(
        {
            "mode": [1, 2, 3],
            "role": [
                "held-out modal check",
                "used to identify lambda_m",
                "used to identify lambda_m",
            ],
            "f_exp_Hz": fexp_o,
            "f_exp_ci_low_Hz": lo_o,
            "f_exp_ci_high_Hz": hi_o,
            "f_independent_Hz": bundle.raw_freq,
            "f_effective_Hz": bundle.cal_freq,
            "MAC_independent": bundle.modal_fit["mac_assigned_independent_observation"],
            "MAC_effective": bundle.modal_fit["mac_assigned_effective_observation"],
            "relative_error_effective_percent": 100
            * (bundle.cal_freq - fexp_o)
            / fexp_o,
        }
    ).to_csv(
        CSV_DIR / "chain_three_modal_consistency.csv", index=False, encoding="utf-8-sig"
    )

    # Exact nonlinear observation-inversion audit on the same synchronized
    # experimental window used for the modal figures.
    t_a, eta_a_deg, eta_dot_a_deg, _ = synchronized_experiment(bundle, MODAL_TMAX)
    xi_a, om_a, inv_audit = physical_state_from_observed_eta(
        bundle.cal_eq,
        np.deg2rad(eta_a_deg),
        np.deg2rad(eta_dot_a_deg),
        a=A_NOMINAL,
        l=L_NOMINAL,
        validate=True,
    )
    rows = []
    for k, site in enumerate(SITE_ORDER):
        jac = observation_jacobian(
            bundle.cal_eq[k] + xi_a[k], site, a=A_NOMINAL, l=L_NOMINAL
        )
        rows.append(
            {
                "site": site,
                "xi_min_deg": float(np.rad2deg(np.min(xi_a[k]))),
                "xi_max_deg": float(np.rad2deg(np.max(xi_a[k]))),
                "omega_rms_deg_s": float(np.sqrt(np.mean(np.rad2deg(om_a[k]) ** 2))),
                "observation_jacobian_min": float(np.min(jac)),
                "observation_jacobian_max": float(np.max(jac)),
            }
        )
    pd.DataFrame(rows).to_csv(
        CSV_DIR / "chain_three_exact_observation_inversion_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(CSV_DIR / "chain_three_run_metadata.txt", "w", encoding="utf-8") as f:
        f.write(f"backend={BACKEND_PATH}\n")
        f.write(f"release_time_s={bundle.tr:.9f}\n")
        f.write(f"lambda_m={bundle.lambda_m:.9f}\n")
        f.write(f"MC_N={MC_N}\n")
        f.write(f"geometry_sensitivity={geom_meta}\n")
        f.write(f"ruler_smallest_division_mm={RULER_SMALLEST_DIVISION_MM}\n")
        f.write(
            "parameter_band_scope=conditional post-calibration; excludes structural model discrepancy and complete Type-B uncertainty\n"
        )
        f.write("no time shift; no amplitude rescaling; no waveform fitting\n")
        f.write(f"exact_observation_inverse_audit={inv_audit}\n")
        f.write(
            "modal_coordinates=exact nonlinear eta->theta inversion, then q=Phi^T J xi\n"
        )


def print_summary(bundle, mc_success):
    print("\n" + "=" * 96)
    print("N=3, a=60 mm | v6.5.2 LAYOUT-PATCH FIGURE SUITE")
    print("=" * 96)
    print(f"Backend                     : {BACKEND_PATH}")
    print(f"release time t_r            : {bundle.tr:.6f} s")
    print(f"effective lambda_m          : {bundle.lambda_m:.6f}")
    print("experimental modal f [Hz]  :", np.round(bundle.exp_freq_order, 6))
    print("effective theory f [Hz]    :", np.round(bundle.cal_freq, 6))
    print(
        "modal error [%]             :",
        np.round(
            100 * (bundle.cal_freq - bundle.exp_freq_order) / bundle.exp_freq_order, 3
        ),
    )
    print(
        "effective observation-space MAC         :",
        np.round(bundle.modal_fit["mac_assigned_effective_observation"], 5),
    )
    print(f"conditional-band samples    : {mc_success}/{MC_N}")
    print("\nOutput root:")
    print(OUT_ROOT)
    print("\nMain text figures:")
    for n in [
        "chain_three_time_prediction_band",
        "chain_three_modal_consistency",
        "chain_three_wavelet_time_frequency",
        "chain_three_spatiotemporal_triptych",
    ]:
        print(" ", n + ".pdf/png")
    print("\nsupplementary figures:")
    for n in [
        "chain_three_phase_portraits",
        "chain_three_modal_coordinates",
        "chain_three_nonlinear_energy_balance",
        "chain_three_stft",
        "chain_three_uncertainty_sensitivity",
        "chain_three_parity_residual",
    ]:
        print(" ", n + ".pdf/png")


# 10. MAIN


def main():
    set_style()
    _ensure_output_dirs()
    print("=" * 96)
    print("N=3, a=60 mm | v6.5.2 LAYOUT-PATCH figure system")
    print("=" * 96)

    bundle = run_analysis()
    print(f"Detected t_r={bundle.tr:.6f} s; lambda_m={bundle.lambda_m:.6f}")
    print(
        "MAC independent basis=",
        np.round(bundle.modal_fit["mac_assigned_independent_observation"], 4),
    )
    print(
        "MAC effective basis   =",
        np.round(bundle.modal_fit["mac_assigned_effective_observation"], 4),
    )

    _ensure_output_dirs()
    print(f"Output root: {OUT_ROOT}")
    print(f"Monte Carlo directory ready: {MC_DIR.exists()} -> {MC_DIR}")
    print("\nConditional prediction-band propagation ...")
    band_t, band_q, mc_samples, mc_inputs, geom_meta = prediction_band(bundle)

    print("\nGenerating main-text figures ...")
    fig01_time_prediction_band(bundle, band_t, band_q)
    remove_stale_figure("chain_three_waterfall_propagation")
    fig03_modal_consistency(bundle)
    fig04_wavelet(bundle)
    fig05_spatiotemporal(bundle)

    print("Generating supplementary figures ...")
    fig_s01_phase_portraits(bundle)
    fig_s02_modal_coordinates(bundle)
    fig_s03_modal_energy(bundle)
    fig_s04_stft(bundle)
    fig_s05_uncertainty_sensitivity(bundle, mc_inputs, mc_samples, band_t)
    fig_s06_parity_residual(bundle)

    save_summary(bundle, band_t, band_q, geom_meta)
    print_summary(bundle, len(mc_samples))


if __name__ == "__main__":
    main()
