# -*- coding: utf-8 -*-
"""
N = 5 magnetic-pendulum spacing sweep: a = 40, 60, 70, 80 mm
V3 NO-CI PHYSICS/LAYOUT FINAL — exact paths + finite-cylinder theory + deterministic robustness audits

This script is designed for the user's current Windows project layout:
    data/raw/paper/代码

Physical protocol
-----------------
1. Fixed chain length N = 5. Only the pivot spacing a is scanned:
       a = 40, 60, 70, 80 mm.
2. Historical filenames without an explicit spacing ("5个摆摆动视频...") are
   explicitly assigned to a = 60 mm. This is an experimental identity rule,
   not a filename guess.
3. Tracker's reported angle is treated as the fixed-origin observation angle
   alpha_i, not directly as the generalized pendulum angle theta_i.
4. Each channel is centered by its own robust late-time equilibrium baseline.
5. Primary modal inference uses the centered RAW Tracker angle on its original
   ragged timestamps. Savitzky-Golay (SG) data are used for derivative/release
   diagnostics and as a sensitivity calculation, not as the sole frequency input.
6. The theory is the finite-cylinder surface-charge model. It retains all ten
   pair interactions of the five-pendulum chain and solves the true equilibrium
   before Hessian linearization.
7. Two theory levels are reported without fitting to the spacing scan:
       lambda_m = 1.000000  independent field-calibration prediction
       lambda_m = 0.473305  fixed transfer from the prior N=3 calibration
   lambda_m is NEVER re-estimated separately for 40/60/70/80 mm.
8. Theory modes are transformed to Tracker observation space using d alpha/d theta
   before complex MAC mode matching.
9. Experimental modal frequencies are obtained by five-channel ragged-time
   variable projection with one shared set of five frequencies, fixed measured
   damping beta, and globally ordered multistart optimization. No confidence
   interval is drawn or interpreted as a total experimental uncertainty.
10. Raw-vs-SG processing sensitivity and near-optimum multistart spread are retained
    as deterministic robustness audits.
11. No hidden time shift, amplitude rescaling, per-site frequency fit, per-spacing
    magnetic re-fit, or interpolation of missing samples is used for quantitative
    modal inference.

Dependencies
------------
numpy, pandas, scipy, matplotlib
numba is optional (only used to accelerate the imported finite-cylinder core).

Required local physics core
---------------------------
data/raw/paper/代码/cylinder_chain.py

Useful command-line modes
-------------------------
python N5_spacing_40_60_70_80_V3_NO_CI_LAYOUT_PHYSICS_FINAL.py --audit-only
    Validate all 20 input files, parse Tracker data, and audit release times only.

Environment variables
---------------------
SPACING_QUICK=1
    Smoke-test mode: fewer multistarts and lower PNG DPI.
    The finite-cylinder quadrature itself is NOT downgraded.

N5_SKIP_FIGURES=1
    Run all quantitative calculations but skip figure generation.

N5_DATA_DIR=<folder>
    Non-Windows/testing fallback only. On the user's Windows machine, the exact
    paths defined below are authoritative and missing files fail closed.
"""

from __future__ import annotations

from src.visualization.style import save_figure as export_figure

from project_config import project_path

from project_config import PAPER_DATA_DIR, FIGURES_DIR

import os
import re
import sys
import math
import warnings
import importlib.util
import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numpy.polynomial.legendre import leggauss

from scipy.optimize import least_squares, minimize, linear_sum_assignment
from scipy.linalg import eigh
from scipy.signal import savgol_filter, lombscargle

# 0. PROJECT / PHYSICAL CONFIGURATION

WIN_ROOT = PAPER_DATA_DIR
CODE_DIR = WIN_ROOT / "代码"
DATA_DIR = CODE_DIR

QUICK = os.environ.get("SPACING_QUICK", "0").strip() == "1"
SKIP_FIGURES = os.environ.get("N5_SKIP_FIGURES", "0").strip() == "1"

OUT_ROOT = FIGURES_DIR / ("spacing_quick" if QUICK else "spacing")
if os.name != "nt":
    # Sandbox/testing output path. This does not change the Windows input map.
    OUT_ROOT = Path(str(FIGURES_DIR) + "/" + ("spacing_quick" if QUICK else "spacing"))

MAIN_DIR = OUT_ROOT / "main"
SUPP_DIR = OUT_ROOT / "supplementary"
CSV_DIR = OUT_ROOT / "tables"

PNG_DPI = 150 if QUICK else 600
MULTISTART_N = 2 if QUICK else 16
MULTISTART_SG_N = 1 if QUICK else 8
RNG_SEED = 20260830

# Fixed independently measured mechanical / magnetic parameters.
N = 5
SITE_ORDER = [1, 2, 3, 4, 5]
OBS_ORIGIN_SITE = 3

L_EFFECTIVE = 0.200  # m, pivot -> magnet centre
I_EFF = 4.1889134045262037e-4  # kg m^2
BETA = 0.05997938  # s^-1 in q'' + 2 beta q' + ... = 0
K_G = 2.906691060e-2  # N m (coefficient of 1-cos theta)
R_MAG = 0.0125  # m
T_MAG = 0.003  # m
BODY_DIAMETER = 0.035  # m, mechanical non-overlap audit
MU0 = 4.0e-7 * np.pi  # H/m

# M1..M5 from independent finite-cylinder magnetic-field calibration.
M_KA_M = np.array([376.0716, 337.7114, 447.5570, 434.1561, 451.2323], dtype=float)
M_VALUES = M_KA_M * 1e3  # A/m
EPS_VALUES = np.array([+1.0, -1.0, +1.0, -1.0, +1.0], dtype=float)

LAMBDA_TRANSFER = 0.473305  # fixed from N=3; NEVER refit here

SPACINGS = [0.040, 0.060, 0.070, 0.080]
SPACING_MM = np.array([40.0, 60.0, 70.0, 80.0])
SPACING_CM = SPACING_MM / 10.0

# Documented experimental release markers. 60 mm has no filename marker and is
# detected from Magnet 5 local maximum / positive-to-negative omega crossing.
# Release semantics are not identical across filenames.
# 40 and 70 mm explicitly state highest-point release times.
# 80 mm only states a 6.500 s start marker; therefore 6.500 s is used as
# a local search hint and the actual turning-point release is detected from M5.
RELEASE_DOCUMENTED = {0.040: 5.900, 0.070: 5.666}
RELEASE_SEARCH_HINTS = {0.060: (2.80, 3.50), 0.080: (6.15, 6.85)}
RELEASE_START_HINT_80 = 6.500
RELEASE_AUDIT_HALF_WINDOW = 0.35
RELEASE_AUDIT_WARN_S = 0.08

# Data processing.
TAIL_DURATION = 8.0
SG_WINDOW = 7
SG_POLY = 3
GAP_FACTOR = 2.5

# One common modal protocol for all spacings.
MODAL_START_REL = 2.50
MODAL_END_REL = 16.50
MIN_MODAL_WINDOW_S = 8.0

# Theory numerics.
THETA_BOUND_DEG = 32.0
HESS_STEP = 1.2e-4  # rad
HESS_STEP_CHECK = 1.8e-4  # rad
GRAD_STEP = 2.0e-6  # rad
HESS_REL_WARN = 5.0e-3
GRAD_INF_WARN = 2.0e-5
MIN_MAC_WARN = 0.80

# Figure windows.
EARLY_TMAX = 8.0

# Modal search bounds are numerical, not fitted physics. They are deliberately
# broad and common to all spacings to reduce theory-seeding circularity.
GLOBAL_FREQ_RANGE_HZ = (0.75, 4.50)
MIN_MODE_GAP_HZ = 0.015
RAW_SG_WARN_MHZ = 5.0
OBS_STATIC_RMS_WARN_DEG = 2.0
USE_EXTERNAL_CORE = os.environ.get("N5_USE_EXTERNAL_CORE", "0").strip() == "1"

MODE_COLORS = ["#3D6AA2", "#4D8BA6", "#4C9B8F", "#B7933B", "#A84A5B"]
RAW_COLOR = "0.68"
TRANSFER_COLOR = "0.12"
EXP_COLOR = "0.25"

# 1. EXACT INPUT MANIFEST — AUTHORITATIVE ON WINDOWS

FILE_MAP: dict[float, dict[int, Path]] = {
    0.040: {
        1: CODE_DIR / "5个磁铁间距4厘米的摆动视频1号磁铁运动数据.txt",
        2: CODE_DIR / "5个磁铁间距4厘米的摆动视频2号磁铁运动数据.txt",
        3: CODE_DIR / "5个磁铁间距4厘米的摆动视频3号磁铁运动数据.txt",
        4: CODE_DIR / "5个磁铁间距4厘米的摆动视频4号磁铁运动数据.txt",
        5: CODE_DIR / "5个磁铁间距4厘米的摆动视频5号磁铁运动数据(5.900最高处释放).txt",
    },
    # Historical filenames without an explicit spacing are DEFINITIVELY a=60 mm.
    0.060: {
        1: CODE_DIR / "5个摆摆动视频1号磁铁运动数据.txt",
        2: CODE_DIR / "5个摆摆动视频2号磁铁运动数据.txt",
        3: CODE_DIR / "5个摆摆动视频3号磁铁运动数据.txt",
        4: CODE_DIR / "5个摆摆动视频4号磁铁运动数据.txt",
        5: CODE_DIR / "5个摆摆动视频5号磁铁运动数据.txt",
    },
    0.070: {
        1: CODE_DIR / "5个磁铁间距7厘米的摆动视频1号磁铁运动数据.txt",
        2: CODE_DIR / "5个磁铁间距7厘米的摆动视频2号磁铁运动数据.txt",
        3: CODE_DIR / "5个磁铁间距7厘米的摆动视频3号磁铁运动数据.txt",
        4: CODE_DIR / "5个磁铁间距7厘米的摆动视频4号磁铁运动数据.txt",
        5: CODE_DIR
        / "5个磁铁间距7厘米的摆动视频5号磁铁运动数据(5.666秒最高处释放).txt",
    },
    0.080: {
        1: CODE_DIR / "5个磁铁间距8厘米的摆动视频1号磁铁运动数据.txt",
        2: CODE_DIR / "5个磁铁间距8厘米的摆动视频2号磁铁运动数据.txt",
        3: CODE_DIR / "5个磁铁间距8厘米的摆动视频3号磁铁运动数据.txt",
        4: CODE_DIR / "5个磁铁间距8厘米的摆动视频4号磁铁运动数据.txt",
        5: CODE_DIR / "5个磁铁间距8厘米的摆动视频5号磁铁运动数据（6.500开始）.txt",
    },
}


def _norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).strip().lower()
    return re.sub(r"\s+", "", s)


def _parse_tracker_identity(path_or_name) -> tuple[int, int] | None:
    """Parse (spacing_mm, site) while ignoring copy/version suffixes.

    This function is used ONLY for non-Windows testing fallback.  The user's
    Windows run uses FILE_MAP exactly and never silently substitutes another file.
    """
    p = Path(path_or_name)
    n = _norm_name(p.stem if p.suffix else str(path_or_name))

    m_site = re.search(r"([1-5])号磁铁运动数据", n)
    if not m_site:
        return None
    site = int(m_site.group(1))

    spacing_mm = None
    m = re.search(r"间距(?:为)?(\d+(?:\.\d+)?)(?:厘米|cm)", n)
    if m:
        spacing_mm = int(round(float(m.group(1)) * 10.0))
    if spacing_mm is None:
        m = re.search(r"间距(?:为)?(\d+(?:\.\d+)?)(?:毫米|mm)", n)
        if m:
            spacing_mm = int(round(float(m.group(1))))

    # Critical historical identity rule supplied by the experimenter.
    if spacing_mm is None and "5个摆摆动视频" in n:
        spacing_mm = 60

    if spacing_mm not in {40, 60, 70, 80}:
        return None
    return spacing_mm, site


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_input_file(a: float, site: int) -> Path:
    """Resolve one physical channel fail-closed.

    Windows: exact path only.
    Non-Windows: exact path is unavailable, so a controlled identity-based
    fallback is allowed for sandbox validation of uploaded copies.
    """
    if a not in FILE_MAP or site not in FILE_MAP[a]:
        raise KeyError(f"No input mapping for a={a * 1000:.0f} mm, site={site}")

    exact = FILE_MAP[a][site]
    if exact.is_file():
        return exact.resolve()

    if os.name == "nt":
        raise FileNotFoundError(
            "Required Tracker file is missing from the exact experiment path.\n"
            f"spacing = {a * 1000:.0f} mm\n"
            f"site    = {site}\n"
            f"path    = {exact}\n"
            "This final script deliberately does not search for a different Windows copy."
        )

    # Controlled sandbox/testing fallback.
    roots: list[Path] = []
    env = os.environ.get("N5_DATA_DIR", "").strip()
    if env:
        roots.append(project_path(env))
    roots.extend([(PAPER_DATA_DIR / "代码"), Path(__file__).resolve().parent])

    identity = (int(round(a * 1000)), int(site))
    hits: list[Path] = []
    seen = set()
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for q in root.glob("*.txt"):
            if _parse_tracker_identity(q) == identity:
                try:
                    qq = q.resolve()
                except Exception:
                    qq = q
                k = os.path.normcase(str(qq))
                if k not in seen:
                    hits.append(qq)
                    seen.add(k)

    if not hits:
        raise FileNotFoundError(
            f"No non-Windows test copy matched a={identity[0]} mm, site={site}. "
            f"Expected Windows path: {exact}"
        )

    if len(hits) > 1:
        groups: dict[str, list[Path]] = {}
        for q in hits:
            groups.setdefault(_sha256(q), []).append(q)
        if len(groups) > 1:
            raise RuntimeError(
                "Multiple non-identical sandbox files map to the same physical channel; "
                "refusing an arbitrary choice:\n  " + "\n  ".join(str(x) for x in hits)
            )
    chosen = sorted(hits, key=lambda x: (len(x.name), x.name))[0]
    print(f"[test-resolve] a={identity[0]} mm M{site}: {chosen.name}")
    return chosen


# 2. STYLE / OUTPUT HELPERS


def ensure_output_dirs():
    for d in (OUT_ROOT, MAIN_DIR, SUPP_DIR, CSV_DIR):
        d.mkdir(parents=True, exist_ok=True)


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3.2, width=0.75, pad=2.5)


def panel_label(ax, text, x=-0.10, y=1.04):
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        clip_on=False,
    )


def save_fig(fig, directory: Path, stem: str):
    directory.mkdir(parents=True, exist_ok=True)
    suffix = "_QUICK" if QUICK else ""
    outstem = stem + suffix
    export_figure(
        fig, directory / f"{outstem}.pdf", bbox_inches="tight", pad_inches=0.06
    )
    export_figure(
        fig,
        directory / f"{outstem}.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)


# 3. TRACKER READING / DATA AUDIT

NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def read_tracker(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            nums = NUM_RE.findall(line)
            if len(nums) < 2:
                continue
            try:
                vals = [float(x) for x in nums[:3]]
            except ValueError:
                continue
            vals += [np.nan] * (3 - len(vals))
            rows.append(vals)

    if not rows:
        raise ValueError(f"No numeric Tracker rows parsed from {path}")

    df = pd.DataFrame(rows, columns=["t", "alpha_deg", "omega_tracker_deg_s"])
    df = df[np.isfinite(df.t) & np.isfinite(df.alpha_deg)].copy()
    df = df.sort_values("t").drop_duplicates("t", keep="first").reset_index(drop=True)

    if len(df) < 20:
        raise ValueError(f"Too few valid Tracker rows in {path}: {len(df)}")
    t = df.t.to_numpy(float)
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"Tracker time is not strictly increasing in {path}")
    return df


def audit_input_manifest() -> pd.DataFrame:
    rows = []
    resolved: list[Path] = []
    for a in SPACINGS:
        for site in SITE_ORDER:
            p = resolve_input_file(a, site)
            d = read_tracker(p)
            dt = np.diff(d.t.to_numpy(float))
            resolved.append(p)
            rows.append(
                {
                    "spacing_mm": int(round(a * 1000)),
                    "site": site,
                    "file": str(p),
                    "sha256": _sha256(p),
                    "n_rows": len(d),
                    "t_min_s": float(d.t.iloc[0]),
                    "t_max_s": float(d.t.iloc[-1]),
                    "duration_s": float(d.t.iloc[-1] - d.t.iloc[0]),
                    "dt_median_s": float(np.median(dt)),
                    "dt_q05_s": float(np.quantile(dt, 0.05)),
                    "dt_q95_s": float(np.quantile(dt, 0.95)),
                    "max_gap_s": float(np.max(dt)),
                }
            )

    if len(rows) != 20:
        raise RuntimeError(f"Expected 20 physical channels, got {len(rows)}")

    keys = [os.path.normcase(str(p)) for p in resolved]
    if len(set(keys)) != 20:
        raise RuntimeError(
            "The exact input manifest maps two physical channels to the same file."
        )

    df = pd.DataFrame(rows)
    if df.groupby(["spacing_mm", "site"]).size().max() != 1:
        raise RuntimeError("Duplicate (spacing,site) identity in input manifest.")

    print("[audit] all 20 Tracker channels resolved, parsed, and uniquely mapped.")
    return df


def estimate_quantization_step(x: np.ndarray) -> float:
    vals = np.unique(np.round(np.asarray(x, float), 8))
    d = np.diff(vals)
    d = d[d > 1e-8]
    if len(d) == 0:
        return 0.1
    return max(float(np.quantile(d, 0.25)), 1e-4)


def contiguous_segments(t: np.ndarray, dt_med: float, factor: float = GAP_FACTOR):
    cut = np.where(np.diff(t) > factor * dt_med)[0]
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut + 1, len(t)]
    return list(zip(starts, ends))


def segment_savgol(
    t: np.ndarray, y: np.ndarray, window: int = SG_WINDOW, poly: int = SG_POLY
):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    dt_med = float(np.median(np.diff(t)))
    ys = np.full_like(y, np.nan, dtype=float)
    yd = np.full_like(y, np.nan, dtype=float)

    for i0, i1 in contiguous_segments(t, dt_med):
        n = i1 - i0
        if n < 5:
            ys[i0:i1] = y[i0:i1]
            if n >= 2:
                yd[i0:i1] = np.gradient(y[i0:i1], t[i0:i1])
            continue

        w = min(window, n if n % 2 else n - 1)
        minw = poly + 2 if (poly + 2) % 2 else poly + 3
        w = max(w, minw)
        if w > n:
            w = n if n % 2 else n - 1
        p = min(poly, w - 2)

        ys[i0:i1] = savgol_filter(y[i0:i1], w, p, mode="interp")
        delta = float(np.median(np.diff(t[i0:i1])))
        yd[i0:i1] = savgol_filter(y[i0:i1], w, p, deriv=1, delta=delta, mode="interp")
    return ys, yd


@dataclass
class ChannelData:
    spacing: float
    site: int
    path: Path
    df: pd.DataFrame
    dt_med: float
    max_gap: float
    fs_med: float
    baseline_deg: float
    baseline_u_deg: float
    quant_step_deg: float


def prepare_channel(a: float, site: int, path: Path) -> ChannelData:
    df = read_tracker(path)
    t = df.t.to_numpy(float)
    dt = np.diff(t)
    dt_med = float(np.median(dt))
    max_gap = float(np.max(dt))
    fs_med = 1.0 / dt_med

    tail = df[df.t >= df.t.max() - TAIL_DURATION].alpha_deg.to_numpy(float)
    if len(tail) < 10:
        tail = df.alpha_deg.to_numpy(float)[max(0, len(df) - 10) :]
    baseline = float(np.median(tail))
    mad = float(np.median(np.abs(tail - baseline)))
    qstep = estimate_quantization_step(df.alpha_deg.to_numpy(float))
    u_quant = qstep / math.sqrt(12.0)
    baseline_u = math.sqrt((1.4826 * mad) ** 2 + u_quant**2)

    df["eta_deg"] = df.alpha_deg - baseline
    eta_sg, omega_sg = segment_savgol(t, df.eta_deg.to_numpy(float))
    df["eta_sg_deg"] = eta_sg
    df["omega_sg_deg_s"] = omega_sg

    return ChannelData(
        a, site, path, df, dt_med, max_gap, fs_med, baseline, baseline_u, qstep
    )


def load_all_data() -> dict[float, dict[int, ChannelData]]:
    out: dict[float, dict[int, ChannelData]] = {}
    for a in SPACINGS:
        out[a] = {}
        for site in SITE_ORDER:
            p = resolve_input_file(a, site)
            out[a][site] = prepare_channel(a, site, p)
            print(f"[data] a={a * 1000:.0f} mm M{site}: {p.name}")
    return out


# 4. RELEASE-TIME AUDIT


def _positive_to_negative_crossings(t: np.ndarray, omega: np.ndarray) -> list[float]:
    out = []
    for k in range(len(t) - 1):
        o0, o1 = omega[k], omega[k + 1]
        if not (np.isfinite(o0) and np.isfinite(o1)):
            continue
        if o0 >= 0.0 and o1 <= 0.0:
            den = o0 - o1
            if abs(den) < 1e-14:
                tc = float(t[k])
            else:
                tc = float(t[k] + (t[k + 1] - t[k]) * o0 / den)
            out.append(tc)
    return out


def _quadratic_local_max_time(t: np.ndarray, y: np.ndarray) -> float:
    imax = int(np.nanargmax(y))
    if 0 < imax < len(t) - 1:
        xx = t[imax - 1 : imax + 2]
        yy = y[imax - 1 : imax + 2]
        c = np.polyfit(xx, yy, 2)
        if np.isfinite(c).all() and c[0] < 0:
            xv = -c[1] / (2 * c[0])
            if xx[0] <= xv <= xx[-1]:
                return float(xv)
    return float(t[imax])


def _detect_turning_release(
    ch5: ChannelData, lo: float, hi: float, reference_hint: float | None = None
) -> float:
    """Detect a highest-point release from M5 within a restricted local window.

    The preferred estimator is the positive-to-negative zero crossing of the
    Tracker angular velocity nearest the local maximum of the observed angle.
    If Tracker omega is unavailable/noisy, use the SG derivative; if neither
    gives a crossing, fall back to a quadratic local maximum of alpha(t).

    This detector is deliberately local so later oscillation maxima cannot be
    mistaken for the release event.
    """
    d = ch5.df
    w = d[(d.t >= lo) & (d.t <= hi)].copy()
    if len(w) < 5:
        raise RuntimeError(
            f"Insufficient M5 data in release-search window [{lo:.3f},{hi:.3f}] s."
        )

    t = w.t.to_numpy(float)
    alpha = w.alpha_deg.to_numpy(float)
    tmax = _quadratic_local_max_time(t, alpha)
    target = tmax if reference_hint is None else float(reference_hint)

    omega_tracker = w.omega_tracker_deg_s.to_numpy(float)
    crossings = _positive_to_negative_crossings(t, omega_tracker)
    if crossings:
        # Prefer the crossing nearest the local angular maximum.  The hint only
        # restricts the search window; it does not replace the data-derived turn.
        return float(min(crossings, key=lambda x: abs(x - tmax)))

    omega_sg = w.omega_sg_deg_s.to_numpy(float)
    crossings = _positive_to_negative_crossings(t, omega_sg)
    if crossings:
        return float(min(crossings, key=lambda x: abs(x - tmax)))

    return float(tmax if np.isfinite(tmax) else target)


def detect_release_60(ch5: ChannelData) -> float:
    lo, hi = RELEASE_SEARCH_HINTS[0.060]
    return _detect_turning_release(ch5, lo, hi)


def detect_release_80(ch5: ChannelData) -> float:
    # The filename says only "6.500 start", not "6.500 highest-point release".
    # Therefore 6.500 s is a search hint and the release time is data-derived.
    lo, hi = RELEASE_SEARCH_HINTS[0.080]
    return _detect_turning_release(ch5, lo, hi, reference_hint=RELEASE_START_HINT_80)


def release_times(data) -> dict[float, float]:
    tr = dict(RELEASE_DOCUMENTED)
    tr[0.060] = detect_release_60(data[0.060][5])
    tr[0.080] = detect_release_80(data[0.080][5])
    return tr


def release_source(a: float) -> str:
    if a in RELEASE_DOCUMENTED:
        return "documented highest-point release"
    if np.isclose(a, 0.060):
        return "M5 turning point detected from data"
    if np.isclose(a, 0.080):
        return "M5 turning point detected near 6.500 s start hint"
    return "unknown"


def release_audit_table(data, tr) -> pd.DataFrame:
    rows = []
    for a in SPACINGS:
        ch = data[a][5]
        d = ch.df
        t_ref = tr[a]
        lo = max(float(d.t.min()), t_ref - RELEASE_AUDIT_HALF_WINDOW)
        hi = min(float(d.t.max()), t_ref + RELEASE_AUDIT_HALF_WINDOW)
        w = d[(d.t >= lo) & (d.t <= hi)].copy()

        if len(w) < 5:
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "release_used_s": t_ref,
                    "release_source": release_source(a),
                    "filename_time_hint_s": (
                        RELEASE_DOCUMENTED.get(
                            a, RELEASE_START_HINT_80 if np.isclose(a, 0.080) else np.nan
                        )
                    ),
                    "local_max_s": np.nan,
                    "nearest_pos_to_neg_crossing_s": np.nan,
                    "crossing_minus_release_s": np.nan,
                    "local_max_minus_release_s": np.nan,
                    "status": "insufficient local data",
                }
            )
            continue

        tt = w.t.to_numpy(float)
        aa = w.alpha_deg.to_numpy(float)
        om = w.omega_tracker_deg_s.to_numpy(float)
        tmax = _quadratic_local_max_time(tt, aa)
        crossings = _positive_to_negative_crossings(tt, om)
        tcross = min(crossings, key=lambda x: abs(x - t_ref)) if crossings else np.nan
        diff = float(tcross - t_ref) if np.isfinite(tcross) else np.nan
        dmax = float(tmax - t_ref) if np.isfinite(tmax) else np.nan

        status = "OK"
        # For documented 40/70 mm release markers, frame-level disagreement
        # with noisy Tracker omega is an audit item, not an automatic overwrite.
        if np.isfinite(diff) and abs(diff) > RELEASE_AUDIT_WARN_S:
            status = "CHECK marker vs local zero crossing"
            warnings.warn(
                f"Release audit at a={a * 1000:.0f} mm: used t_r={t_ref:.6f} s, "
                f"nearest +->- Tracker omega crossing={tcross:.6f} s "
                f"(difference {diff:+.4f} s).",
                RuntimeWarning,
            )

        rows.append(
            {
                "spacing_mm": a * 1000,
                "release_used_s": t_ref,
                "release_source": release_source(a),
                "filename_time_hint_s": (
                    RELEASE_DOCUMENTED.get(
                        a, RELEASE_START_HINT_80 if np.isclose(a, 0.080) else np.nan
                    )
                ),
                "local_max_s": tmax,
                "nearest_pos_to_neg_crossing_s": tcross,
                "crossing_minus_release_s": diff,
                "local_max_minus_release_s": dmax,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def quality_table(data, tr) -> pd.DataFrame:
    rows = []
    for a in SPACINGS:
        for s in SITE_ORDER:
            ch = data[a][s]
            d = ch.df
            lo = max(float(d.t.min()), tr[a] + MODAL_START_REL)
            hi = min(float(d.t.max()), tr[a] + MODAL_END_REL)
            m = (d.t >= lo) & (d.t <= hi)
            ot = d.loc[m, "omega_tracker_deg_s"].to_numpy(float)
            os_ = d.loc[m, "omega_sg_deg_s"].to_numpy(float)
            ok = np.isfinite(ot) & np.isfinite(os_)
            corr = (
                float(np.corrcoef(ot[ok], os_[ok])[0, 1]) if np.sum(ok) >= 5 else np.nan
            )
            rmse = (
                float(np.sqrt(np.mean((ot[ok] - os_[ok]) ** 2)))
                if np.any(ok)
                else np.nan
            )
            gap_count = int(
                np.sum(np.diff(d.t.to_numpy(float)) > GAP_FACTOR * ch.dt_med)
            )
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "site": s,
                    "file": str(ch.path),
                    "n": len(d),
                    "t_min_s": float(d.t.min()),
                    "t_max_s": float(d.t.max()),
                    "dt_median_s": ch.dt_med,
                    "max_gap_s": ch.max_gap,
                    "gap_count": gap_count,
                    "quantization_step_deg": ch.quant_step_deg,
                    "tail_baseline_deg": ch.baseline_deg,
                    "tail_baseline_u_deg": ch.baseline_u_deg,
                    "omega_tracker_vs_sg_r": corr,
                    "omega_tracker_vs_sg_rmse_deg_s": rmse,
                }
            )
    return pd.DataFrame(rows)


def release_state_table(data, tr) -> pd.DataFrame:
    rows = []
    for a in SPACINGS:
        for s in SITE_ORDER:
            ch = data[a][s]
            d = ch.df
            available = float(d.t.min()) <= tr[a] <= float(d.t.max())
            eta = float(np.interp(tr[a], d.t, d.eta_sg_deg)) if available else np.nan
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "site": s,
                    "release_time_s": tr[a],
                    "available_at_release": bool(available),
                    "eta_release_deg_visual_sg": eta,
                    "tail_baseline_deg": ch.baseline_deg,
                }
            )
    return pd.DataFrame(rows)


# 5. FINITE-CYLINDER GEOMETRY CORE (STANDALONE, WITH OPTIONAL PROJECT OVERRIDE)


def _e_parallel(theta: float) -> np.ndarray:
    return np.array([np.sin(theta), -np.cos(theta), 0.0], dtype=float)


def _e_perp(theta: float) -> np.ndarray:
    return np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)


def _q_center(theta: float, X: float, l: float) -> np.ndarray:
    return np.array([X + l * np.sin(theta), -l * np.cos(theta), 0.0], dtype=float)


def _center_separation(d_pivot, theta_i, theta_j, l):
    dx = d_pivot + l * (np.sin(theta_j) - np.sin(theta_i))
    dy = l * (np.cos(theta_i) - np.cos(theta_j))
    return np.sqrt(dx * dx + dy * dy)


def _weighted_inv_distance_numpy(A, B, wA, wB):
    total = 0.0
    block = 64
    for i0 in range(0, len(A), block):
        AA = A[i0 : i0 + block]
        d = AA[:, None, :] - B[None, :, :]
        r2 = np.sum(d * d, axis=2)
        if np.any(r2 < 1e-18):
            return np.inf
        total += np.sum((wA[i0 : i0 + block, None] * wB[None, :]) / np.sqrt(r2))
    return float(total)


try:
    from numba import njit

    @njit(cache=False, fastmath=True)
    def _weighted_inv_distance_numba_local(A, B, wA, wB):
        total = 0.0
        for ii in range(A.shape[0]):
            ax, ay, az = A[ii, 0], A[ii, 1], A[ii, 2]
            wi = wA[ii]
            for jj in range(B.shape[0]):
                dx = ax - B[jj, 0]
                dy = ay - B[jj, 1]
                dz = az - B[jj, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 < 1e-18:
                    return np.inf
                total += wi * wB[jj] / math.sqrt(r2)
        return total

    HAVE_LOCAL_NUMBA = True
except Exception:
    HAVE_LOCAL_NUMBA = False
    _weighted_inv_distance_numba_local = None


@dataclass
class EmbeddedCylinderKernel:
    """Uniformly magnetized finite-cylinder surface-charge quadrature.

    G(d,theta_i,theta_j) is defined so that
        U_ij = epsilon_i epsilon_j M_i M_j G.

    The circular end faces are integrated with Gauss-Legendre quadrature in
    radial and azimuthal coordinates, including the polar area Jacobian u.
    """

    R: float
    thickness: float
    l: float
    n_r: int = 8
    n_phi: int = 16

    def __post_init__(self):
        xr, wr = leggauss(self.n_r)
        xp, wp = leggauss(self.n_phi)

        u = 0.5 * self.R * (xr + 1.0)
        wu = 0.5 * self.R * wr
        phi = np.pi * (xp + 1.0)
        wphi = np.pi * wp

        U, PHI = np.meshgrid(u, phi, indexing="ij")
        WU, WPHI = np.meshgrid(wu, wphi, indexing="ij")
        self.alpha = (U * np.cos(PHI)).ravel()
        self.beta = (U * np.sin(PHI)).ravel()
        self.area_w = (WU * WPHI * U).ravel()
        self.prefactor = MU0 / (4.0 * np.pi)

    def face_points(self, theta, X, eta):
        q = _q_center(theta, X, self.l)
        ep = _e_parallel(theta)
        et = _e_perp(theta)
        ez = np.array([0.0, 0.0, 1.0])
        c = q + eta * 0.5 * self.thickness * et
        return (
            c[None, :]
            + self.alpha[:, None] * ep[None, :]
            + self.beta[:, None] * ez[None, :]
        )

    def geometry_kernel(self, d_pivot, theta_i, theta_j):
        faces_i = {
            +1: self.face_points(theta_i, 0.0, +1),
            -1: self.face_points(theta_i, 0.0, -1),
        }
        faces_j = {
            +1: self.face_points(theta_j, d_pivot, +1),
            -1: self.face_points(theta_j, d_pivot, -1),
        }
        total = 0.0
        for eta in (+1, -1):
            for zeta in (+1, -1):
                A = faces_i[eta]
                B = faces_j[zeta]
                if HAVE_LOCAL_NUMBA:
                    val = _weighted_inv_distance_numba_local(
                        A, B, self.area_w, self.area_w
                    )
                else:
                    val = _weighted_inv_distance_numpy(A, B, self.area_w, self.area_w)
                if not np.isfinite(val):
                    return np.inf
                total += eta * zeta * val
        return self.prefactor * total


class EmbeddedFiniteCylinderCore:
    CylinderKernel = EmbeddedCylinderKernel
    center_separation = staticmethod(_center_separation)


def load_core_module():
    """Return the finite-cylinder implementation used for production results.

    Reproducibility rule
    --------------------
    The downloaded script is self-contained, so the embedded finite-cylinder
    quadrature is the default.  A local project core can only override it when
    N5_USE_EXTERNAL_CORE=1 is explicitly set.  This prevents an older/stale
    helper file from silently changing the published numbers.
    """
    if not USE_EXTERNAL_CORE:
        print(
            "[core] using embedded finite-cylinder quadrature (reproducible default)."
        )
        return EmbeddedFiniteCylinderCore

    candidates = [
        CODE_DIR / "cylinder_chain.py",
        Path(__file__).resolve().parent / "cylinder_chain.py",
    ]
    if os.name != "nt":
        candidates.append((PAPER_DATA_DIR / "代码" / "cylinder_chain.py"))

    path = next((q for q in candidates if q.exists() and q.is_file()), None)
    if path is None:
        warnings.warn(
            "N5_USE_EXTERNAL_CORE=1 was requested, but the project core was not found; "
            "falling back to the embedded finite-cylinder implementation.",
            RuntimeWarning,
        )
        return EmbeddedFiniteCylinderCore

    spec = importlib.util.spec_from_file_location(
        "magnetic_core_v10_spacing_final", path
    )
    if spec is None or spec.loader is None:
        warnings.warn(f"Cannot import project core {path}; using embedded exact core.")
        return EmbeddedFiniteCylinderCore
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        warnings.warn(f"Project core import failed ({exc}); using embedded exact core.")
        return EmbeddedFiniteCylinderCore

    required = ["CylinderKernel", "center_separation"]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        warnings.warn(f"Project core missing {missing}; using embedded exact core.")
        return EmbeddedFiniteCylinderCore

    try:
        if HAVE_LOCAL_NUMBA:
            mod._weighted_inv_distance_numba = _weighted_inv_distance_numba_local
            mod.HAVE_NUMBA = True
    except Exception:
        pass

    print(f"[core] explicit external-core override enabled: {path}")
    return mod


# 6. EXACT FINITE-CYLINDER THEORY


@dataclass
class TheoryResult:
    spacing: float
    scale: float
    theta_eq: np.ndarray
    freq_damped: np.ndarray
    modes_physical: np.ndarray
    modes_observation: np.ndarray
    observation_jacobian_diag: np.ndarray
    hessian: np.ndarray
    eig_omega2: np.ndarray
    min_clearance_eq_m: float
    eq_grad_inf: float
    hessian_step_rel_change: float


class ExactScaledModel:
    def __init__(self, core, kernel, a: float, scale: float):
        self.core = core
        self.kernel = kernel
        self.a = float(a)
        self.scale = float(scale)

    def pair_factor(self, i: int, j: int) -> float:
        return float(
            self.scale * EPS_VALUES[i] * EPS_VALUES[j] * M_VALUES[i] * M_VALUES[j]
        )

    def potential(self, theta) -> float:
        theta = np.asarray(theta, float)
        if theta.shape != (N,):
            raise ValueError(f"theta must have shape ({N},), got {theta.shape}")
        V = float(np.sum(K_G * (1.0 - np.cos(theta))))
        for i in range(N):
            for j in range(i + 1, N):
                d = (j - i) * self.a
                G = self.kernel.geometry_kernel(d, theta[i], theta[j])
                if not np.isfinite(G):
                    return np.inf
                V += self.pair_factor(i, j) * G
        return float(V)

    def pair_clearances(self, theta) -> np.ndarray:
        theta = np.asarray(theta, float)
        vals = []
        for i in range(N):
            for j in range(i + 1, N):
                d = (j - i) * self.a
                rho = self.core.center_separation(d, theta[i], theta[j], L_EFFECTIVE)
                vals.append(float(rho) - BODY_DIAMETER)
        return np.asarray(vals, float)


def finite_difference_gradient(fun, x, h: float = GRAD_STEP):
    x = np.asarray(x, float)
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (fun(x + e) - fun(x - e)) / (2 * h)
    return g


def finite_difference_hessian(fun, x, h: float):
    x = np.asarray(x, float)
    n = len(x)
    H = np.zeros((n, n), float)
    f0 = fun(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h
        H[i, i] = (fun(x + ei) - 2 * f0 + fun(x - ei)) / h**2
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = h
            fpp = fun(x + ei + ej)
            fpm = fun(x + ei - ej)
            fmp = fun(x - ei + ej)
            fmm = fun(x - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * h * h)
    return 0.5 * (H + H.T)


def observation_jacobian(theta, a: float) -> np.ndarray:
    theta = np.asarray(theta, float)
    X = (np.arange(N) - (OBS_ORIGIN_SITE - 1)) * a
    num = L_EFFECTIVE**2 + X * L_EFFECTIVE * np.sin(theta)
    den = X**2 + L_EFFECTIVE**2 + 2 * X * L_EFFECTIVE * np.sin(theta)
    J = num / den
    if np.any(~np.isfinite(J)) or np.any(J <= 0):
        raise RuntimeError(
            f"Non-positive/non-finite observation Jacobian at a={a * 1000:.0f} mm: {J}"
        )
    return J


def solve_exact_equilibrium(model: ExactScaledModel) -> np.ndarray:
    b = np.deg2rad(THETA_BOUND_DEG)
    bounds = [(-b, b)] * N
    constraints = [{"type": "ineq", "fun": model.pair_clearances}]
    seeds = [
        np.zeros(N),
        np.deg2rad(np.array([-4.0, -2.0, 0.0, 2.0, 4.0])),
        np.deg2rad(np.array([-8.0, -4.0, 0.0, 4.0, 8.0])),
        np.deg2rad(np.array([-12.0, -6.0, 0.0, 6.0, 12.0])),
    ]

    best = None
    for x0 in seeds:
        if np.min(model.pair_clearances(x0)) < 0:
            continue
        r = minimize(
            model.potential,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-13, "maxiter": 700, "disp": False},
        )
        if r.success and np.all(np.isfinite(r.x)):
            if best is None or r.fun < best.fun:
                best = r

    if best is None:
        raise RuntimeError(
            f"No constrained equilibrium found for a={model.a * 1000:.0f} mm, "
            f"lambda={model.scale}."
        )
    return np.asarray(best.x, float)


def theory_one(core, kernel, a: float, scale: float) -> TheoryResult:
    mdl = ExactScaledModel(core, kernel, a, scale)
    eq = solve_exact_equilibrium(mdl)
    g = finite_difference_gradient(mdl.potential, eq)
    H1 = finite_difference_hessian(mdl.potential, eq, HESS_STEP)
    H2 = finite_difference_hessian(mdl.potential, eq, HESS_STEP_CHECK)

    Mtheta = np.eye(N) * I_EFF
    w2, vec = eigh(H1, Mtheta)
    w2b, _ = eigh(H2, Mtheta)

    if np.any(~np.isfinite(w2)) or np.any(w2 <= 0):
        raise RuntimeError(
            f"Unstable/non-finite equilibrium at a={a * 1000:.0f} mm, "
            f"lambda={scale}: omega^2={w2}"
        )

    f = np.sqrt(np.maximum(w2 - BETA**2, 0.0)) / (2 * np.pi)
    fb = np.sqrt(np.maximum(w2b - BETA**2, 0.0)) / (2 * np.pi)
    rel = float(np.max(np.abs(f - fb) / np.maximum(np.abs(f), 1e-12)))

    Jobs = observation_jacobian(eq, a)
    obs = Jobs[:, None] * vec
    norms = np.linalg.norm(obs, axis=0)
    if np.any(norms <= 0):
        raise RuntimeError("Zero observation-space theory mode norm.")
    obs = obs / norms[None, :]

    clear = float(np.min(mdl.pair_clearances(eq)))
    grad_inf = float(np.max(np.abs(g)))
    if clear <= 0:
        raise RuntimeError(
            f"Mechanical overlap at equilibrium: a={a * 1000:.0f} mm, "
            f"lambda={scale}, min clearance={clear * 1000:.6f} mm"
        )
    if rel > HESS_REL_WARN:
        warnings.warn(
            f"Hessian step sensitivity at a={a * 1000:.0f} mm, lambda={scale}: "
            f"max relative frequency change={rel:.3e}",
            RuntimeWarning,
        )
    if grad_inf > GRAD_INF_WARN:
        warnings.warn(
            f"Equilibrium gradient audit at a={a * 1000:.0f} mm, lambda={scale}: "
            f"||grad V||_inf={grad_inf:.3e} N m/rad",
            RuntimeWarning,
        )

    return TheoryResult(
        spacing=a,
        scale=scale,
        theta_eq=eq,
        freq_damped=f,
        modes_physical=vec,
        modes_observation=obs,
        observation_jacobian_diag=Jobs,
        hessian=H1,
        eig_omega2=w2,
        min_clearance_eq_m=clear,
        eq_grad_inf=grad_inf,
        hessian_step_rel_change=rel,
    )


def build_theory() -> dict[float, dict[str, TheoryResult]]:
    core = load_core_module()
    # Direct finite-cylinder surface quadrature. No point-dipole substitution.
    kernel = core.CylinderKernel(
        R=R_MAG,
        thickness=T_MAG,
        l=L_EFFECTIVE,
        n_r=8,
        n_phi=16,
    )
    out: dict[float, dict[str, TheoryResult]] = {}
    for a in SPACINGS:
        out[a] = {}
        for name, scale in (("independent", 1.0), ("transfer", LAMBDA_TRANSFER)):
            print(f"[theory] a={a * 1000:.0f} mm | {name} | lambda_m={scale:.6f}")
            out[a][name] = theory_one(core, kernel, a, scale)
    return out


# 7. RAGGED-TIME FIVE-CHANNEL MODAL IDENTIFICATION


def modal_interval(data, tr, a: float) -> tuple[float, float]:
    starts = [float(data[a][s].df.t.min() - tr[a]) for s in SITE_ORDER]
    ends = [float(data[a][s].df.t.max() - tr[a]) for s in SITE_ORDER]
    lo = max(MODAL_START_REL, max(starts) + 0.05)
    hi = min(MODAL_END_REL, min(ends))
    if hi - lo < MIN_MODAL_WINDOW_S:
        raise RuntimeError(
            f"Common five-channel modal window too short at a={a * 1000:.0f} mm: "
            f"[{lo:.3f}, {hi:.3f}] s after release."
        )
    return lo, hi


def ragged_modal_arrays(data, tr, a: float, use_sg: bool = False):
    lo, hi = modal_interval(data, tr, a)
    arr = []
    column = "eta_sg_deg" if use_sg else "eta_deg"
    for s in SITE_ORDER:
        d = data[a][s].df
        tt = d.t.to_numpy(float) - tr[a]
        yy = d[column].to_numpy(float)
        m = (tt >= lo) & (tt <= hi) & np.isfinite(yy)
        if np.sum(m) < 30:
            raise RuntimeError(
                f"Too few modal samples for a={a * 1000:.0f} mm M{s}: {np.sum(m)}"
            )
        arr.append((tt[m], yy[m]))
    return arr, lo, hi


def modal_design(t: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    t = np.asarray(t, float)
    cols = [np.ones_like(t), t]
    env = np.exp(-BETA * t)
    for f in freqs:
        cols += [env * np.cos(2 * np.pi * f * t), env * np.sin(2 * np.pi * f * t)]
    return np.column_stack(cols)


def _ordered_freqs_from_z(z: np.ndarray, frange: tuple[float, float]) -> np.ndarray:
    """Map unconstrained variables to strictly ordered frequencies in one global range.

    The same admissible region is used for every spacing and every initialization:
        f_min < f1 < f2 < ... < f5 < f_max,
        f_{n+1} - f_n >= MIN_MODE_GAP_HZ.

    Theory and Lomb peaks may provide starting points, but they do not define
    branch-specific bounds. This removes theory-conditioned sector constraints.
    """
    z = np.asarray(z, float)
    if z.size != N:
        raise ValueError(f"Expected {N} transformed frequency variables, got {z.size}.")
    fmin, fmax = map(float, frange)
    free = fmax - fmin - (N - 1) * MIN_MODE_GAP_HZ
    if free <= 0:
        raise ValueError(
            "Global frequency range is too narrow for the minimum mode gap."
        )

    # N free logits plus one fixed reference logit define N+1 positive extra gaps:
    # before f1, between adjacent frequencies beyond the mandatory minimum gap,
    # and after fN. Softmax makes the transformation smooth and fail-closed.
    logits = np.r_[np.clip(z, -40.0, 40.0), 0.0]
    logits -= np.max(logits)
    p = np.exp(logits)
    p /= np.sum(p)
    extra = free * p

    f = np.empty(N, float)
    f[0] = fmin + extra[0]
    for i in range(1, N):
        f[i] = f[i - 1] + MIN_MODE_GAP_HZ + extra[i]
    return f


def _z_from_ordered_freqs(freqs: np.ndarray, frange: tuple[float, float]) -> np.ndarray:
    """Inverse initializer for _ordered_freqs_from_z (up to a softmax constant)."""
    f = np.sort(np.asarray(freqs, float))
    if f.size != N:
        raise ValueError("Expected five modal frequencies.")
    fmin, fmax = map(float, frange)
    eps = 1e-8
    # Project an imperfect seed into the globally admissible ordered region.
    f[0] = max(f[0], fmin + eps)
    for i in range(1, N):
        f[i] = max(f[i], f[i - 1] + MIN_MODE_GAP_HZ + eps)
    if f[-1] >= fmax - eps:
        # Affine compression about fmin while preserving the minimum gaps.
        base = fmin + np.arange(N) * MIN_MODE_GAP_HZ
        residual = np.maximum(f - base, 0.0)
        max_res = fmax - eps - base[-1]
        if residual[-1] > 0:
            residual *= max_res / residual[-1]
        f = base + residual

    seg = np.empty(N + 1, float)
    seg[0] = max(f[0] - fmin, eps)
    for i in range(1, N):
        seg[i] = max(f[i] - f[i - 1] - MIN_MODE_GAP_HZ, eps)
    seg[-1] = max(fmax - f[-1], eps)
    p = seg / np.sum(seg)
    return np.log(np.maximum(p[:-1], eps) / max(p[-1], eps))


def fit_ordered_global(arr, f0, frange, Y_override=None, max_nfev: int = 2400):
    """Variable-projection fit with global ordered frequency constraints only.

    No branch-specific midpoint sectors are used. Therefore changing the theory
    seed changes only the starting point, not the set of frequencies the optimizer
    is allowed to reach.
    """
    f0 = np.sort(np.asarray(f0, float))
    z0 = _z_from_ordered_freqs(f0, frange)
    ys = [y for _, y in arr] if Y_override is None else Y_override

    def linear(freqs):
        coefs, fits = [], []
        for (t, _), y in zip(arr, ys):
            X = modal_design(t, freqs)
            co, *_ = np.linalg.lstsq(X, y, rcond=None)
            coefs.append(co)
            fits.append(X @ co)
        return coefs, fits

    def residual_z(z):
        freqs = _ordered_freqs_from_z(z, frange)
        _, fits = linear(freqs)
        return np.concatenate([ff - y for ff, y in zip(fits, ys)])

    r = least_squares(
        residual_z,
        z0,
        xtol=2e-10,
        ftol=2e-10,
        gtol=2e-10,
        max_nfev=max_nfev,
    )
    freqs = _ordered_freqs_from_z(r.x, frange)
    co, fits = linear(freqs)
    rr = np.concatenate([ff - y for ff, y in zip(fits, ys)])
    rms = float(np.sqrt(np.mean(rr**2)))
    return np.asarray(freqs, float), co, fits, rms


def complex_modes_from_coefs(coefs) -> np.ndarray:
    C = np.empty((N, N), complex)
    for s in range(N):
        co = np.asarray(coefs[s], float)
        if len(co) != 2 + 2 * N:
            raise ValueError(f"Unexpected linear coefficient count: {len(co)}")
        for n in range(N):
            C[s, n] = co[2 + 2 * n] - 1j * co[3 + 2 * n]
    for n in range(N):
        norm = np.linalg.norm(C[:, n])
        if norm > 0:
            C[:, n] /= norm
    return C


def complex_mac(exp_modes: np.ndarray, theory_modes: np.ndarray) -> np.ndarray:
    """MAC matrix indexed [theory_mode, experimental_mode]."""
    C = np.asarray(exp_modes, complex)
    T = np.asarray(theory_modes, complex)
    M = np.zeros((N, N), float)
    for p in range(N):
        tp = T[:, p]
        nt = float(np.vdot(tp, tp).real)
        for q in range(N):
            cq = C[:, q]
            nc = float(np.vdot(cq, cq).real)
            den = nt * nc
            if den > 0:
                M[p, q] = float(abs(np.vdot(tp, cq)) ** 2 / den)
    return np.clip(M, 0.0, 1.0)


def mac_assignment(mac: np.ndarray):
    r, c = linear_sum_assignment(-np.asarray(mac, float))
    if set(r.tolist()) != set(range(N)):
        raise RuntimeError("Hungarian MAC assignment did not cover all theory modes.")
    assignment = np.empty(N, dtype=int)
    assignment[r] = c
    vals = mac[np.arange(N), assignment]
    return assignment, vals


def _combined_lomb(arr, fgrid: np.ndarray) -> np.ndarray:
    P = np.zeros_like(fgrid, float)
    used = 0
    for t, y in arr:
        t = np.asarray(t, float)
        y = np.asarray(y, float)
        # Remove a linear trend only for spectrum seeding, not for final fit.
        A = np.column_stack([np.ones_like(t), t])
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        yd = y - A @ co
        if np.std(yd) < 1e-12:
            continue
        try:
            p = lombscargle(t, yd, 2 * np.pi * fgrid, precenter=False, normalize=True)
        except TypeError:
            p = lombscargle(t, yd, 2 * np.pi * fgrid, precenter=False)
            if np.nanmax(p) > 0:
                p = p / np.nanmax(p)
        p = np.asarray(p, float)
        if np.nanmax(p) > 0:
            p = p / np.nanmax(p)
        P += np.nan_to_num(p)
        used += 1
    if used == 0:
        raise RuntimeError("Cannot build combined Lomb spectrum from modal channels.")
    return P / used


def seed_sets_from_theory_and_spectrum(
    arr, theory_freq, rng, n_random: int, extra_seed=None
):
    """Build robust starts for the five-frequency variable-projection fit.

    Important methodological point: the time-domain residual contains no theory
    term.  The transferred model is used only for physically ordered branch
    initialization when weak/near-degenerate experimental modes are not all
    separately visible as Lomb peaks.  The *outer* frequency search range is a
    common global range for all spacings, and a pure data-spectrum seed is used
    whenever five separated peaks are available.
    """
    ftheory = np.sort(np.asarray(theory_freq, float))
    fmin, fmax = map(float, GLOBAL_FREQ_RANGE_HZ)

    fsp = np.linspace(fmin, fmax, 9000 if not QUICK else 3200)
    P = _combined_lomb(arr, fsp)

    peak_idx = [k for k in range(1, len(P) - 1) if P[k] > P[k - 1] and P[k] >= P[k + 1]]
    peak_idx = sorted(peak_idx, key=lambda k: P[k], reverse=True)
    data_peaks = []
    for k in peak_idx:
        ff = float(fsp[k])
        if all(abs(ff - g) >= 0.025 for g in data_peaks):
            data_peaks.append(ff)
        if len(data_peaks) >= N:
            break

    seeds = [ftheory.copy()]
    if extra_seed is not None:
        e = np.sort(np.asarray(extra_seed, float))
        if (
            len(e) == N
            and e[0] > fmin
            and e[-1] < fmax
            and np.min(np.diff(e)) > MIN_MODE_GAP_HZ
        ):
            seeds.append(e)
    if len(data_peaks) == N:
        dp = np.sort(np.asarray(data_peaks, float))
        if np.min(np.diff(dp)) > MIN_MODE_GAP_HZ:
            seeds.append(dp)

    # Within broad theory-ordered sectors, choose the strongest data peak.
    # This is initialization only; all five frequencies are subsequently optimized.
    sector_edges = np.r_[fmin, 0.5 * (ftheory[:-1] + ftheory[1:]), fmax]
    sector_seed = []
    for j in range(N):
        mm = (fsp >= sector_edges[j]) & (fsp <= sector_edges[j + 1])
        idx = np.flatnonzero(mm)
        if len(idx):
            jj = idx[np.argmax(P[idx])]
            sector_seed.append(float(fsp[jj]))
        else:
            sector_seed.append(float(ftheory[j]))
    sector_seed = np.asarray(sector_seed, float)
    if np.min(np.diff(sector_seed)) > MIN_MODE_GAP_HZ:
        seeds.append(sector_seed)

    gaps = np.diff(ftheory)
    nominal = np.r_[gaps, gaps[-1]]
    span = np.maximum(0.035, 0.12 * np.maximum(nominal, 0.15))
    span = np.minimum(span, 0.16)
    for _ in range(n_random):
        s0 = np.sort(ftheory + rng.normal(0.0, span, size=N))
        if s0[0] <= fmin + 0.005 or s0[-1] >= fmax - 0.005:
            continue
        if np.min(np.diff(s0)) < 0.020:
            continue
        seeds.append(s0)

    uniq = []
    keys = set()
    for s0 in seeds:
        key = tuple(np.round(s0, 5))
        if key not in keys:
            uniq.append(np.asarray(s0, float))
            keys.add(key)
    return uniq, (fmin, fmax), fsp, P


def multistart_fit(
    arr, theory_modes_obs, theory_freq, a: float, n_random: int, extra_seed=None
):
    rng = np.random.default_rng(RNG_SEED + int(round(a * 1e6)) + n_random)
    seeds, frange, fsp, P = seed_sets_from_theory_and_spectrum(
        arr, theory_freq, rng, n_random, extra_seed=extra_seed
    )
    sols = []
    for seed in seeds:
        try:
            f, co, fit, rms = fit_ordered_global(arr, seed, frange)
            if np.min(np.diff(f)) < MIN_MODE_GAP_HZ:
                continue
            C = complex_modes_from_coefs(co)
            mac = complex_mac(C, theory_modes_obs)
            ass, macv = mac_assignment(mac)
            sols.append(
                {
                    "rms": rms,
                    "freq": f,
                    "coef": co,
                    "fit": fit,
                    "complex_modes": C,
                    "mac": mac,
                    "assignment": ass,
                    "mac_assigned": macv,
                }
            )
        except Exception:
            continue

    if not sols:
        raise RuntimeError(f"All modal multistart fits failed for a={a * 1000:.0f} mm")
    sols.sort(key=lambda z: z["rms"])
    best = sols[0]

    near = [z for z in sols if z["rms"] <= 1.01 * best["rms"]]
    Fnear = np.vstack([z["freq"][z["assignment"]] for z in near])
    best["near_min"] = np.min(Fnear, axis=0)
    best["near_max"] = np.max(Fnear, axis=0)
    best["n_near"] = len(near)
    best["all_solutions"] = sols
    best["spectrum_f"] = fsp
    best["spectrum_P"] = P

    ass = best["assignment"]
    best["freq_theory_order"] = best["freq"][ass]
    best["complex_modes_theory_order"] = best["complex_modes"][:, ass]

    if np.min(best["mac_assigned"]) < MIN_MAC_WARN:
        warnings.warn(
            f"Weak assigned complex MAC at a={a * 1000:.0f} mm: "
            f"{np.round(best['mac_assigned'], 3)}",
            RuntimeWarning,
        )
    return best, frange


@dataclass
class ModalBundle:
    spacing: float
    arr_raw: list
    arr_sg: list
    window: tuple[float, float]
    best: dict
    best_sg: dict


def identify_all_modes(data, tr, theory) -> dict[float, ModalBundle]:
    """Identify the five shared experimental frequencies without CI machinery.

    Primary estimator: centered RAW Tracker angle on original ragged timestamps.
    Deterministic robustness checks:
      1) SG-vs-raw processing sensitivity;
      2) near-optimum multistart spread already stored by multistart_fit;
      3) complex MAC after observation-space transformation.

    No bootstrap confidence interval is computed or plotted, because it would be
    conditional on the chosen residual model and fit window rather than a complete
    experimental uncertainty budget.
    """
    bundles = {}
    for a in SPACINGS:
        arr_raw, lo, hi = ragged_modal_arrays(data, tr, a, use_sg=False)
        arr_sg, lo2, hi2 = ragged_modal_arrays(data, tr, a, use_sg=True)
        if abs(lo - lo2) > 1e-12 or abs(hi - hi2) > 1e-12:
            raise RuntimeError("Raw and SG modal windows unexpectedly differ.")

        T = theory[a]["transfer"]
        best, _ = multistart_fit(
            arr_raw,
            T.modes_observation,
            T.freq_damped,
            a,
            n_random=MULTISTART_N,
        )
        # SG is sensitivity-only and is allowed to start from the raw optimum.
        best_sg, _ = multistart_fit(
            arr_sg,
            T.modes_observation,
            T.freq_damped,
            a,
            n_random=MULTISTART_SG_N,
            extra_seed=best["freq_theory_order"],
        )

        bundles[a] = ModalBundle(
            spacing=a,
            arr_raw=arr_raw,
            arr_sg=arr_sg,
            window=(lo, hi),
            best=best,
            best_sg=best_sg,
        )

        raw_sg_mhz = 1000 * np.abs(
            best["freq_theory_order"] - best_sg["freq_theory_order"]
        )
        sensitive = raw_sg_mhz > RAW_SG_WARN_MHZ
        if np.any(sensitive):
            warnings.warn(
                f"Processing sensitivity at a={a * 1000:.0f} mm exceeds "
                f"{RAW_SG_WARN_MHZ:.1f} mHz for modes {np.where(sensitive)[0] + 1}: "
                f"|raw-SG|={np.round(raw_sg_mhz[sensitive], 2)} mHz. "
                "These branches should be described as processing-sensitive.",
                RuntimeWarning,
            )

        print(
            f"[modal] a={a * 1000:.0f} mm | window=[{lo:.3f},{hi:.3f}] s | "
            f"raw RMS={best['rms']:.4f} deg | "
            f"f_raw={np.round(best['freq_theory_order'], 6)} | "
            f"MAC={np.round(best['mac_assigned'], 3)}"
        )
        print(
            f"        SG sensitivity f={np.round(best_sg['freq_theory_order'], 6)} | "
            f"raw-SG [mHz]={np.round(1000 * (best['freq_theory_order'] - best_sg['freq_theory_order']), 3)}"
        )
    return bundles


# 8. QUANTITATIVE TABLES


def theory_tables(theory):
    freq_rows = []
    eq_rows = []
    mode_rows = []
    for a in SPACINGS:
        for name in ("independent", "transfer"):
            T = theory[a][name]
            for n, f in enumerate(T.freq_damped, 1):
                freq_rows.append(
                    {
                        "spacing_mm": a * 1000,
                        "model": name,
                        "lambda_m": T.scale,
                        "mode": n,
                        "frequency_damped_Hz": float(f),
                        "omega2_s-2": float(T.eig_omega2[n - 1]),
                    }
                )
            for s, th in enumerate(T.theta_eq, 1):
                eq_rows.append(
                    {
                        "spacing_mm": a * 1000,
                        "model": name,
                        "lambda_m": T.scale,
                        "site": s,
                        "theta_eq_deg": float(np.degrees(th)),
                        "obs_jacobian_dalpha_dtheta": float(
                            T.observation_jacobian_diag[s - 1]
                        ),
                        "min_body_clearance_eq_mm": T.min_clearance_eq_m * 1000,
                        "equilibrium_gradient_inf_Nm_per_rad": T.eq_grad_inf,
                        "hessian_step_rel_frequency_change": T.hessian_step_rel_change,
                    }
                )
            for n in range(N):
                for s in range(N):
                    mode_rows.append(
                        {
                            "spacing_mm": a * 1000,
                            "model": name,
                            "mode": n + 1,
                            "site": s + 1,
                            "physical_mode_component": float(T.modes_physical[s, n]),
                            "observation_mode_component": float(
                                T.modes_observation[s, n]
                            ),
                        }
                    )
    return pd.DataFrame(freq_rows), pd.DataFrame(eq_rows), pd.DataFrame(mode_rows)


def experimental_modal_table(bundles, theory):
    rows = []
    for a in SPACINGS:
        B = bundles[a]
        fraw = B.best["freq_theory_order"]
        fsg = B.best_sg["freq_theory_order"]
        ft = theory[a]["transfer"].freq_damped
        fi = theory[a]["independent"].freq_damped
        for n in range(N):
            near_half = 0.5 * max(B.best["near_max"][n] - B.best["near_min"][n], 0.0)
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "mode": n + 1,
                    "f_exp_raw_Hz": float(fraw[n]),
                    "f_exp_SG_sensitivity_Hz": float(fsg[n]),
                    "raw_minus_SG_mHz": float(1000 * (fraw[n] - fsg[n])),
                    "f_transfer_Hz": float(ft[n]),
                    "f_independent_Hz": float(fi[n]),
                    "transfer_error_pct": float(100 * (ft[n] - fraw[n]) / fraw[n]),
                    "independent_error_pct": float(100 * (fi[n] - fraw[n]) / fraw[n]),
                    "assigned_complex_MAC_raw": float(B.best["mac_assigned"][n]),
                    "assigned_complex_MAC_SG": float(B.best_sg["mac_assigned"][n]),
                    "raw_SG_processing_sensitive": bool(
                        abs(1000 * (fraw[n] - fsg[n])) > RAW_SG_WARN_MHZ
                    ),
                    "weak_MAC_flag": bool(B.best["mac_assigned"][n] < MIN_MAC_WARN),
                    "combined_Lomb_power_at_fitted_frequency": float(
                        np.interp(fraw[n], B.best["spectrum_f"], B.best["spectrum_P"])
                    ),
                    "near_optimum_min_Hz": float(B.best["near_min"][n]),
                    "near_optimum_max_Hz": float(B.best["near_max"][n]),
                    "near_optimum_half_span_mHz": float(1000 * near_half),
                    "joint_raw_modal_RMS_deg": float(B.best["rms"]),
                    "n_near_optimum_solutions": int(B.best["n_near"]),
                    "modal_window_start_after_release_s": float(B.window[0]),
                    "modal_window_end_after_release_s": float(B.window[1]),
                }
            )
    return pd.DataFrame(rows)


def bandwidth_table(bundles, theory):
    rows = []
    for a in SPACINGS:
        fe = bundles[a].best["freq_theory_order"]
        fs = bundles[a].best_sg["freq_theory_order"]
        ft = theory[a]["transfer"].freq_damped
        fi = theory[a]["independent"].freq_damped
        rows.append(
            {
                "spacing_mm": a * 1000,
                "experimental_raw_bandwidth_Hz": float(np.max(fe) - np.min(fe)),
                "experimental_SG_bandwidth_Hz": float(np.max(fs) - np.min(fs)),
                "transfer_bandwidth_Hz": float(np.max(ft) - np.min(ft)),
                "independent_bandwidth_Hz": float(np.max(fi) - np.min(fi)),
                "mean_MAC_raw": float(np.mean(bundles[a].best["mac_assigned"])),
                "min_MAC_raw": float(np.min(bundles[a].best["mac_assigned"])),
                "joint_raw_RMS_deg": float(bundles[a].best["rms"]),
                "n_near_optimum_solutions": int(bundles[a].best["n_near"]),
            }
        )
    return pd.DataFrame(rows)


def experimental_mode_shape_table(bundles, theory):
    rows = []
    for a in SPACINGS:
        B = bundles[a]
        C = B.best["complex_modes_theory_order"]
        T = theory[a]["transfer"].modes_observation.astype(complex)
        for n in range(N):
            # Phase-align experimental complex mode to real theory mode.
            phase = np.angle(np.vdot(T[:, n], C[:, n]))
            Ca = C[:, n] * np.exp(-1j * phase)
            for s in range(N):
                rows.append(
                    {
                        "spacing_mm": a * 1000,
                        "mode": n + 1,
                        "site": s + 1,
                        "theory_obs_component": float(T[s, n].real),
                        "exp_aligned_real": float(Ca[s].real),
                        "exp_aligned_imag": float(Ca[s].imag),
                        "exp_abs": float(abs(Ca[s])),
                    }
                )
    return pd.DataFrame(rows)


def observation_geometry_audit(data, theory) -> pd.DataFrame:
    """Audit the assumed fixed-origin Tracker observation geometry.

    Absolute Tracker angle zero can differ by a dataset-wide camera/reference
    offset.  Therefore, for each spacing we remove one robust global angular
    offset and inspect the remaining site-dependent mismatch between the late
    experimental baselines and the transfer-model equilibrium observation
    angles.  This audit does NOT refit the observation Jacobian or alter MAC;
    it only states how strongly the MAC interpretation depends on the assumed
    fixed-origin geometry.
    """
    rows = []
    for a in SPACINGS:
        T = theory[a]["transfer"]
        X = (np.arange(N) - (OBS_ORIGIN_SITE - 1)) * a
        th = T.theta_eq
        alpha_pred = np.degrees(
            np.arctan2(
                X + L_EFFECTIVE * np.sin(th),
                L_EFFECTIVE * np.cos(th),
            )
        )
        alpha_obs = np.array([data[a][site].baseline_deg for site in SITE_ORDER], float)
        offset = float(np.median(alpha_obs - alpha_pred))
        resid = alpha_obs - (alpha_pred + offset)
        rms = float(np.sqrt(np.mean(resid**2)))
        maxabs = float(np.max(np.abs(resid)))
        if rms > OBS_STATIC_RMS_WARN_DEG:
            warnings.warn(
                f"Observation-geometry static audit at a={a * 1000:.0f} mm: after one global "
                f"angle offset, baseline RMS mismatch is {rms:.2f} deg. Complex MAC remains "
                "a conditional comparison under the stated fixed-origin Jacobian; do not "
                "interpret absolute baseline agreement as independently validated.",
                RuntimeWarning,
            )
        for i, site in enumerate(SITE_ORDER):
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "site": site,
                    "observed_tail_baseline_deg": float(alpha_obs[i]),
                    "predicted_transfer_equilibrium_observation_deg": float(
                        alpha_pred[i]
                    ),
                    "best_global_angle_offset_deg": offset,
                    "site_residual_after_global_offset_deg": float(resid[i]),
                    "spacing_RMS_after_global_offset_deg": rms,
                    "spacing_max_abs_after_global_offset_deg": maxabs,
                }
            )
    return pd.DataFrame(rows)


def finite_cylinder_quadrature_audit(theory) -> pd.DataFrame:
    """Cheap post-hoc convergence audit of the finite-cylinder surface integral.

    The Hessian step-size audit already checks numerical differentiation.  Here
    we independently compare the nearest-neighbour geometry kernel at the solved
    transfer equilibrium using the production 8x16 face quadrature and a denser
    12x24 rule.  The audit does not alter production numbers; it detects gross
    under-resolution of the magnetic surface integral where it is hardest.
    """
    base = EmbeddedCylinderKernel(R_MAG, T_MAG, L_EFFECTIVE, n_r=8, n_phi=16)
    fine = EmbeddedCylinderKernel(R_MAG, T_MAG, L_EFFECTIVE, n_r=10, n_phi=20)
    rows = []
    for a in SPACINGS:
        th = theory[a]["transfer"].theta_eq
        # Two representative nearest-neighbour pairs per spacing are enough
        # for a fast fail-closed quadrature check: one edge pair and one interior pair.
        for i in (0, 2):
            j = i + 1
            d = a
            gb = float(base.geometry_kernel(d, th[i], th[j]))
            gf = float(fine.geometry_kernel(d, th[i], th[j]))
            # Compare the actual pair-energy contribution, which avoids an
            # arbitrary scale when signed face terms nearly cancel.
            factor = float(EPS_VALUES[i] * EPS_VALUES[j] * M_VALUES[i] * M_VALUES[j])
            ub = factor * gb
            uf = factor * gf
            rel = abs(ub - uf) / max(abs(uf), 1e-18)
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "pair": f"{i + 1}-{j + 1}",
                    "U_base_J_unscaled_lambda": ub,
                    "U_fine_J_unscaled_lambda": uf,
                    "relative_difference": rel,
                }
            )
    df = pd.DataFrame(rows)
    maxrel = float(df.relative_difference.max()) if len(df) else np.nan
    if np.isfinite(maxrel) and maxrel > 2e-3:
        warnings.warn(
            f"Finite-cylinder quadrature audit: maximum adjacent-pair energy change "
            f"between 8x16 and 10x20 rules is {maxrel:.3e}. Consider increasing the "
            "production quadrature before final publication.",
            RuntimeWarning,
        )
    return df


def save_outputs(manifest, data, tr, release_audit, theory, bundles):
    ensure_output_dirs()
    manifest.to_csv(
        CSV_DIR / "spacing_input_manifest.csv", index=False, encoding="utf-8-sig"
    )
    release_audit.to_csv(
        CSV_DIR / "spacing_release_time_audit.csv", index=False, encoding="utf-8-sig"
    )

    qdf = quality_table(data, tr)
    rdf = release_state_table(data, tr)
    tfreq, teq, tmodes = theory_tables(theory)
    edf = experimental_modal_table(bundles, theory)
    bdf = bandwidth_table(bundles, theory)
    msdf = experimental_mode_shape_table(bundles, theory)
    ogdf = observation_geometry_audit(data, theory)
    qcdf = finite_cylinder_quadrature_audit(theory)

    qdf.to_csv(CSV_DIR / "spacing_data_quality.csv", index=False, encoding="utf-8-sig")
    rdf.to_csv(
        CSV_DIR / "spacing_release_state_observation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    tfreq.to_csv(
        CSV_DIR / "spacing_theory_modal_frequencies.csv",
        index=False,
        encoding="utf-8-sig",
    )
    teq.to_csv(
        CSV_DIR / "spacing_theory_equilibria.csv", index=False, encoding="utf-8-sig"
    )
    tmodes.to_csv(
        CSV_DIR / "spacing_theory_mode_shapes.csv", index=False, encoding="utf-8-sig"
    )
    edf.to_csv(
        CSV_DIR / "spacing_experimental_modal_frequencies.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bdf.to_csv(
        CSV_DIR / "spacing_bandwidth_summary.csv", index=False, encoding="utf-8-sig"
    )
    msdf.to_csv(
        CSV_DIR / "spacing_mode_shape_comparison.csv", index=False, encoding="utf-8-sig"
    )
    ogdf.to_csv(
        CSV_DIR / "spacing_observation_geometry_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    qcdf.to_csv(
        CSV_DIR / "spacing_finite_cylinder_quadrature_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    near_rows = []
    mac_rows = []
    for a in SPACINGS:
        B = bundles[a]
        for isol, z in enumerate(B.best["all_solutions"]):
            if z["rms"] <= 1.01 * B.best["rms"]:
                ff = z["freq"][z["assignment"]]
                for n, f in enumerate(ff, 1):
                    near_rows.append(
                        {
                            "spacing_mm": a * 1000,
                            "solution": isol,
                            "mode": n,
                            "frequency_Hz": float(f),
                            "joint_RMS_deg": float(z["rms"]),
                        }
                    )
        mac = B.best["mac"]
        for p in range(N):
            for q in range(N):
                mac_rows.append(
                    {
                        "spacing_mm": a * 1000,
                        "theory_mode": p + 1,
                        "experimental_spectral_mode": q + 1,
                        "complex_MAC": float(mac[p, q]),
                    }
                )

    pd.DataFrame(near_rows).to_csv(
        CSV_DIR / "spacing_modal_near_optima.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(mac_rows).to_csv(
        CSV_DIR / "spacing_mac_matrices.csv", index=False, encoding="utf-8-sig"
    )

    f0_damped = math.sqrt(max(K_G / I_EFF - BETA**2, 0.0)) / (2 * np.pi)
    with (CSV_DIR / "spacing_summary.txt").open("w", encoding="utf-8") as f:
        f.write("N=5 spacing sweep: 40/60/70/80 mm\n")
        f.write("Historical unlabelled files are assigned to a=60 mm.\n")
        f.write(
            f"lambda_transfer_from_N3 = {LAMBDA_TRANSFER:.9f} [fixed; not refitted]\n"
        )
        f.write(f"isolated_damped_frequency_Hz = {f0_damped:.9f}\n")
        f.write(
            "Primary experimental modal fit uses raw centered Tracker angle on original timestamps.\n"
        )
        f.write("No bootstrap confidence interval is computed or plotted.\n")
        f.write(
            "SG modal fit and near-optimum multistart spread are deterministic sensitivity audits.\n"
        )
        f.write(
            "Theory uses all ten finite-cylinder pair interactions and the solved equilibrium.\n"
        )
        f.write(
            "A common measured damping beta is used for all modal envelopes; this is an explicit proportional-damping approximation.\n"
        )
        f.write(
            "Complex MAC is conditional on the stated fixed-origin Tracker observation Jacobian; see spacing_observation_geometry_audit.csv.\n"
        )
        f.write(
            "Production finite-cylinder quadrature is 8x16 per face; see spacing_finite_cylinder_quadrature_audit.csv for a 10x20 cross-check.\n\n"
        )
        for a in SPACINGS:
            B = bundles[a]
            fe = B.best["freq_theory_order"]
            fs = B.best_sg["freq_theory_order"]
            ft = theory[a]["transfer"].freq_damped
            fi = theory[a]["independent"].freq_damped
            f.write(f"a={a * 1000:.0f} mm\n")
            f.write(f"  release_time_s = {tr[a]:.9f}\n")
            f.write(
                "  experimental raw f [Hz] = " + np.array2string(fe, precision=6) + "\n"
            )
            f.write(
                "  SG sensitivity f [Hz] = " + np.array2string(fs, precision=6) + "\n"
            )
            f.write(
                "  transfer theory f [Hz] = " + np.array2string(ft, precision=6) + "\n"
            )
            f.write(
                "  independent theory f [Hz] = "
                + np.array2string(fi, precision=6)
                + "\n"
            )
            f.write(
                "  transfer error [%] = "
                + np.array2string(100 * (ft - fe) / fe, precision=3)
                + "\n"
            )
            f.write(
                "  assigned complex MAC = "
                + np.array2string(B.best["mac_assigned"], precision=4)
                + "\n"
            )
            f.write(f"  joint raw RMS [deg] = {B.best['rms']:.6f}\n")
            f.write(
                f"  modal window after release [s] = [{B.window[0]:.6f},{B.window[1]:.6f}]\n"
            )
            f.write(f"  near-optimum solutions = {B.best['n_near']}\n")
            f.write(
                "  near-optimum half-spans [mHz] = "
                + np.array2string(
                    500 * (B.best["near_max"] - B.best["near_min"]), precision=3
                )
                + "\n\n"
            )

    return qdf, rdf, tfreq, teq, edf, bdf, msdf


# 9. FIGURES — QUANTITATIVE INFERENCE NEVER DEPENDS ON THESE INTERPOLATIONS


def _visual_grid_for_spacing(
    data, tr, a: float, tmax: float = EARLY_TMAX, nx: int = 900
):
    tgrid = np.linspace(0.0, tmax, nx)
    Z = np.full((N, nx), np.nan, float)
    for ii, s in enumerate(SITE_ORDER):
        ch = data[a][s]
        d = ch.df
        tt = d.t.to_numpy(float) - tr[a]
        yy = d.eta_sg_deg.to_numpy(float)
        for i0, i1 in contiguous_segments(tt, ch.dt_med):
            if i1 - i0 < 2:
                continue
            xs = tt[i0:i1]
            ys = yy[i0:i1]
            m = (tgrid >= xs[0]) & (tgrid <= xs[-1])
            if np.any(m):
                Z[ii, m] = np.interp(tgrid[m], xs, ys)
    return tgrid, Z


def figure_response_heatmaps(data, tr):
    # Dedicated colorbar column: the earlier shared-colorbar call overlapped the
    # rightmost ~0.5 s of panels (b) and (d), which is not acceptable for data figures.
    fig = plt.figure(figsize=(7.25, 4.78))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.052], wspace=0.20, hspace=0.27)
    axs = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    cax = fig.add_subplot(gs[:, 2])
    vmax = 12.0
    cmap = mpl.colormaps["RdBu_r"].copy()
    # NaN means "no recorded data", not zero.  Zero in RdBu_r is nearly white,
    # so missing samples use a distinct light gray.
    cmap.set_bad("0.88")
    im = None
    for k, a in enumerate(SPACINGS):
        ax = axs[k]
        tt, Z = _visual_grid_for_spacing(data, tr, a)
        im = ax.imshow(
            np.ma.masked_invalid(Z),
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            extent=[tt[0], tt[-1], 0.5, 5.5],
            interpolation="nearest",
        )
        ax.set_xlim(0, EARLY_TMAX)
        ax.set_yticks(SITE_ORDER)
        ax.set_title(rf"$a={int(a * 1000)}\,$mm", pad=3)
        panel_label(ax, f"({chr(97 + k)})", x=-0.08, y=1.04)
        clean_axes(ax)
        if k < 2:
            ax.tick_params(labelbottom=False)
        if k % 2 == 1:
            ax.tick_params(labelleft=False)
    axs[2].set_xlabel(r"$t-t_r$ (s)")
    axs[3].set_xlabel(r"$t-t_r$ (s)")
    axs[0].set_ylabel("Pendulum index")
    axs[2].set_ylabel("Pendulum index")
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(r"Centered Tracker observation $\eta_i$ (deg)", labelpad=8)
    fig.text(
        0.50,
        0.018,
        r"Light gray denotes missing Tracker samples; heatmap interpolation is visualization-only; color scale is clipped at $\pm 12^\circ$.",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color="0.35",
    )
    fig.subplots_adjust(left=0.095, right=0.945, bottom=0.145, top=0.94)
    save_fig(fig, MAIN_DIR, "spacing_early_response_heatmaps")


def figure_modal_branches_bandwidth(bundles, theory):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.25, 3.18), gridspec_kw={"width_ratios": [1.42, 1.0]}
    )
    x = SPACING_MM

    # Independent prediction deliberately subdued.
    for n in range(N):
        fi = np.array([theory[a]["independent"].freq_damped[n] for a in SPACINGS])
        ax1.plot(x, fi, "--", color=RAW_COLOR, lw=0.9, alpha=0.9, zorder=1)

    for n, c in enumerate(MODE_COLORS):
        ft = np.array([theory[a]["transfer"].freq_damped[n] for a in SPACINGS])
        fe = np.array([bundles[a].best["freq_theory_order"][n] for a in SPACINGS])
        ax1.plot(x, ft, "-", color=c, lw=1.45, zorder=2)
        ax1.plot(
            x,
            fe,
            "o",
            ms=4.4,
            mfc="white",
            mec=c,
            mew=1.15,
            linestyle="none",
            zorder=3,
        )
        # Compact branch number at the final spacing removes ambiguity about
        # which color corresponds to which normal mode.
        ax1.annotate(
            str(n + 1),
            xy=(x[-1], ft[-1]),
            xytext=(-7, 5 if n else -8),
            textcoords="offset points",
            color=c,
            fontsize=7.0,
            ha="right",
            va="center",
            clip_on=True,
        )

    f0 = math.sqrt(max(K_G / I_EFF - BETA**2, 0.0)) / (2 * np.pi)
    ax1.axhline(f0, color="0.35", lw=0.8, ls=":", zorder=0)
    ax1.set_xlabel("Pivot spacing $a$ (mm)")
    ax1.set_ylabel("Frequency (Hz)")
    ax1.set_xticks(SPACING_MM)
    panel_label(ax1, "(a)", x=-0.08)
    clean_axes(ax1)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            mfc="white",
            mec="0.25",
            color="none",
            label="Experiment: joint raw fit",
        ),
        Line2D(
            [0],
            [0],
            color="0.2",
            lw=1.4,
            label=rf"Fixed transfer, $\lambda_m={LAMBDA_TRANSFER:.6f}$",
        ),
        Line2D(
            [0],
            [0],
            color=RAW_COLOR,
            lw=1.0,
            ls="--",
            label=r"Independent field calibration, $\lambda_m=1$",
        ),
        Line2D(
            [0], [0], color="0.35", lw=0.8, ls=":", label="Isolated damped pendulum"
        ),
    ]
    ax1.legend(handles=handles, frameon=False, loc="upper right", fontsize=7.2)

    be = np.array([np.ptp(bundles[a].best["freq_theory_order"]) for a in SPACINGS])
    bt = np.array([np.ptp(theory[a]["transfer"].freq_damped) for a in SPACINGS])
    bi = np.array([np.ptp(theory[a]["independent"].freq_damped) for a in SPACINGS])
    ax2.plot(x, be, "o-", mfc="white", color="0.20", label="Experiment")
    ax2.plot(x, bt, "s-", mfc="white", color="0.45", label="Fixed transfer")
    ax2.plot(x, bi, "^--", mfc="white", color="0.68", label="Independent")
    ax2.set_xticks(x)
    ax2.set_xlabel("Pivot spacing $a$ (mm)")
    ax2.set_ylabel(r"Modal bandwidth $f_{\max}-f_{\min}$ (Hz)")
    panel_label(ax2, "(b)", x=-0.11)
    clean_axes(ax2)
    ax2.legend(frameon=False, loc="upper right", fontsize=7.5)

    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.18, top=0.95, wspace=0.31)
    save_fig(fig, MAIN_DIR, "spacing_modal_branches_bandwidth")


def figure_model_error_mac(bundles, theory):
    # The frequency-error colorbar belongs to panel (a), not to the MAC panel.
    # It is therefore placed immediately to the right of (a), while panel (b)
    # is shifted further right to prevent any label collision.
    fig = plt.figure(figsize=(7.35, 3.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 0.075, 1.00], wspace=0.44)
    ax1 = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    E = np.empty((N, len(SPACINGS)))
    for j, a in enumerate(SPACINGS):
        fe = bundles[a].best["freq_theory_order"]
        ft = theory[a]["transfer"].freq_damped
        E[:, j] = 100 * (ft - fe) / fe
    lim = max(5.0, float(np.nanmax(np.abs(E))))

    # Categorical x positions are used deliberately.  The earlier imshow extent
    # treated 40/60/70/80 mm as uniform image cells but placed text at physical
    # x values, so the annotations and cells were not registered.
    im = ax1.imshow(
        E,
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-lim,
        vmax=lim,
        extent=[0.5, 4.5, 0.5, 5.5],
        interpolation="nearest",
    )
    ax1.set_xticks(np.arange(1, len(SPACINGS) + 1))
    ax1.set_xticklabels([str(int(x)) for x in SPACING_MM])
    ax1.set_yticks(SITE_ORDER)
    ax1.set_yticklabels([f"Mode {n}" for n in SITE_ORDER])
    ax1.set_xlabel("Pivot spacing $a$ (mm)")
    ax1.set_ylabel("Mode")
    for i in range(N):
        for j in range(len(SPACINGS)):
            val = E[i, j]
            ax1.text(
                j + 1,
                i + 1,
                f"{val:+.1f}%",
                ha="center",
                va="center",
                fontsize=7.1,
                color="white" if abs(val) > 0.62 * lim else "0.15",
            )
    panel_label(ax1, "(a)", x=-0.11)

    meanmac = np.array([np.mean(bundles[a].best["mac_assigned"]) for a in SPACINGS])
    minmac = np.array([np.min(bundles[a].best["mac_assigned"]) for a in SPACINGS])
    ax2.plot(SPACING_MM, meanmac, "-o", mfc="white", label="Mean assigned MAC")
    ax2.plot(SPACING_MM, minmac, "-s", mfc="white", label="Minimum assigned MAC")
    ax2.axhline(MIN_MAC_WARN, lw=0.8, ls=":", color="0.5")
    ax2.text(
        SPACING_MM[0],
        MIN_MAC_WARN + 0.008,
        "audit threshold",
        fontsize=6.8,
        color="0.4",
        ha="left",
        va="bottom",
    )
    ax2.set_ylim(max(0.0, min(minmac) - 0.08), 1.01)
    ax2.set_xticks(SPACING_MM)
    ax2.set_xlabel("Pivot spacing $a$ (mm)")
    ax2.set_ylabel("Conditional complex MAC")
    panel_label(ax2, "(b)", x=-0.11)
    clean_axes(ax2)
    ax2.legend(frameon=False, loc="lower left", fontsize=7.4)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Fixed-transfer frequency error (%)", labelpad=5)
    cb.ax.yaxis.set_label_position("left")
    cb.ax.yaxis.tick_right()
    cb.ax.tick_params(left=False, right=True, labelleft=False, labelright=True)
    fig.subplots_adjust(left=0.090, right=0.985, bottom=0.18, top=0.95)
    save_fig(fig, MAIN_DIR, "spacing_model_error_mac")


def figure_lomb_spectra(bundles):
    """supplementary data-only spectral audit of the joint modal fit."""
    fig, axs = plt.subplots(2, 2, figsize=(7.10, 4.85), sharex=True, sharey=True)
    axs = axs.ravel()
    for k, a in enumerate(SPACINGS):
        ax = axs[k]
        fsp = bundles[a].best["spectrum_f"]
        P = bundles[a].best["spectrum_P"]
        ax.plot(fsp, P, lw=1.0, color="0.20")
        ff = bundles[a].best["freq_theory_order"]
        for n, (f, c) in enumerate(zip(ff, MODE_COLORS), 1):
            ax.axvline(f, color=c, lw=0.85, ls="--", alpha=0.95)
            yp = float(np.interp(f, fsp, P))
            ax.plot([f], [yp], "o", ms=3.3, mfc="white", mec=c, mew=0.9)
        ax.set_xlim(0.9, 3.6)
        ax.set_ylim(0, 1.03)
        ax.set_title(rf"$a={int(a * 1000)}\,$mm", pad=3)
        panel_label(ax, f"({chr(97 + k)})", x=-0.08)
        clean_axes(ax)
    fig.supxlabel("Frequency (Hz)", y=0.045, fontsize=9.5)
    fig.supylabel("Mean normalized Lomb\u2013Scargle power", x=0.025, fontsize=9.5)
    fig.text(
        0.50,
        0.965,
        "Dashed lines: frequencies from the joint time-domain modal fit",
        ha="center",
        va="top",
        fontsize=7.3,
        color="0.30",
    )
    fig.subplots_adjust(
        left=0.105, right=0.985, bottom=0.12, top=0.90, wspace=0.22, hspace=0.28
    )
    save_fig(fig, SUPP_DIR, "spacing_combined_lomb_modal_audit")


def figure_raw_sg_sensitivity(bundles):
    """Raw-vs-SG deterministic processing-sensitivity figure; no CI is implied."""
    fig, axs = plt.subplots(2, 2, figsize=(7.10, 4.85), sharex=True, sharey=True)
    axs = axs.ravel()
    for k, a in enumerate(SPACINGS):
        ax = axs[k]
        fr = bundles[a].best["freq_theory_order"]
        fs = bundles[a].best_sg["freq_theory_order"]
        modes = np.arange(1, N + 1)
        ax.plot(modes - 0.045, fr, "o", ms=4.2, mfc="white", label="Raw primary fit")
        ax.plot(modes + 0.045, fs, "s", ms=4.0, mfc="white", label="SG-processed fit")
        # Light connectors make processing shifts visible without suggesting an uncertainty interval.
        for x0, y0, y1 in zip(modes, fr, fs):
            ax.plot([x0 - 0.02, x0 + 0.02], [y0, y1], color="0.75", lw=0.6, zorder=0)
        ax.set_xticks(modes)
        ax.set_title(rf"$a={int(a * 1000)}\,$mm", pad=3)
        panel_label(ax, f"({chr(97 + k)})", x=-0.08)
        clean_axes(ax)
    fig.supxlabel("Mode", y=0.045, fontsize=9.5)
    fig.supylabel("Frequency (Hz)", x=0.028, fontsize=9.5)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.995),
        ncol=2,
        fontsize=7.5,
    )
    fig.subplots_adjust(
        left=0.11, right=0.985, bottom=0.12, top=0.90, wspace=0.22, hspace=0.28
    )
    save_fig(fig, SUPP_DIR, "chain_five_raw_vs_sg_frequency_sensitivity")


def figure_mac_matrices(bundles):
    fig = plt.figure(figsize=(7.20, 5.40))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.065], wspace=0.27, hspace=0.27)
    axs = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    cax = fig.add_subplot(gs[:, 2])
    im = None
    for k, a in enumerate(SPACINGS):
        ax = axs[k]
        M = bundles[a].best["mac"]
        im = ax.imshow(
            M,
            origin="lower",
            vmin=0,
            vmax=1,
            cmap="viridis",
            extent=[0.5, 5.5, 0.5, 5.5],
            interpolation="nearest",
        )
        ax.set_xticks(SITE_ORDER)
        ax.set_yticks(SITE_ORDER)
        ax.set_title(rf"$a={int(a * 1000)}\,$mm", pad=3)
        for i in range(N):
            for j in range(N):
                ax.text(
                    j + 1,
                    i + 1,
                    f"{M[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if M[i, j] < 0.45 else "black",
                )
        panel_label(ax, f"({chr(97 + k)})", x=-0.10)
    fig.supxlabel("Experimental complex mode", y=0.045, fontsize=9.5)
    fig.supylabel("Theory mode", x=0.025, fontsize=9.5)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Conditional complex MAC", labelpad=7)
    fig.subplots_adjust(left=0.105, right=0.925, bottom=0.115, top=0.95)
    save_fig(fig, SUPP_DIR, "spacing_mac_matrices")


def figure_mode_shapes(bundles, theory):
    for a in SPACINGS:
        fig, axs = plt.subplots(1, N, figsize=(7.30, 2.92), sharey=True)
        C = bundles[a].best["complex_modes_theory_order"]
        T = theory[a]["transfer"].modes_observation.astype(complex)
        x = np.arange(1, N + 1)
        show_imag = False
        for n, ax in enumerate(axs):
            phase = np.angle(np.vdot(T[:, n], C[:, n]))
            ce = C[:, n] * np.exp(-1j * phase)
            th = T[:, n].real
            scale = max(
                np.max(np.abs(th)),
                np.max(np.abs(ce.real)),
                np.max(np.abs(ce.imag)),
                1e-12,
            )
            th = th / scale
            ce = ce / scale
            ax.plot(x, th, "-o", mfc="white", lw=1.1, label="Theory")
            ax.plot(x, ce.real, "--s", mfc="white", lw=1.0, label="Experiment Re")
            if np.max(np.abs(ce.imag)) > 0.05:
                show_imag = True
                ax.plot(x, ce.imag, ":", lw=0.9, label="Experiment Im")
            ax.axhline(0, color="0.75", lw=0.6)
            ax.set_xticks(x)
            ax.set_ylim(-1.08, 1.08)
            ax.set_title(f"Mode {n + 1}", pad=3)
            clean_axes(ax)
            if n > 0:
                ax.tick_params(labelleft=False)

        # Explicit figure text is used instead of supylabel because some PDF backends
        # clipped the shared y-label when bbox_inches='tight'.
        fig.text(
            0.022,
            0.54,
            "Normalized observation-space mode component",
            rotation=90,
            ha="center",
            va="center",
            fontsize=9.0,
        )
        fig.text(0.53, 0.145, "Pendulum index", ha="center", va="center", fontsize=9.2)
        fig.text(
            0.53,
            0.965,
            rf"$a={int(a * 1000)}\,$mm",
            ha="center",
            va="top",
            fontsize=9.0,
        )

        handles, labels = axs[0].get_legend_handles_labels()
        if show_imag and "Experiment Im" not in labels:
            for ax in axs:
                hh, ll = ax.get_legend_handles_labels()
                if "Experiment Im" in ll:
                    handles, labels = hh, ll
                    break
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.015),
            ncol=3,
            fontsize=7.2,
        )
        fig.subplots_adjust(
            left=0.135, right=0.995, bottom=0.285, top=0.83, wspace=0.30
        )
        save_fig(fig, SUPP_DIR, f"FigS03_mode_shapes_a{int(a * 1000)}mm")


def generate_figures(data, tr, bundles, theory):
    if SKIP_FIGURES:
        print("[figures] skipped because N5_SKIP_FIGURES=1")
        return
    print("[figures] generating publication figures ...")
    figure_response_heatmaps(data, tr)
    figure_modal_branches_bandwidth(bundles, theory)
    figure_model_error_mac(bundles, theory)
    figure_lomb_spectra(bundles)
    figure_raw_sg_sensitivity(bundles)
    figure_mac_matrices(bundles)
    figure_mode_shapes(bundles, theory)


# 10. GLOBAL PHYSICS AUDIT / REPORTING


def global_physics_audit(theory, bundles):
    rows = []
    for a in SPACINGS:
        for name in ("independent", "transfer"):
            T = theory[a][name]
            rows.append(
                {
                    "spacing_mm": a * 1000,
                    "model": name,
                    "stable_all_omega2_positive": bool(np.all(T.eig_omega2 > 0)),
                    "min_clearance_mm": T.min_clearance_eq_m * 1000,
                    "gradient_inf_Nm_per_rad": T.eq_grad_inf,
                    "hessian_step_rel_change": T.hessian_step_rel_change,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(
        CSV_DIR / "spacing_global_physics_audit.csv", index=False, encoding="utf-8-sig"
    )

    # Trend diagnostic only — never constrain the experimental estimator to be monotonic.
    bw_t = np.array([np.ptp(theory[a]["transfer"].freq_damped) for a in SPACINGS])
    if np.any(np.diff(bw_t) > 1e-4):
        warnings.warn(
            "Fixed-transfer model modal bandwidth is not monotonically decreasing with spacing. "
            "Inspect finite-size geometry/equilibrium; this is a diagnostic, not a forced constraint.",
            RuntimeWarning,
        )
    return df


def print_summary(edf, bdf, tr):
    print("\n" + "=" * 96)
    print("FINAL N=5 SPACING-SWEEP SUMMARY")
    print("=" * 96)
    print("Release times:")
    for a in SPACINGS:
        print(f"  a={a * 1000:.0f} mm: t_r={tr[a]:.6f} s ({release_source(a)})")

    print("\nExperimental raw modal frequencies [Hz]:")
    piv = edf.pivot(index="spacing_mm", columns="mode", values="f_exp_raw_Hz")
    print(piv.round(6).to_string())

    print("\nFixed-transfer model relative errors [%]:")
    piv = edf.pivot(index="spacing_mm", columns="mode", values="transfer_error_pct")
    print(piv.round(3).to_string())

    print("\nBandwidth / MAC summary:")
    cols = [
        "spacing_mm",
        "experimental_raw_bandwidth_Hz",
        "transfer_bandwidth_Hz",
        "mean_MAC_raw",
        "min_MAC_raw",
        "joint_raw_RMS_deg",
        "n_near_optimum_solutions",
    ]
    print(bdf[cols].round(6).to_string(index=False))

    f0 = math.sqrt(max(K_G / I_EFF - BETA**2, 0.0)) / (2 * np.pi)
    print(f"\nIsolated damped pendulum sanity frequency: {f0:.6f} Hz")
    print(f"Output root: {OUT_ROOT}")
    print("lambda_m was NOT refitted to any spacing dataset.")


# 11. MAIN


def main():
    ensure_output_dirs()
    print("=" * 96)
    print("N=5 SPACING SWEEP: 40 / 60 / 70 / 80 mm")
    print("Exact finite-cylinder theory + raw ragged-time five-channel modal analysis")
    print("=" * 96)
    print(f"Authoritative Windows data folder: {DATA_DIR}")
    print("Historical unmarked '5个摆摆动视频...' files are assigned to a=60 mm.")
    if QUICK:
        print(
            "WARNING: QUICK mode reduces multistart counts and PNG DPI; use production mode for final numbers."
        )

    manifest = audit_input_manifest()
    manifest.to_csv(
        CSV_DIR / "spacing_input_manifest.csv", index=False, encoding="utf-8-sig"
    )

    data = load_all_data()
    tr = release_times(data)
    ra = release_audit_table(data, tr)
    ra.to_csv(
        CSV_DIR / "spacing_release_time_audit.csv", index=False, encoding="utf-8-sig"
    )
    print(
        "[release] " + ", ".join(f"{int(a * 1000)} mm: {tr[a]:.6f} s" for a in SPACINGS)
    )

    if "--audit-only" in sys.argv:
        print("\nInput manifest:")
        print(
            manifest[
                ["spacing_mm", "site", "file", "n_rows", "t_min_s", "t_max_s"]
            ].to_string(index=False)
        )
        print("\nRelease audit:")
        print(ra.to_string(index=False))
        print(
            "\nAUDIT-ONLY completed successfully; no finite-cylinder theory was evaluated."
        )
        return

    theory = build_theory()
    bundles = identify_all_modes(data, tr, theory)
    qdf, rdf, tfreq, teq, edf, bdf, msdf = save_outputs(
        manifest, data, tr, ra, theory, bundles
    )
    global_physics_audit(theory, bundles)
    generate_figures(data, tr, bundles, theory)
    print_summary(edf, bdf, tr)


if __name__ == "__main__":
    main()
