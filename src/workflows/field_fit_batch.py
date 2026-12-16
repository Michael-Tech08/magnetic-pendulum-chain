# -*- coding: utf-8 -*-
"""
Batch processing for magnets No. 2-7.

For each magnet:
    1. Read Br(r,z) and Bz(r,z) automatically from Excel.
    2. Fit a tilt-aware uniformly magnetized finite-cylinder model globally:
           M, z0, theta_eff
       using both Br and Bz.
    3. Fit a far-field magnetic-dipole model using the same z0 and theta_eff.
    4. At r = 0, 10, 20, 30 mm, fit only each model's amplitude for
       Bz(z) shape comparison.
    5. Create one clean 2x2 figure:
           Experiment             -> open scatter
           Uniform cylinder       -> solid curve
           Cylinder uncertainty   -> translucent band
           Magnetic dipole        -> dashed curve
       No overall title.
       Each panel shows r in cm at the upper-right.

Outputs:
    Each magnet gets its own folder.
    A combined summary folder is also generated.

Magnet geometry:
    d = 25 mm
    h = 3 mm
"""

from src.visualization.style import save_figure as export_figure

from project_config import PAPER_DATA_DIR, FIGURES_DIR

import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss

# 0. USER SETTINGS


MAGNET_FILES = [
    PAPER_DATA_DIR / "代码" / "1号磁铁磁场分布数据.xlsx",
    PAPER_DATA_DIR / "代码" / "2号磁铁磁场分布数据.xlsx",
    PAPER_DATA_DIR / "代码" / "3号磁铁磁场分布数据.xlsx",
    PAPER_DATA_DIR / "代码" / "4号磁铁磁场分布数据.xlsx",
    PAPER_DATA_DIR / "代码" / "5号磁铁磁场分布数据 x.xlsx",
    PAPER_DATA_DIR / "代码" / "6号磁铁磁场分布数据.xlsx",
    PAPER_DATA_DIR / "代码" / "7号磁铁磁场分布数据.xlsx",
]

# Magnet dimensions
D_MM = 25.0
H_MM = 3.0

# Fixed-r panels
TARGET_R_MM = [0, 10, 20, 30]

# The current workbooks contain positive component magnitudes
DATA_ARE_MAGNITUDES = True

# Tilt model
# joint_effective:
#     fit M, z0, theta from all Br+Bz data
TILT_MODE = "joint_effective"

# Parameter bounds
M_MIN_MA_PER_M = 0.001
M_MAX_MA_PER_M = 3.0

Z0_MIN_MM = 0.05
Z0_MAX_MM = 10.0

THETA_MIN_DEG = -15.0
THETA_MAX_DEG = 15.0

DIPOLE_M_MIN = 1e-8
DIPOLE_M_MAX = 10.0

# Dipole far field
FAR_FACTOR = 2.0

# Robust fitting scales, mT
GLOBAL_F_SCALE_MT = 1.0
DIPOLE_F_SCALE_MT = 0.5
LOCAL_F_SCALE_MT = 1.0

# Numerical integration
N_RHO = 48
N_PHI = 80

# Smooth theory curve
N_THEORY_POINTS = 600

# Output
PLOT_DPI = 500
SHOW_PLOTS = False

# 1. CONSTANTS


MU0 = 4.0 * np.pi * 1e-7

R = 0.5 * D_MM * 1e-3
H = H_MM * 1e-3
V = np.pi * R**2 * H

# 2. BASIC UTILITIES


def magnet_number_from_path(path):
    match = re.search(r"(\d+)号磁铁", path.name)

    if match:
        return int(match.group(1))

    match = re.search(r"(\d+)", path.stem)

    if match:
        return int(match.group(1))

    return path.stem


def normalize_text(x):
    return str(x).strip().lower().replace(" ", "")


def classify_sheet(name):
    s = normalize_text(name)

    if "bz" in s or "轴向" in s:
        return "bz"

    if "br" in s or "径向" in s:
        return "br"

    return None


def choose_component_sheets(excel_path):
    names = pd.ExcelFile(excel_path).sheet_names

    bz_candidates = [s for s in names if classify_sheet(s) == "bz"]

    br_candidates = [s for s in names if classify_sheet(s) == "br"]

    if len(bz_candidates) != 1:
        raise ValueError(
            f"{excel_path.name}: cannot uniquely identify Bz sheet.\n"
            f"Bz candidates: {bz_candidates}\n"
            f"All sheets: {names}"
        )

    if len(br_candidates) != 1:
        raise ValueError(
            f"{excel_path.name}: cannot uniquely identify Br sheet.\n"
            f"Br candidates: {br_candidates}\n"
            f"All sheets: {names}"
        )

    return (bz_candidates[0], br_candidates[0])


def parse_z_mm(label):
    """
    Parse z coordinate from headers such as:
        z=0mm (mT)
        z=0mm(mT)
        z=0(mT)
        z = 0 mm
        z=5
        z=1.5cm

    Returns z in mm, or None for a non-z column.
    """
    text = str(label).strip()

    match = re.search(r"z\s*=\s*([-+]?\d*\.?\d+)\s*(mm|cm)?", text, re.I)

    if match is None:
        return None

    value = float(match.group(1))
    unit = match.group(2)

    if unit is not None and unit.lower() == "cm":
        value *= 10.0

    return value


def detect_r_scale_to_mm(column_name):
    """
    First coordinate column is assumed to be mm unless its header says cm.
    """
    name = str(column_name).strip().lower()
    return 10.0 if "cm" in name else 1.0


def read_component_sheet(filename, sheet_name):
    """
    Robust reader for the actual magnet workbooks.

    Important:
    '-' and other non-numeric entries inside a genuine measurement cell
    are treated as missing measurements (NaN), NOT as zero and NOT as an
    instruction to delete the whole r row.

    The fitting code later uses a separate validity mask for Br and Bz.
    """
    df = pd.read_excel(filename, sheet_name=sheet_name)

    # Remove only columns that are entirely empty.
    df = df.dropna(axis=1, how="all")

    if df.shape[1] < 2:
        raise ValueError(f"{sheet_name!r}: not enough usable columns.")

    # First column = radial coordinate.
    r_scale = detect_r_scale_to_mm(df.columns[0])

    r_all_numeric = pd.to_numeric(df.iloc[:, 0], errors="coerce")

    # Footer/annotation rows with nonnumeric r are ignored.
    row_mask = r_all_numeric.notna()

    if not row_mask.any():
        raise ValueError(f"{sheet_name!r}: no numeric r rows found.")

    df_data = df.loc[row_mask].copy()

    r_mm = (
        pd.to_numeric(df_data.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        * r_scale
    )

    # Detect z data columns.
    z_columns = []
    z_values_mm = []

    for column in df.columns[1:]:
        z_value = parse_z_mm(column)

        if z_value is not None:
            z_columns.append(column)
            z_values_mm.append(z_value)

    if not z_columns:
        raise ValueError(
            f"{sheet_name!r}: no z-data columns identified.\n"
            f"Columns: {list(df.columns)}"
        )

    z_mm = np.asarray(z_values_mm, dtype=float)

    # '-' becomes NaN here and is retained as a genuine missing cell.
    field_df = df_data[z_columns].apply(pd.to_numeric, errors="coerce")

    field_mT = field_df.to_numpy(dtype=float)

    # If a whole r row has no field measurements at all, it carries no
    # information and can be removed. Partial rows are retained.
    row_has_any_data = np.any(np.isfinite(field_mT), axis=1)

    if not np.all(row_has_any_data):
        dropped = r_mm[~row_has_any_data]

        warnings.warn(
            f"{sheet_name!r}: dropping rows with no field data at "
            f"r={dropped.tolist()} mm."
        )

        r_mm = r_mm[row_has_any_data]

        field_mT = field_mT[row_has_any_data, :]

    # Sort coordinates.
    r_order = np.argsort(r_mm)

    z_order = np.argsort(z_mm)

    r_mm = r_mm[r_order]

    z_mm = z_mm[z_order]

    field_mT = field_mT[np.ix_(r_order, z_order)]

    return (r_mm, z_mm, field_mT)


def observed_value(x):
    if DATA_ARE_MAGNITUDES:
        return np.abs(x)

    return x


def metrics(obs, pred):
    obs = np.asarray(obs, dtype=float)

    pred = np.asarray(pred, dtype=float)

    residual = pred - obs

    rmse = np.sqrt(np.mean(residual**2))

    mae = np.mean(np.abs(residual))

    ss_res = np.sum(residual**2)

    ss_tot = np.sum((obs - np.mean(obs)) ** 2)

    if ss_tot <= 0:
        r2 = np.nan
    else:
        r2 = 1.0 - ss_res / ss_tot

    return (rmse, mae, r2)


def amplitude_standard_error(unit_prediction, observation, best_parameter):
    """
    Local 1-sigma uncertainty for a one-parameter amplitude fit:
        y = p * basis

    It describes fit scatter/model mismatch.
    It is not a complete experimental uncertainty budget.
    """

    unit_prediction = np.asarray(unit_prediction, dtype=float)

    observation = np.asarray(observation, dtype=float)

    residual_mT = (best_parameter * unit_prediction - observation) * 1e3

    J = unit_prediction[:, None] * 1e3

    dof = max(1, len(observation) - 1)

    s2 = np.sum(residual_mT**2) / dof

    cov = s2 * np.linalg.pinv(J.T @ J)

    return float(np.sqrt(max(cov[0, 0], 0.0)))


# 3. SENSOR TILT MODEL


def rotate_to_sensor_axes(Br_true, Bz_true, theta_rad):
    """
    Effective sensor z-axis tilt toward +r:

        Br_sensor = Br*cos(theta) - Bz*sin(theta)
        Bz_sensor = Bz*cos(theta) + Br*sin(theta)
    """

    c = np.cos(theta_rad)

    s = np.sin(theta_rad)

    Br_sensor = Br_true * c - Bz_true * s

    Bz_sensor = Bz_true * c + Br_true * s

    return (Br_sensor, Bz_sensor)


# 4. MAGNETIC DIPOLE


def dipole_field(r, z_surface, m, z0):
    Z = z_surface + z0 + H / 2.0

    s2 = r**2 + Z**2

    fac = MU0 * m / (4.0 * np.pi * s2**2.5)

    Br = fac * 3.0 * r * Z

    Bz = fac * (2.0 * Z**2 - r**2)

    return (Br, Bz)


# 5. UNIFORMLY MAGNETIZED FINITE CYLINDER


class UniformCylinderField:
    def __init__(self, radius, height, n_rho=48, n_phi=80):
        self.R = radius
        self.H = height

        xr, wr = leggauss(n_rho)

        xp, wp = leggauss(n_phi)

        rho = 0.5 * radius * (xr + 1.0)

        w_rho = 0.5 * radius * wr

        phi = np.pi * (xp + 1.0)

        w_phi = np.pi * wp

        rho2 = rho[:, None]

        phi2 = phi[None, :]

        self.xsrc = rho2 * np.cos(phi2)

        self.ysrc = rho2 * np.sin(phi2)

        self.area_w = w_rho[:, None] * w_phi[None, :] * rho2

    def _disk_field_unit_sigma(self, r, z, z_face):
        dx = r[:, None, None] - self.xsrc[None, :, :]

        dy = -self.ysrc[None, :, :]

        dz = (z - z_face)[:, None, None]

        d2 = dx**2 + dy**2 + dz**2

        if np.any(d2 <= 0):
            raise FloatingPointError("Singular integration point encountered.")

        inv_d3 = d2 ** (-1.5)

        pref = 1.0 / (4.0 * np.pi)

        Hr = pref * np.sum(dx * inv_d3 * self.area_w[None, :, :], axis=(1, 2))

        Hz = pref * np.sum(dz * inv_d3 * self.area_w[None, :, :], axis=(1, 2))

        return (Hr, Hz)

    def field(self, r, z_surface, M, z0):
        Z = z_surface + z0

        Hr_top, Hz_top = self._disk_field_unit_sigma(r, Z, 0.0)

        Hr_bottom, Hz_bottom = self._disk_field_unit_sigma(r, Z, -self.H)

        Br = MU0 * M * (Hr_top - Hr_bottom)

        Bz = MU0 * M * (Hz_top - Hz_bottom)

        return (Br, Bz)


cylinder = UniformCylinderField(R, H, N_RHO, N_PHI)

# 6. PLOT STYLE


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.dpi": 120,
        "savefig.dpi": PLOT_DPI,
    }
)

EXP_COLOR = "black"
CYL_COLOR = "#244A73"
CYL_BAND_COLOR = "#9DB7D5"
DIP_COLOR = "#A33A32"

# 7. ONE-PARAMETER AMPLITUDE FIT


def fit_amplitude(unit_prediction, observation, x0, lower, upper):
    def residual(p):
        return (p[0] * unit_prediction - observation) * 1e3

    fit = least_squares(
        residual,
        x0=np.array([x0]),
        bounds=(np.array([lower]), np.array([upper])),
        loss="soft_l1",
        f_scale=LOCAL_F_SCALE_MT,
        max_nfev=200,
    )

    return float(fit.x[0])


# 8. PROCESS ONE MAGNET


def process_one_magnet(excel_path, batch_output_dir):
    magnet_no = magnet_number_from_path(excel_path)

    magnet_name = f"magnet_{magnet_no}"

    out_dir = batch_output_dir / magnet_name

    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 86)

    print(f"PROCESSING MAGNET {magnet_no}")

    print("=" * 86)

    print(excel_path)

    if not excel_path.exists():
        raise FileNotFoundError(f"File not found:\n{excel_path}")

    sheet_bz, sheet_br = choose_component_sheets(excel_path)

    print(f"  Bz sheet: {sheet_bz}")

    print(f"  Br sheet: {sheet_br}")

    r1_mm, z1_mm, Bz_mT = read_component_sheet(excel_path, sheet_bz)

    r2_mm, z2_mm, Br_mT = read_component_sheet(excel_path, sheet_br)

    if r1_mm.shape != r2_mm.shape or not np.allclose(r1_mm, r2_mm):
        raise ValueError(f"Magnet {magnet_no}: inconsistent r coordinates.")

    if z1_mm.shape != z2_mm.shape or not np.allclose(z1_mm, z2_mm):
        raise ValueError(f"Magnet {magnet_no}: inconsistent z coordinates.")

    r_mm = r1_mm
    z_mm = z1_mm

    RR_mm, ZZ_mm = np.meshgrid(r_mm, z_mm, indexing="ij")

    r_all = RR_mm.ravel() * 1e-3

    z_all = ZZ_mm.ravel() * 1e-3

    Bz_obs = Bz_mT.ravel() * 1e-3

    Br_obs = Br_mT.ravel() * 1e-3

    # Independent validity masks are essential because the real
    # Magnet 2 workbook contains '-' in only some Br/Bz cells.
    valid_Bz = np.isfinite(Bz_obs)

    valid_Br = np.isfinite(Br_obs)

    print(f"  valid Bz values: {int(np.sum(valid_Bz))} / {len(Bz_obs)}")

    print(f"  valid Br values: {int(np.sum(valid_Br))} / {len(Br_obs)}")

    # Axis-based tilt estimate, used as initial value

    axis_matches = np.where(np.isclose(r_mm, 0.0))[0]

    if len(axis_matches) == 0:
        raise ValueError(f"Magnet {magnet_no}: r=0 data are required.")

    axis_index = int(axis_matches[0])

    axis_Br = Br_mT[axis_index, :]

    axis_Bz = Bz_mT[axis_index, :]

    axis_valid = np.isfinite(axis_Br) & np.isfinite(axis_Bz) & (np.abs(axis_Bz) > 1e-12)

    if not np.any(axis_valid):
        theta_axis_deg = 0.0
        warnings.warn(
            f"Magnet {magnet_no}: no valid paired r=0 Br/Bz values "
            "for the axis tilt initial estimate; using 0 deg."
        )
    else:
        theta_axis_samples_deg = np.degrees(
            np.arctan2(axis_Br[axis_valid], axis_Bz[axis_valid])
        )

        theta_axis_deg = float(np.median(theta_axis_samples_deg))

    # Global finite-cylinder fit:
    # M, z0, theta_eff

    CYL_LOWER = np.array([M_MIN_MA_PER_M, Z0_MIN_MM, THETA_MIN_DEG], dtype=float)

    CYL_UPPER = np.array([M_MAX_MA_PER_M, Z0_MAX_MM, THETA_MAX_DEG], dtype=float)

    def cylinder_global_residual(p):
        M = p[0] * 1e6

        z0 = p[1] * 1e-3

        theta = np.deg2rad(p[2])

        Br_true, Bz_true = cylinder.field(r_all, z_all, M, z0)

        Br_sensor, Bz_sensor = rotate_to_sensor_axes(Br_true, Bz_true, theta)

        Br_model = observed_value(Br_sensor)

        Bz_model = observed_value(Bz_sensor)

        return np.r_[
            (Br_model[valid_Br] - Br_obs[valid_Br]) * 1e3,
            (Bz_model[valid_Bz] - Bz_obs[valid_Bz]) * 1e3,
        ]

    fit_cyl = least_squares(
        cylinder_global_residual,
        x0=np.array(
            [0.30, 0.50, np.clip(theta_axis_deg, THETA_MIN_DEG, THETA_MAX_DEG)]
        ),
        bounds=(CYL_LOWER, CYL_UPPER),
        loss="soft_l1",
        f_scale=GLOBAL_F_SCALE_MT,
        max_nfev=400,
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
    )

    M_global = fit_cyl.x[0] * 1e6

    z0_global = fit_cyl.x[1] * 1e-3

    theta_global_deg = float(fit_cyl.x[2])

    theta_global = np.deg2rad(theta_global_deg)

    Br_cyl_true, Bz_cyl_true = cylinder.field(r_all, z_all, M_global, z0_global)

    Br_cyl_sensor, Bz_cyl_sensor = rotate_to_sensor_axes(
        Br_cyl_true, Bz_cyl_true, theta_global
    )

    Br_cyl_pred = observed_value(Br_cyl_sensor)

    Bz_cyl_pred = observed_value(Bz_cyl_sensor)

    cyl_rmse, cyl_mae, cyl_r2 = metrics(
        np.r_[Br_obs[valid_Br], Bz_obs[valid_Bz]],
        np.r_[Br_cyl_pred[valid_Br], Bz_cyl_pred[valid_Bz]],
    )

    # Global far-field dipole fit with same z0, theta

    center_distance = np.sqrt(r_all**2 + (z_all + z0_global + H / 2.0) ** 2)

    far_mask = center_distance >= FAR_FACTOR * R

    far_valid_Br = far_mask & valid_Br

    far_valid_Bz = far_mask & valid_Bz

    def dipole_global_residual(p):
        m = p[0]

        # Evaluate on all spatial points, then use component-specific
        # valid far-field masks.
        Br_true, Bz_true = dipole_field(r_all, z_all, m, z0_global)

        Br_sensor, Bz_sensor = rotate_to_sensor_axes(Br_true, Bz_true, theta_global)

        Br_model = observed_value(Br_sensor)

        Bz_model = observed_value(Bz_sensor)

        return np.r_[
            (Br_model[far_valid_Br] - Br_obs[far_valid_Br]) * 1e3,
            (Bz_model[far_valid_Bz] - Bz_obs[far_valid_Bz]) * 1e3,
        ]

    fit_dip = least_squares(
        dipole_global_residual,
        x0=np.array([max(M_global * V, 1e-4)]),
        bounds=(np.array([DIPOLE_M_MIN]), np.array([DIPOLE_M_MAX])),
        loss="soft_l1",
        f_scale=DIPOLE_F_SCALE_MT,
        max_nfev=300,
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )

    m_dip_global = float(fit_dip.x[0])

    M_dip_global = m_dip_global / V

    Br_dip_true, Bz_dip_true = dipole_field(r_all, z_all, m_dip_global, z0_global)

    Br_dip_sensor, Bz_dip_sensor = rotate_to_sensor_axes(
        Br_dip_true, Bz_dip_true, theta_global
    )

    Br_dip_pred = observed_value(Br_dip_sensor)

    Bz_dip_pred = observed_value(Bz_dip_sensor)

    dip_rmse, dip_mae, dip_r2 = metrics(
        np.r_[Br_obs[far_valid_Br], Bz_obs[far_valid_Bz]],
        np.r_[Br_dip_pred[far_valid_Br], Bz_dip_pred[far_valid_Bz]],
    )

    # Select r = 0, 10, 20, 30 mm

    selected_indices = []

    for target_r in TARGET_R_MM:
        matches = np.where(np.isclose(r_mm, target_r))[0]

        if len(matches) == 0:
            raise ValueError(
                f"Magnet {magnet_no}: r={target_r} mm "
                f"is not in measured r values {r_mm}."
            )

        selected_indices.append(int(matches[0]))

    # Fixed-r local shape fits

    local_results = {}
    local_rows = []

    for idx in selected_indices:
        r0_mm = float(r_mm[idx])

        r0 = r0_mm * 1e-3

        z_data = z_mm * 1e-3

        B_data_full = Bz_mT[idx, :] * 1e-3

        local_valid = np.isfinite(B_data_full)

        if np.sum(local_valid) < 3:
            raise ValueError(
                f"Magnet {magnet_no}, r={r0_mm:g} mm: fewer than 3 "
                "valid Bz(z) measurements; cannot make a stable local fit."
            )

        z_data_fit = z_data[local_valid]

        B_data = B_data_full[local_valid]

        r_vector = np.full_like(z_data_fit, r0)

        # ---- cylinder amplitude ----
        Br_unit_cyl, Bz_unit_cyl = cylinder.field(r_vector, z_data_fit, 1e6, z0_global)

        _, Bz_sensor_unit_cyl = rotate_to_sensor_axes(
            Br_unit_cyl, Bz_unit_cyl, theta_global
        )

        cyl_basis = observed_value(Bz_sensor_unit_cyl)

        M_local_MApm = fit_amplitude(
            cyl_basis, B_data, M_global / 1e6, M_MIN_MA_PER_M, M_MAX_MA_PER_M
        )

        sigma_M_local_MApm = amplitude_standard_error(cyl_basis, B_data, M_local_MApm)

        B_cyl_local = M_local_MApm * cyl_basis

        # ---- dipole amplitude ----
        Br_unit_dip, Bz_unit_dip = dipole_field(r_vector, z_data_fit, 1.0, z0_global)

        _, Bz_sensor_unit_dip = rotate_to_sensor_axes(
            Br_unit_dip, Bz_unit_dip, theta_global
        )

        dip_basis = observed_value(Bz_sensor_unit_dip)

        m_local = fit_amplitude(
            dip_basis, B_data, max(m_dip_global, 1e-5), DIPOLE_M_MIN, DIPOLE_M_MAX
        )

        B_dip_local = m_local * dip_basis

        cyl_local_rmse, cyl_local_mae, cyl_local_r2 = metrics(B_data, B_cyl_local)

        dip_local_rmse, dip_local_mae, dip_local_r2 = metrics(B_data, B_dip_local)

        # ---- smooth theory curves ----
        z_theory_mm = np.linspace(np.min(z_mm), np.max(z_mm), N_THEORY_POINTS)

        z_theory = z_theory_mm * 1e-3

        r_theory = np.full_like(z_theory, r0)

        # central cylinder
        Br_cyl_curve, Bz_cyl_curve = cylinder.field(
            r_theory, z_theory, M_local_MApm * 1e6, z0_global
        )

        _, Bz_cyl_sensor_curve = rotate_to_sensor_axes(
            Br_cyl_curve, Bz_cyl_curve, theta_global
        )

        # lower cylinder band
        M_low_MApm = max(M_local_MApm - sigma_M_local_MApm, M_MIN_MA_PER_M)

        Br_cyl_low, Bz_cyl_low = cylinder.field(
            r_theory, z_theory, M_low_MApm * 1e6, z0_global
        )

        _, Bz_cyl_sensor_low = rotate_to_sensor_axes(
            Br_cyl_low, Bz_cyl_low, theta_global
        )

        # upper cylinder band
        M_high_MApm = min(M_local_MApm + sigma_M_local_MApm, M_MAX_MA_PER_M)

        Br_cyl_high, Bz_cyl_high = cylinder.field(
            r_theory, z_theory, M_high_MApm * 1e6, z0_global
        )

        _, Bz_cyl_sensor_high = rotate_to_sensor_axes(
            Br_cyl_high, Bz_cyl_high, theta_global
        )

        # dipole
        Br_dip_curve, Bz_dip_curve = dipole_field(
            r_theory, z_theory, m_local, z0_global
        )

        _, Bz_dip_sensor_curve = rotate_to_sensor_axes(
            Br_dip_curve, Bz_dip_curve, theta_global
        )

        local_results[r0_mm] = {
            "z_theory_mm": z_theory_mm,
            "Bz_cyl_mT": observed_value(Bz_cyl_sensor_curve) * 1e3,
            "Bz_cyl_low_mT": observed_value(Bz_cyl_sensor_low) * 1e3,
            "Bz_cyl_high_mT": observed_value(Bz_cyl_sensor_high) * 1e3,
            "Bz_dip_mT": observed_value(Bz_dip_sensor_curve) * 1e3,
        }

        local_rows.append(
            {
                "magnet_no": magnet_no,
                "r_mm": r0_mm,
                "M_cylinder_kA_per_m": M_local_MApm * 1e3,
                "M_cylinder_sigma_kA_per_m": sigma_M_local_MApm * 1e3,
                "cylinder_RMSE_mT": cyl_local_rmse * 1e3,
                "cylinder_R2": cyl_local_r2,
                "m_dipole_A_m2": m_local,
                "M_dipole_kA_per_m": (m_local / V / 1e3),
                "dipole_RMSE_mT": dip_local_rmse * 1e3,
                "dipole_R2": dip_local_r2,
            }
        )

    # Create clean 2x2 figure

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))

    axes = axes.ravel()

    for ax, idx in zip(axes, selected_indices):
        r0_mm = float(r_mm[idx])

        result = local_results[r0_mm]

        # Experiment
        panel_Bz = Bz_mT[idx, :]

        panel_valid = np.isfinite(panel_Bz)

        ax.scatter(
            z_mm[panel_valid],
            panel_Bz[panel_valid],
            s=45,
            marker="o",
            facecolors="white",
            edgecolors=EXP_COLOR,
            linewidths=1.2,
            zorder=5,
        )

        # Cylinder uncertainty band
        ax.fill_between(
            result["z_theory_mm"],
            result["Bz_cyl_low_mT"],
            result["Bz_cyl_high_mT"],
            color=CYL_BAND_COLOR,
            alpha=0.32,
            linewidth=0.0,
            zorder=2,
        )

        # Cylinder central fit
        ax.plot(
            result["z_theory_mm"],
            result["Bz_cyl_mT"],
            color=CYL_COLOR,
            linestyle="-",
            linewidth=2.1,
            zorder=4,
        )

        # Dipole
        ax.plot(
            result["z_theory_mm"],
            result["Bz_dip_mT"],
            color=DIP_COLOR,
            linestyle="--",
            linewidth=1.8,
            zorder=3,
        )

        # Fixed-r label in upper-right, cm
        r0_cm = r0_mm / 10.0

        ax.text(
            0.96,
            0.93,
            rf"$r={r0_cm:g}\,\mathrm{{cm}}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10.5,
        )

        ax.minorticks_on()
        ax.grid(False)

    # Outer axis labels only
    axes[0].set_ylabel(r"$B_z^{\mathrm{meas}}$ (mT)")

    axes[2].set_ylabel(r"$B_z^{\mathrm{meas}}$ (mT)")

    axes[2].set_xlabel(r"Axial position $z$ (mm)")

    axes[3].set_xlabel(r"Axial position $z$ (mm)")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor=EXP_COLOR,
            markeredgewidth=1.2,
            markersize=6.5,
            label="Experiment",
        ),
        Line2D(
            [0],
            [0],
            color=CYL_COLOR,
            linestyle="-",
            linewidth=2.1,
            label="Uniform cylinder",
        ),
        Line2D(
            [0],
            [0],
            color=CYL_BAND_COLOR,
            linestyle="-",
            linewidth=6.0,
            alpha=0.70,
            label=r"Cylinder $1\sigma$ band",
        ),
        Line2D(
            [0],
            [0],
            color=DIP_COLOR,
            linestyle="--",
            linewidth=1.8,
            label="Magnetic dipole",
        ),
    ]

    # No figure title.
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=4,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.7,
    )

    fig.subplots_adjust(
        left=0.10, right=0.97, bottom=0.09, top=0.88, wspace=0.24, hspace=0.30
    )

    png_file = out_dir / f"magnet_{magnet_no}_Bz_fixed_r_2x2.png"

    pdf_file = out_dir / f"magnet_{magnet_no}_Bz_fixed_r_2x2.pdf"

    export_figure(fig, png_file, bbox_inches="tight")

    export_figure(fig, pdf_file, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()

    plt.close(fig)

    # Save local summary

    local_df = pd.DataFrame(local_rows)

    local_csv = out_dir / f"magnet_{magnet_no}_fixed_r_summary.csv"

    local_df.to_csv(local_csv, index=False, encoding="utf-8-sig")

    # Save smooth curves

    curve_rows = []

    for r0_mm in TARGET_R_MM:
        result = local_results[float(r0_mm)]

        for i in range(len(result["z_theory_mm"])):
            curve_rows.append(
                {
                    "magnet_no": magnet_no,
                    "r_mm": r0_mm,
                    "z_mm": result["z_theory_mm"][i],
                    "Bz_cylinder_mT": result["Bz_cyl_mT"][i],
                    "Bz_cylinder_low_mT": result["Bz_cyl_low_mT"][i],
                    "Bz_cylinder_high_mT": result["Bz_cyl_high_mT"][i],
                    "Bz_dipole_mT": result["Bz_dip_mT"][i],
                }
            )

    curves_csv = out_dir / f"magnet_{magnet_no}_smooth_curves.csv"

    pd.DataFrame(curve_rows).to_csv(curves_csv, index=False, encoding="utf-8-sig")

    # Global summary row

    global_row = {
        "magnet_no": magnet_no,
        "source_file": str(excel_path),
        "sheet_Bz": sheet_bz,
        "sheet_Br": sheet_br,
        "theta_axis_median_deg": theta_axis_deg,
        "theta_effective_deg": theta_global_deg,
        "z0_mm": z0_global * 1e3,
        "M_cylinder_kA_per_m": M_global / 1e3,
        "mu0M_cylinder_T": MU0 * M_global,
        "m_cylinder_A_m2": M_global * V,
        "cylinder_joint_RMSE_mT": cyl_rmse * 1e3,
        "cylinder_joint_R2": cyl_r2,
        "m_dipole_far_A_m2": m_dip_global,
        "M_dipole_far_kA_per_m": M_dip_global / 1e3,
        "mu0M_dipole_T": MU0 * M_dip_global,
        "dipole_far_RMSE_mT": dip_rmse * 1e3,
        "dipole_far_R2": dip_r2,
        "n_far_spatial_points": int(np.sum(far_mask)),
        "n_far_Br_values": int(np.sum(far_valid_Br)),
        "n_far_Bz_values": int(np.sum(far_valid_Bz)),
        "figure_png": str(png_file),
        "figure_pdf": str(pdf_file),
    }

    print(f"Magnet {magnet_no} completed:")

    print(f"  M_cylinder = {M_global / 1e3:.3f} kA/m")

    print(f"  theta_eff  = {theta_global_deg:.3f} deg")

    print(f"  z0         = {z0_global * 1e3:.3f} mm")

    print(f"  figure     = {png_file}")

    return (global_row, local_rows)


# 9. MAIN BATCH


def main():

    # All source files are in the same parent directory.
    # Save the batch results beside them.
    common_parent = FIGURES_DIR

    batch_output_dir = common_parent / "field_fit_batch"

    batch_output_dir.mkdir(parents=True, exist_ok=True)

    global_rows = []
    all_local_rows = []

    failed_rows = []

    for path in MAGNET_FILES:
        try:
            global_row, local_rows = process_one_magnet(path, batch_output_dir)

            global_rows.append(global_row)

            all_local_rows.extend(local_rows)

        except Exception as exc:
            warnings.warn(f"Failed to process {path.name}: {exc}")

            failed_rows.append({"file": str(path), "error": repr(exc)})

    # Combined summaries

    if global_rows:
        global_df = pd.DataFrame(global_rows).sort_values("magnet_no")

        global_summary_file = batch_output_dir / "all_magnets_global_summary.csv"

        global_df.to_csv(global_summary_file, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 86)

        print("ALL-MAGNET GLOBAL SUMMARY")

        print("=" * 86)

        display_columns = [
            "magnet_no",
            "M_cylinder_kA_per_m",
            "theta_effective_deg",
            "z0_mm",
            "cylinder_joint_R2",
            "M_dipole_far_kA_per_m",
            "dipole_far_R2",
        ]

        print(
            global_df[display_columns].to_string(
                index=False, float_format=lambda x: f"{x:.5f}"
            )
        )

    if all_local_rows:
        local_df = pd.DataFrame(all_local_rows).sort_values(["magnet_no", "r_mm"])

        local_summary_file = batch_output_dir / "all_magnets_fixed_r_summary.csv"

        local_df.to_csv(local_summary_file, index=False, encoding="utf-8-sig")

    if failed_rows:
        failed_file = batch_output_dir / "failed_files.csv"

        pd.DataFrame(failed_rows).to_csv(failed_file, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 86)

    print("BATCH COMPLETE")

    print("=" * 86)

    print(f"Output directory:\n{batch_output_dir}")

    print(f"Successful magnets: {len(global_rows)} / {len(MAGNET_FILES)}")

    if failed_rows:
        print("Some files failed. See failed_files.csv for details.")


if __name__ == "__main__":
    main()
