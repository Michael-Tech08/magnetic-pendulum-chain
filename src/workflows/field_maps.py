# -*- coding: utf-8 -*-
"""
Magnet No. 1: split the previous three-panel field-map figure
into three independent figures with cleaner layout.

Figures produced
----------------
1. Uniformly magnetized finite cylinder: Bz(x,z)
2. Magnetic dipole approximation:        Bz(x,z)
3. Absolute difference:                  |Bz_cyl - Bz_dip|

Compared with the previous script:
- one combined figure is replaced by three separate figures
- each figure has its own optimized size and colorbar placement
- layout is cleaner and less crowded
- still uses Magnet 1 experimental data to fit M, z0, theta_eff, and m
"""

from src.visualization.style import save_figure as export_figure

from project_config import PAPER_DATA_DIR, FIGURES_DIR

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from numpy.polynomial.legendre import leggauss
from matplotlib.patches import Rectangle

# 0. USER SETTINGS


EXCEL_FILE = PAPER_DATA_DIR / "代码" / "1号磁铁磁场分布数据.xlsx"

D_MM = 25.0
H_MM = 3.0

DATA_ARE_MAGNITUDES = True
FAR_FACTOR = 2.0

M_MIN_MA_PER_M = 0.001
M_MAX_MA_PER_M = 3.0

Z0_MIN_MM = 0.05
Z0_MAX_MM = 10.0

THETA_MIN_DEG = -15.0
THETA_MAX_DEG = 15.0

DIPOLE_M_MIN = 1e-8
DIPOLE_M_MAX = 10.0

CYLINDER_F_SCALE_MT = 1.0
DIPOLE_F_SCALE_MT = 0.5

N_RHO_FIT = 48
N_PHI_FIT = 80

N_RHO_MAP = 36
N_PHI_MAP = 64

X_MIN_MM = -50.0
X_MAX_MM = 50.0

Z_MIN_MM = -35.0
Z_MAX_MM = 35.0

NX = 261
NZ = 201

MAP_BATCH_SIZE = 320

FIELD_VMAX_MT = None
ERROR_VMAX_MT = None

DPI = 500
SHOW_PLOTS = True

# 1. CONSTANTS AND OUTPUT


MU0 = 4.0 * np.pi * 1e-7

R = 0.5 * D_MM * 1e-3
H = H_MM * 1e-3
V = np.pi * R**2 * H

OUTPUT_DIR = FIGURES_DIR / "field_maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 2. EXCEL READING


def normalize_text(x):
    return str(x).strip().lower().replace(" ", "")


def classify_sheet(name):
    s = normalize_text(name)

    if "bz" in s or "轴向" in s:
        return "bz"

    if "br" in s or "径向" in s:
        return "br"

    return None


def select_sheets(excel_path):
    names = pd.ExcelFile(excel_path).sheet_names

    bz = [s for s in names if classify_sheet(s) == "bz"]
    br = [s for s in names if classify_sheet(s) == "br"]

    if len(bz) != 1 or len(br) != 1:
        raise ValueError(
            f"Cannot identify unique Br/Bz sheets.\n"
            f"All sheets: {names}\n"
            f"Bz candidates: {bz}\n"
            f"Br candidates: {br}"
        )

    return bz[0], br[0]


def parse_z_mm(label):
    match = re.search(r"z\s*=\s*([-+]?\d*\.?\d+)\s*(mm|cm)?", str(label), re.I)

    if match is None:
        return None

    value = float(match.group(1))
    unit = match.group(2)

    if unit is not None and unit.lower() == "cm":
        value *= 10.0

    return value


def read_component_sheet(filename, sheet_name):
    df = pd.read_excel(filename, sheet_name=sheet_name)

    r_numeric = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    row_mask = r_numeric.notna()
    df = df.loc[row_mask].copy()

    r_mm = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)

    z_columns = []
    z_values = []

    for col in df.columns[1:]:
        z_value = parse_z_mm(col)
        if z_value is not None:
            z_columns.append(col)
            z_values.append(z_value)

    if not z_columns:
        raise ValueError(f"No z columns found in sheet {sheet_name!r}")

    z_mm = np.asarray(z_values, dtype=float)

    field_mT = df[z_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    r_order = np.argsort(r_mm)
    z_order = np.argsort(z_mm)

    return (r_mm[r_order], z_mm[z_order], field_mT[np.ix_(r_order, z_order)])


# 3. SENSOR MODEL


def rotate_to_sensor_axes(Br_true, Bz_true, theta_rad):
    c = np.cos(theta_rad)
    s = np.sin(theta_rad)

    Br_sensor = Br_true * c - Bz_true * s
    Bz_sensor = Bz_true * c + Br_true * s

    return Br_sensor, Bz_sensor


def observed_value(x):
    if DATA_ARE_MAGNITUDES:
        return np.abs(x)
    return x


# 4. MAGNETIC DIPOLE MODEL


def dipole_field(r, z_center, m):
    s2 = r**2 + z_center**2
    s2 = np.maximum(s2, 1e-18)

    fac = MU0 * m / (4.0 * np.pi * s2**2.5)

    Br = fac * 3.0 * r * z_center
    Bz = fac * (2.0 * z_center**2 - r**2)

    return Br, Bz


# 5. UNIFORMLY MAGNETIZED FINITE CYLINDER


class UniformCylinderField:
    def __init__(self, radius, height, n_rho, n_phi):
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

    def _disk_H_unit_sigma(self, r, z, z_face):
        dx = r[:, None, None] - self.xsrc[None, :, :]
        dy = -self.ysrc[None, :, :]
        dz = (z - z_face)[:, None, None]

        d2 = dx**2 + dy**2 + dz**2
        d2 = np.maximum(d2, 1e-18)

        inv_d3 = d2 ** (-1.5)
        pref = 1.0 / (4.0 * np.pi)

        Hr = pref * np.sum(dx * inv_d3 * self.area_w[None, :, :], axis=(1, 2))
        Hz = pref * np.sum(dz * inv_d3 * self.area_w[None, :, :], axis=(1, 2))

        return Hr, Hz

    def field_centered(self, r, z_center, M):
        Hr_top, Hz_top = self._disk_H_unit_sigma(r, z_center, +self.H / 2.0)
        Hr_bottom, Hz_bottom = self._disk_H_unit_sigma(r, z_center, -self.H / 2.0)

        Hr = M * (Hr_top - Hr_bottom)
        Hz = M * (Hz_top - Hz_bottom)

        Br = MU0 * Hr
        Bz = MU0 * Hz

        inside = (r < self.R) & (np.abs(z_center) < self.H / 2.0)
        Bz = Bz.copy()
        Bz[inside] += MU0 * M

        return Br, Bz

    def field_centered_batched(self, r, z_center, M, batch_size=320):
        r = np.asarray(r, dtype=float)
        z_center = np.asarray(z_center, dtype=float)

        Br_out = np.empty_like(r)
        Bz_out = np.empty_like(r)

        for start in range(0, len(r), batch_size):
            stop = min(start + batch_size, len(r))
            Br_chunk, Bz_chunk = self.field_centered(
                r[start:stop], z_center[start:stop], M
            )
            Br_out[start:stop] = Br_chunk
            Bz_out[start:stop] = Bz_chunk

        return Br_out, Bz_out


# 6. LOAD DATA


if not EXCEL_FILE.exists():
    raise FileNotFoundError(f"Excel file not found:\n{EXCEL_FILE}")

SHEET_BZ, SHEET_BR = select_sheets(EXCEL_FILE)

r_bz_mm, z_bz_mm, Bz_mT = read_component_sheet(EXCEL_FILE, SHEET_BZ)
r_br_mm, z_br_mm, Br_mT = read_component_sheet(EXCEL_FILE, SHEET_BR)

if not np.allclose(r_bz_mm, r_br_mm):
    raise ValueError("Br and Bz sheets have different r coordinates.")

if not np.allclose(z_bz_mm, z_br_mm):
    raise ValueError("Br and Bz sheets have different z coordinates.")

r_mm = r_bz_mm
z_mm = z_bz_mm

RR_mm, ZZ_mm = np.meshgrid(r_mm, z_mm, indexing="ij")

r_obs = RR_mm.ravel() * 1e-3
z_surface_obs = ZZ_mm.ravel() * 1e-3

Br_obs = Br_mT.ravel() * 1e-3
Bz_obs = Bz_mT.ravel() * 1e-3

valid_Br = np.isfinite(Br_obs)
valid_Bz = np.isfinite(Bz_obs)

# 7. FIT FINITE CYLINDER


cylinder_fit_model = UniformCylinderField(R, H, N_RHO_FIT, N_PHI_FIT)


def cylinder_fit_residual(p):
    M = p[0] * 1e6
    z0 = p[1] * 1e-3
    theta = np.deg2rad(p[2])

    z_center = z_surface_obs + z0 + H / 2.0

    Br_true, Bz_true = cylinder_fit_model.field_centered(r_obs, z_center, M)
    Br_sensor, Bz_sensor = rotate_to_sensor_axes(Br_true, Bz_true, theta)

    Br_model = observed_value(Br_sensor)
    Bz_model = observed_value(Bz_sensor)

    return np.r_[
        (Br_model[valid_Br] - Br_obs[valid_Br]) * 1e3,
        (Bz_model[valid_Bz] - Bz_obs[valid_Bz]) * 1e3,
    ]


axis_index = int(np.argmin(np.abs(r_mm)))
axis_valid = np.isfinite(Br_mT[axis_index, :]) & np.isfinite(Bz_mT[axis_index, :])

theta0 = float(
    np.median(
        np.degrees(
            np.arctan2(Br_mT[axis_index, axis_valid], Bz_mT[axis_index, axis_valid])
        )
    )
)

fit_cyl = least_squares(
    cylinder_fit_residual,
    x0=np.array([0.30, 0.50, theta0]),
    bounds=(
        np.array([M_MIN_MA_PER_M, Z0_MIN_MM, THETA_MIN_DEG]),
        np.array([M_MAX_MA_PER_M, Z0_MAX_MM, THETA_MAX_DEG]),
    ),
    loss="soft_l1",
    f_scale=CYLINDER_F_SCALE_MT,
    max_nfev=400,
    xtol=1e-11,
    ftol=1e-11,
    gtol=1e-11,
)

M_fit = fit_cyl.x[0] * 1e6
z0_fit = fit_cyl.x[1] * 1e-3
theta_fit_deg = float(fit_cyl.x[2])
theta_fit = np.deg2rad(theta_fit_deg)

# 8. FIT FAR-FIELD DIPOLE


z_center_obs = z_surface_obs + z0_fit + H / 2.0
distance_from_center = np.sqrt(r_obs**2 + z_center_obs**2)

far_mask = distance_from_center >= FAR_FACTOR * R
far_valid_Br = far_mask & valid_Br
far_valid_Bz = far_mask & valid_Bz


def dipole_fit_residual(p):
    m = p[0]

    Br_true, Bz_true = dipole_field(r_obs, z_center_obs, m)
    Br_sensor, Bz_sensor = rotate_to_sensor_axes(Br_true, Bz_true, theta_fit)

    Br_model = observed_value(Br_sensor)
    Bz_model = observed_value(Bz_sensor)

    return np.r_[
        (Br_model[far_valid_Br] - Br_obs[far_valid_Br]) * 1e3,
        (Bz_model[far_valid_Bz] - Bz_obs[far_valid_Bz]) * 1e3,
    ]


fit_dip = least_squares(
    dipole_fit_residual,
    x0=np.array([max(M_fit * V, 1e-4)]),
    bounds=(np.array([DIPOLE_M_MIN]), np.array([DIPOLE_M_MAX])),
    loss="soft_l1",
    f_scale=DIPOLE_F_SCALE_MT,
    max_nfev=300,
    xtol=1e-12,
    ftol=1e-12,
    gtol=1e-12,
)

m_fit = float(fit_dip.x[0])
M_dip_equiv = m_fit / V

# 9. PRINT FIT PARAMETERS


print("\n" + "=" * 80)
print("MAGNET 1 FIT RESULTS")
print("=" * 80)
print(f"Finite cylinder M        = {M_fit / 1e3:.4f} kA/m")
print(f"mu0 M                    = {MU0 * M_fit:.6f} T")
print(f"Cylinder-equivalent m    = {M_fit * V:.6f} A m^2")
print(f"Probe-height offset z0   = {z0_fit * 1e3:.4f} mm")
print(f"Effective tilt theta     = {theta_fit_deg:.4f} deg")
print(f"Dipole moment m          = {m_fit:.6f} A m^2")
print(f"Dipole-equivalent M      = {M_dip_equiv / 1e3:.4f} kA/m")

# 10. BUILD FIELD MAPS


x_mm = np.linspace(X_MIN_MM, X_MAX_MM, NX)
z_map_mm = np.linspace(Z_MIN_MM, Z_MAX_MM, NZ)

XX_mm, ZZ_map_mm = np.meshgrid(x_mm, z_map_mm, indexing="xy")

r_map = np.abs(XX_mm.ravel()) * 1e-3
z_map = ZZ_map_mm.ravel() * 1e-3

cylinder_map_model = UniformCylinderField(R, H, N_RHO_MAP, N_PHI_MAP)

print("\nComputing finite-cylinder field map ...")
Br_cyl_map, Bz_cyl_map = cylinder_map_model.field_centered_batched(
    r_map, z_map, M_fit, batch_size=MAP_BATCH_SIZE
)

print("Computing dipole field map ...")
Br_dip_map, Bz_dip_map = dipole_field(r_map, z_map, m_fit)

# 11. MASK INTERIOR


inside_magnet = (np.abs(XX_mm.ravel()) < D_MM / 2.0) & (
    np.abs(ZZ_map_mm.ravel()) < H_MM / 2.0
)

Bz_cyl_map_plot = Bz_cyl_map * 1e3
Bz_dip_map_plot = Bz_dip_map * 1e3

Bz_cyl_map_plot[inside_magnet] = np.nan
Bz_dip_map_plot[inside_magnet] = np.nan

abs_error_map = np.abs(Bz_cyl_map_plot - Bz_dip_map_plot)

Bz_cyl_grid = Bz_cyl_map_plot.reshape(NZ, NX)
Bz_dip_grid = Bz_dip_map_plot.reshape(NZ, NX)
error_grid = abs_error_map.reshape(NZ, NX)

# 12. COLOR LIMITS


combined_abs = np.concatenate(
    [
        np.abs(Bz_cyl_map_plot[np.isfinite(Bz_cyl_map_plot)]),
        np.abs(Bz_dip_map_plot[np.isfinite(Bz_dip_map_plot)]),
    ]
)

if FIELD_VMAX_MT is None:
    field_vmax = float(np.percentile(combined_abs, 99.3))
else:
    field_vmax = float(FIELD_VMAX_MT)

field_vmax = max(field_vmax, 1e-6)

finite_error = error_grid[np.isfinite(error_grid)]

if ERROR_VMAX_MT is None:
    error_vmax = float(np.percentile(finite_error, 99.0))
else:
    error_vmax = float(ERROR_VMAX_MT)

error_vmax = max(error_vmax, 1e-6)

# 13. PLOT STYLE


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.dpi": 120,
        "savefig.dpi": DPI,
    }
)

# 14. DRAWING HELPERS


def add_magnet_outline(ax):
    rect = Rectangle(
        (-D_MM / 2.0, -H_MM / 2.0),
        D_MM,
        H_MM,
        facecolor="white",
        edgecolor="black",
        linestyle=(0, (5, 3)),
        linewidth=1.3,
        alpha=0.82,
        zorder=8,
    )
    ax.add_patch(rect)


def format_axes(ax):
    ax.set_xlabel(r"$x$ (mm)")
    ax.set_ylabel(r"$z$ (mm)")
    ax.set_xlim(X_MIN_MM, X_MAX_MM)
    ax.set_ylim(Z_MIN_MM, Z_MAX_MM)
    ax.set_aspect("equal", adjustable="box")
    ax.minorticks_on()

    ax.axhline(
        0.0, color="0.65", linewidth=0.7, linestyle=(0, (4, 4)), alpha=0.55, zorder=4
    )


def add_field_contours(ax, field_grid, field_vmax):
    levels = np.linspace(-field_vmax, field_vmax, 11)
    levels = levels[np.abs(levels) > 1e-12]

    ax.contour(
        XX_mm,
        ZZ_map_mm,
        field_grid,
        levels=levels,
        colors="0.28",
        linewidths=0.55,
        alpha=0.28,
    )

    ax.contour(
        XX_mm,
        ZZ_map_mm,
        field_grid,
        levels=[0.0],
        colors="0.20",
        linewidths=0.8,
        linestyles="--",
        alpha=0.55,
    )


def make_single_field_figure(
    field_grid,
    title_text,
    panel_label,
    cbar_label,
    cmap,
    vmin,
    vmax,
    levels,
    filename_base,
):
    fig, ax = plt.subplots(1, 1, figsize=(7.3, 5.4), constrained_layout=False)

    cf = ax.contourf(
        XX_mm, ZZ_map_mm, field_grid, levels=levels, cmap=cmap, extend="both"
    )

    add_field_contours(ax, field_grid, vmax)
    add_magnet_outline(ax)
    format_axes(ax)

    ax.set_title(rf"{panel_label} {title_text}", loc="left", pad=10, fontweight="bold")

    cbar = fig.colorbar(cf, ax=ax, fraction=0.050, pad=0.035)
    cbar.set_label(cbar_label)

    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.12, top=0.90)

    png_path = OUTPUT_DIR / f"{filename_base}.png"
    pdf_path = OUTPUT_DIR / f"{filename_base}.pdf"

    export_figure(fig, png_path, bbox_inches="tight")
    export_figure(fig, pdf_path, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)

    return png_path, pdf_path


def make_single_error_figure(
    error_grid, title_text, panel_label, cbar_label, cmap, vmax, levels, filename_base
):
    fig, ax = plt.subplots(1, 1, figsize=(7.3, 5.4), constrained_layout=False)

    cf = ax.contourf(
        XX_mm, ZZ_map_mm, error_grid, levels=levels, cmap=cmap, extend="max"
    )

    contour_levels = np.linspace(0.0, vmax, 8)[1:]

    ax.contour(
        XX_mm,
        ZZ_map_mm,
        error_grid,
        levels=contour_levels,
        colors="white",
        linewidths=0.55,
        alpha=0.32,
    )

    add_magnet_outline(ax)
    format_axes(ax)

    ax.set_title(rf"{panel_label} {title_text}", loc="left", pad=10, fontweight="bold")

    cbar = fig.colorbar(cf, ax=ax, fraction=0.050, pad=0.035)
    cbar.set_label(cbar_label)

    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.12, top=0.90)

    png_path = OUTPUT_DIR / f"{filename_base}.png"
    pdf_path = OUTPUT_DIR / f"{filename_base}.pdf"

    export_figure(fig, png_path, bbox_inches="tight")
    export_figure(fig, pdf_path, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)

    return png_path, pdf_path


# 15. SAVE THREE SEPARATE FIGURES


field_levels = np.linspace(-field_vmax, field_vmax, 101)
error_levels = np.linspace(0.0, error_vmax, 101)

png_a, pdf_a = make_single_field_figure(
    field_grid=Bz_cyl_grid,
    title_text=r"Uniformly magnetized cylinder $B_z$",
    panel_label="(a)",
    cbar_label=r"$B_z$ (mT)",
    cmap="RdBu_r",
    vmin=-field_vmax,
    vmax=field_vmax,
    levels=field_levels,
    filename_base="magnet1_Bz_uniform_cylinder",
)

png_b, pdf_b = make_single_field_figure(
    field_grid=Bz_dip_grid,
    title_text=r"Magnetic dipole $B_z$",
    panel_label="(b)",
    cbar_label=r"$B_z$ (mT)",
    cmap="RdBu_r",
    vmin=-field_vmax,
    vmax=field_vmax,
    levels=field_levels,
    filename_base="magnet1_Bz_magnetic_dipole",
)

png_c, pdf_c = make_single_error_figure(
    error_grid=error_grid,
    title_text=r"Absolute difference $|\Delta B_z|$",
    panel_label="(c)",
    cbar_label=r"$|B_z^{\rm cyl}-B_z^{\rm dip}|$ (mT)",
    cmap="magma",
    vmax=error_vmax,
    levels=error_levels,
    filename_base="magnet1_Bz_absolute_difference",
)

# 16. SAVE NUMERICAL DATA


map_df = pd.DataFrame(
    {
        "x_mm": XX_mm.ravel(),
        "z_mm": ZZ_map_mm.ravel(),
        "Bz_cylinder_mT": Bz_cyl_grid.ravel(),
        "Bz_dipole_mT": Bz_dip_grid.ravel(),
        "abs_difference_mT": error_grid.ravel(),
    }
)

map_csv = OUTPUT_DIR / "magnet1_bz_field_map_data.csv"
map_df.to_csv(map_csv, index=False, encoding="utf-8-sig")

fit_summary = pd.DataFrame(
    [
        {
            "M_cylinder_kA_per_m": M_fit / 1e3,
            "mu0M_cylinder_T": MU0 * M_fit,
            "m_cylinder_A_m2": M_fit * V,
            "z0_mm": z0_fit * 1e3,
            "theta_effective_deg": theta_fit_deg,
            "m_dipole_A_m2": m_fit,
            "M_dipole_equivalent_kA_per_m": M_dip_equiv / 1e3,
            "far_factor_R": FAR_FACTOR,
        }
    ]
)

fit_csv = OUTPUT_DIR / "magnet1_fit_parameters.csv"
fit_summary.to_csv(fit_csv, index=False, encoding="utf-8-sig")

# 17. FINAL PRINT


print("\n" + "=" * 80)
print("FILES SAVED")
print("=" * 80)
for p in [png_a, pdf_a, png_b, pdf_b, png_c, pdf_c, map_csv, fit_csv]:
    print(p)

print("\nDone.")
