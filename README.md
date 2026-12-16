# Magnetic Pendulum Chains

Experimental and numerical investigation of collective dynamics in finite magnetic pendulum chains with finite-cylinder magnetic interactions.

## Overview

This repository contains experimental data and Python implementations for the study of non-contact magnetic pendulum chains.

- Magnetic field measurements and finite-cylinder field fitting.
- Magnetization and magnetic moment estimation.
- Single-pendulum damping calibration.
- Pairwise magnetic interactions and equilibrium configurations.
- Hessian-based normal mode analysis.
- Experimental frequency and mode-shape identification.
- Parameter transfer across different chain lengths.
- Spacing-dependent collective dynamics.

## Repository Structure

```text
magnetic-pendulum-chain/
├── data/
│   ├── raw/
│   │   ├── experiment/
│   │   └── paper/
│   └── reference/
├── src/
│   ├── calibration/
│   ├── backends/
│   ├── workflows/
│   └── visualization/
├── project_config.py
├── requirements.txt
└── run.py
```

| Directory | Description |
| --- | --- |
| `data/raw/` | Experimental measurements |
| `data/reference/` | Reference numerical results |
| `src/calibration/` | Magnetic and mechanical parameter calibration |
| `src/backends/` | Physical models and numerical methods |
| `src/workflows/` | Computational and experimental analysis |
| `src/visualization/` | Figure generation and styling |

## Installation

Python 3.13 is recommended.

```bash
git clone https://github.com/Michael-Tech08/magnetic-pendulum-chain.git
cd magnetic-pendulum-chain
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux and macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

### Parameter Calibration

```bash
python run.py calibration
python run.py batch-field
python run.py field-maps
```

### Theoretical Calculations

```bash
python run.py theory
```

### Chain Dynamics

```bash
python run.py chain-three
python run.py chain-five
python run.py chain-seven
```

### Spacing Analysis

```bash
python run.py spacing
```

### Quick Test

```bash
python run.py calibration --quick
python run.py --help
```

## Experimental Data

- Magnetic field distributions of seven cylindrical permanent magnets.
- Single-pendulum free-decay measurements.
- Angular trajectories for chains with N = 3, 5, and 7.
- Five-pendulum trajectories at pivot spacings of 40, 60, 70, and 80 mm.

## Outputs

```text
results/
├── figures/
├── tables/
└── numerical_results/

data/processed/
logs/
```

Reference numerical results are available in `data/reference/locked_results.json`.

## Author

Michael Jia Dong Ho
