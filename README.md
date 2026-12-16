# Magnetic pendulum chains

Finite-cylinder magnetic fields, normal modes and experimental trajectories for chains of three, five and seven pendulums.

## Run

Use Python 3.13 in a virtual environment. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py calibration --quick
python run.py --help
```

Use `--quick` only to test the installation. For numerical comparisons, omit `--quick`. The quick five- and seven-pendulum runs use coarse angular grids and write to the same output folders as full runs. Choose a task below with `python run.py TASK`.

| Task | Analysis |
| --- | --- |
| `calibration` | Joint fit of the seven magnets and single-pendulum damping |
| `batch-field`, `field-maps` | Individual field fits and spatial field maps |
| `theory` | Pair potentials, equilibrium, modes and dispersion |
| `chain-three`, `chain-five`, `chain-seven` | Trajectories and modal comparisons |
| `spacing` | Five-pendulum measurements at 40, 60, 70 and 80 mm |

Keep file names under `data/` unchanged. Outputs go to `results/`. Chain calculations use the parameters stored in the source files. The A/B polarity measurements and their analysis for Section 6 are not included.
