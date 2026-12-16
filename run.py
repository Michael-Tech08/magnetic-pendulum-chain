"""Run a magnetic pendulum analysis from the project root."""
import argparse
import os
import subprocess
import sys

from project_config import PROJECT_ROOT, create_output_dirs

TASKS = {
    "calibration": "src.calibration.run_calibration",
    "batch-field": "src.workflows.field_fit_batch",
    "field-maps": "src.workflows.field_maps",
    "theory": "src.backends.cylinder_chain",
    "chain-three": "src.workflows.chain_three",
    "chain-five": "src.workflows.chain_five",
    "chain-seven": "src.workflows.chain_seven",
    "spacing": "src.workflows.spacing_analysis",
}
QUICK = {
    "chain-three": "CHAIN_THREE_QUICK",
    "chain-five": "CHAIN_FIVE_QUICK",
    "chain-seven": "CHAIN_SEVEN_QUICK",
    "spacing": "SPACING_QUICK",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--quick", action="store_true", help="Use reduced sampling where available.")
    args = parser.parse_args()
    if args.quick and args.task not in QUICK and args.task != "calibration":
        parser.error("This task has no quick mode.")
    create_output_dirs()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for task, key in QUICK.items():
        env[key] = "1" if args.quick and task == args.task else "0"
    command = [sys.executable, "-m", TASKS[args.task]]
    if args.quick and args.task == "calibration":
        command.append("--quick-profile")
    return subprocess.call(command, cwd=PROJECT_ROOT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
