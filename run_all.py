#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the complete analysis pipeline for the wake-vortex lidar paper.

Usage:
    python run_all.py

Place the five input CSV files in ./data/ first (see data/README.md).
Outputs are written to ./results/ and ./figs/.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "scripts")
DATA = os.path.join(ROOT, "data")

REQUIRED_DATA = [
    "0_0_labels_all.csv",
    "0_5_labels_all.csv",
    "1_0_labels_all.csv",
    "2_0_labels_all.csv",
    "labels_with_rv.csv",
]

STEPS = [
    ("WP2 semi-analytical error propagation", "wp2_error_propagation.py"),
    ("WP1 identifiability-gated envelope backtest", "wp1_envelope_backtest.py"),
    ("WP3 calibration baselines and bootstrap CIs", "wp3_baselines_ci.py"),
    ("WP4 heteroscedastic MLP ensemble and abstention", "wp4_ensemble_abstention.py"),
    ("WP5 calibrated short-horizon backtest and symbolic regression", "wp5_endtoend_symbolic.py"),
    ("WP6 controlled trajectory truncation and sampling density", "wp6_truncation.py"),
    ("WP7 physics-only, ML-only and hybrid residual calibration", "wp7_physics_hybrid.py"),
    ("WP8 smoothing, shrinkage and age-only controls", "wp8_smoothing_controls.py"),
    ("WP9 joint observability-uncertainty rejection", "wp9_joint_rejection.py"),
    ("WP10 paired trajectory bootstrap for long-horizon rules", "wp10_paired_bootstrap.py"),
    ("WP11 input-variable ablation and perturbation", "wp11_input_sensitivity.py"),
]


def main():
    missing = [f for f in REQUIRED_DATA if not os.path.exists(os.path.join(DATA, f))]
    if missing:
        print("Missing input data in ./data/:")
        for f in missing:
            print("  -", f)
        print("See data/README.md for the public dataset sources and expected filenames.")
        return 1

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    for name, script in STEPS:
        print("\n=== %s ===" % name)
        path = os.path.join(SCRIPTS, script)
        subprocess.run([sys.executable, path], cwd=ROOT, env=env, check=True)

    print("\n=== Regenerating figures ===")
    subprocess.run([sys.executable, os.path.join(ROOT, "make_figures.py")],
                   cwd=ROOT, env=env, check=True)
    print("\nDone. Outputs are in ./results/ and ./figs/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())