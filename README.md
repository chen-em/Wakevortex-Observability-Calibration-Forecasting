# Code release: Reliable Doppler-Lidar Wake-Vortex Circulation

This package contains the analysis code and derived result files accompanying
the manuscript on Doppler-lidar wake-vortex circulation reliability,
observability, calibration, uncertainty and safe decay envelopes.

## Contents

```text
Release/
├── README.md
├── requirements.txt
├── run_all.py
├── make_figures.py
├── scripts/
│   ├── wp1_envelope_backtest.py
│   ├── wp2_error_propagation.py
│   ├── wp3_baselines_ci.py
│   ├── wp4_ensemble_abstention.py
│   ├── wp5_endtoend_symbolic.py
│   ├── wp6_truncation.py
│   ├── wp7_physics_hybrid.py
│   ├── wp8_smoothing_controls.py
│   ├── wp9_joint_rejection.py
│   ├── wp10_paired_bootstrap.py
│   └── wp11_input_sensitivity.py
├── results/                 # derived JSON/CSV results included for verification
├── figs/                    # generated publication figures
└── data/README.md           # required input files and public dataset sources
```

## Analysis pipeline

| Work package | Script | Output |
|---|---|---|
| WP2: semi-analytical range-gate averaging and observability | `scripts/wp2_error_propagation.py` | `results/wp2_error_propagation.json` |
| WP1: identifiability-gated envelope backtest | `scripts/wp1_envelope_backtest.py` | `results/wp1_envelope_backtest.json`, `wp1_envelope_rows.csv`, `figs/fig_wp1_envelope.pdf` |
| WP3: calibration baselines and bootstrap CIs | `scripts/wp3_baselines_ci.py` | `results/wp3_baselines_ci.json` |
| WP4: heteroscedastic MLP ensemble and abstention | `scripts/wp4_ensemble_abstention.py` | `results/wp4_ensemble_abstention.json`, `wp4_ensemble_predictions.csv`, `figs/fig_wp4_ensemble.pdf` |
| WP5: calibrated short-horizon backtest and symbolic regression | `scripts/wp5_endtoend_symbolic.py` | `results/wp5_endtoend_symbolic.json`, `wp5_short_horizon_rows.csv`, `wp5_symbolic_predictions.csv`, `figs/fig10_endtoend_symbolic.pdf` |
| WP6: controlled same-trajectory truncation and sampling density | `scripts/wp6_truncation.py` | `results/wp6_truncation.json`, `wp6_truncation_rows.csv`, `figs/fig11_truncation.pdf` |
| WP7: physics-only, ML-only and hybrid residual calibration | `scripts/wp7_physics_hybrid.py` | `results/wp7_physics_hybrid.json`, `wp7_predictions.csv`, `figs/fig12_physics_hybrid.pdf` |
| WP8: smoothing, shrinkage and age-only controls | `scripts/wp8_smoothing_controls.py` | `results/wp8_smoothing_controls.json`, `figs/fig13_smoothing_controls.pdf` |
| WP9: joint observability--uncertainty rejection | `scripts/wp9_joint_rejection.py` | `results/wp9_joint_rejection.json`, `wp9_joint_rows.csv`, `figs/fig14_joint_rejection.pdf` |
| WP10: paired trajectory bootstrap for long-horizon rules | `scripts/wp10_paired_bootstrap.py` | `results/wp10_paired_bootstrap.json` |
| WP11: input-variable ablation and test-time perturbation | `scripts/wp11_input_sensitivity.py` | `results/wp11_input_sensitivity.json`, `figs/fig15_input_sensitivity.pdf` |

WP4 uses a heteroscedastic MLP ensemble with the same feature-rich inputs as
the primary point calibrator (`RV, wind, age, height`). WP5 consumes the
out-of-fold predictions produced by WP4. WP7 and WP8 also consume the WP4
out-of-fold predictions; WP9 uses the saved WP4 ensemble predictions and the
WP7 observability diagnostic; WP10 resamples whole trajectories on the WP1
protocols; WP6 and WP11 use the WP1 and WP3 data-loading conventions. The
symbolic regression is a physics-guided four-term surrogate used as a
post-hoc interpretability summary, not as a replacement for the numerical
calibrator.

Structured symbolic regression result (coefficients refitted under
leave-one-wind-out; full-data expression):

\[
\Gamma_{\mathrm{corr}}=\hat{\Gamma}\exp\left(
0.4986-1.0348\times10^{-3}\hat{\Gamma}
-1.9818\times10^{-3}t_{\mathrm{age}}
-2.42\times10^{-3}\frac{\hat{\Gamma}}{h}
-0.3237\frac{w^2}{h}\right),
\]

with \(\hat{\Gamma}\) in m\(^2\)/s, age in s, height \(h\) in m and crosswind
\(w\) in m/s. The four basis terms are
`[Gamma_RV/1000, age/100, Gamma_RV/height, wind^2/height]`; mean per-wind MAE
is 18.80 m\(^2\)/s and pooled MAE is 18.15 m\(^2\)/s under leave-one-wind-out.

## Environment and run

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The full pipeline uses NumPy, pandas, SciPy, scikit-learn, matplotlib and
PyTorch. CUDA is used automatically when available; CPU execution also works.
For a quick check without rerunning the experiments, the derived JSON and CSV
outputs are already included under `results/`.

## Data

The raw datasets are public but are not bundled in this code release. See
`data/README.md` for the five required CSV files and the dataset DOIs.