#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP11: sensitivity of the feature-rich MLP to input-variable availability and error.

A. Retrain with one covariate removed (age, height, wind) under the same
   leave-one-wind-out protocol (5 seeds, 2000 epochs).
B. Keep the full model and perturb test-time age, height, wind with plausible
   errors; 20 noise draws per sample, predictions averaged over seeds per draw.
C. Set an unavailable feature to the training mean (age/height) or zero (wind)
   without retraining, representing operational fallback values.

Outputs: results/wp11_input_sensitivity.json
         figs/fig15_input_sensitivity.pdf
"""
import os
import json
import numpy as np
import pandas as pd

import wp3_baselines_ci as w3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
SEEDS = 5
EPOCHS = 2000
LR = 2e-3
WD = 1e-5
N_DRAW = 20
SEED = 123


def arrays(D):
    y = D.G_true.to_numpy(np.float64)
    x = D.G_rv.to_numpy(np.float64)
    wind = D.wind.to_numpy(np.float64)
    age = D.age.to_numpy(np.float64)
    height = D.height.to_numpy(np.float64)
    scale = float(np.max(np.abs(y)))
    ag = (age - age.mean()) / (age.std() + 1e-8)
    hz = (height - height.mean()) / (height.std() + 1e-8)
    wz = (wind - wind.mean()) / (wind.std() + 1e-8)
    Y = y / scale
    X = x / scale
    return dict(y=y, x=x, wind=wind, age=age, height=height, scale=scale,
                ag=ag, hz=hz, wz=wz, Y=Y, X=X,
                mean_age=float(age.mean()), mean_height=float(height.mean()),
                sd_age=float(age.std()), sd_height=float(height.std()),
                sd_wind=float(wind.std()))


def feat(a, age_z, h_z, w_z, use_age=True, use_height=True, use_wind=True):
    cols = [a["X"]]
    if use_age:
        cols.append(age_z)
    if use_height:
        cols.append(h_z)
    if use_wind:
        cols.append(w_z)
    return np.column_stack(cols).astype(np.float64)


def run_ablation(D, A, use_age=True, use_height=True, use_wind=True):
    y = A["y"]; wind = A["wind"]; scale = A["scale"]
    F = feat(A, A["ag"], A["hz"], A["wz"], use_age, use_height, use_wind)
    Y = A["Y"]
    P = np.zeros(len(D))
    for wl in np.unique(wind):
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]
        preds = []
        for s in range(SEEDS):
            m = w3.fit_mlp(F[tr], Y[tr], seed=s, epochs=EPOCHS, lr=LR, weight_decay=WD)
            preds.append(w3.pred_mlp(m, F[te]))
        P[te] = np.mean(preds, axis=0) * scale
    return P


def run_clean_and_perturb(D, A):
    """Train full model once per fold/seed; evaluate clean and perturbed test features.

    Predictions are averaged over seeds within each noise draw first, then the
    expected absolute error is averaged over draws (same aggregation as the
    five-seed point calibrator).
    """
    y = A["y"]; wind = A["wind"]; scale = A["scale"]
    F_full = feat(A, A["ag"], A["hz"], A["wz"])
    Y = A["Y"]
    rng = np.random.default_rng(SEED)
    scenarios = ["clean", "age_sd5", "age_sd10", "height_sd2", "height_sd5",
                 "wind_sd0.25", "wind_sd0.5", "combined", "age_at_mean",
                 "height_at_mean", "wind_at_zero"]
    noise_spec = {"age_sd5": ("age", 5.0), "age_sd10": ("age", 10.0),
                  "height_sd2": ("height", 2.0), "height_sd5": ("height", 5.0),
                  "wind_sd0.25": ("wind", 0.25), "wind_sd0.5": ("wind", 0.5)}
    err_all = {k: np.zeros(len(D)) for k in scenarios}
    for wl in np.unique(wind):
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]
        nte = len(te)
        # fixed noise draws for this fold, shared across seeds
        noise = {}
        for k, (var, sd) in noise_spec.items():
            noise[k] = rng.normal(0.0, sd, size=(N_DRAW, nte))
        comb = {
            "age": rng.normal(0.0, 5.0, size=(N_DRAW, nte)),
            "height": rng.normal(0.0, 2.0, size=(N_DRAW, nte)),
            "wind": rng.normal(0.0, 0.25, size=(N_DRAW, nte)),
        }
        # accumulate predictions over seeds: deterministic/clean have 1 draw; noise scenarios N_DRAW draws
        acc = {}
        for k in scenarios:
            nd = N_DRAW if (k in noise_spec or k == "combined") else 1
            acc[k] = np.zeros((nd, nte))
        for s in range(SEEDS):
            m = w3.fit_mlp(F_full[tr], Y[tr], seed=s, epochs=EPOCHS, lr=LR, weight_decay=WD)
            acc["clean"] += w3.pred_mlp(m, F_full[te]) * scale
            # deterministic fallbacks
            age_z = np.full(nte, (A["mean_age"] - A["age"].mean()) / A["sd_age"])
            acc["age_at_mean"] += w3.pred_mlp(m, np.column_stack([A["X"][te], age_z, A["hz"][te], A["wz"][te]]).astype(np.float64)) * scale
            h_z = np.full(nte, (A["mean_height"] - A["height"].mean()) / A["sd_height"])
            acc["height_at_mean"] += w3.pred_mlp(m, np.column_stack([A["X"][te], A["ag"][te], h_z, A["wz"][te]]).astype(np.float64)) * scale
            w_z = np.full(nte, (0.0 - A["wind"].mean()) / A["sd_wind"])
            acc["wind_at_zero"] += w3.pred_mlp(m, np.column_stack([A["X"][te], A["ag"][te], A["hz"][te], w_z]).astype(np.float64)) * scale
            # single-variable noise scenarios
            for k, (var, sd) in noise_spec.items():
                draws = np.zeros((N_DRAW, nte))
                for d in range(N_DRAW):
                    age_raw = A["age"][te].copy(); h_raw = A["height"][te].copy(); w_raw = A["wind"][te].copy()
                    if var == "age":
                        age_raw = np.clip(age_raw + noise[k][d], 0.0, None)
                    elif var == "height":
                        h_raw = np.clip(h_raw + noise[k][d], 1.0, None)
                    else:
                        w_raw = w_raw + noise[k][d]
                    age_z = (age_raw - A["age"].mean()) / A["sd_age"]
                    h_z = (h_raw - A["height"].mean()) / A["sd_height"]
                    w_z = (w_raw - A["wind"].mean()) / A["sd_wind"]
                    F = np.column_stack([A["X"][te], age_z, h_z, w_z]).astype(np.float64)
                    draws[d] = w3.pred_mlp(m, F) * scale
                acc[k] += draws
            # combined noise scenario
            draws = np.zeros((N_DRAW, nte))
            for d in range(N_DRAW):
                age_raw = np.clip(A["age"][te] + comb["age"][d], 0.0, None)
                h_raw = np.clip(A["height"][te] + comb["height"][d], 1.0, None)
                w_raw = A["wind"][te] + comb["wind"][d]
                age_z = (age_raw - A["age"].mean()) / A["sd_age"]
                h_z = (h_raw - A["height"].mean()) / A["sd_height"]
                w_z = (w_raw - A["wind"].mean()) / A["sd_wind"]
                F = np.column_stack([A["X"][te], age_z, h_z, w_z]).astype(np.float64)
                draws[d] = w3.pred_mlp(m, F) * scale
            acc["combined"] += draws
        for k in scenarios:
            pred_draw = acc[k] / SEEDS  # average seeds within each draw (or single prediction)
            err_all[k][te] = np.mean(np.abs(pred_draw - y[te]), axis=0)
    out = {}
    for k in scenarios:
        err = err_all[k]
        wind = A["wind"]; y = A["y"]
        pw = np.array([np.mean(err[wind == wl]) for wl in np.unique(wind)])
        out[k] = {
            "mean_per_wind_mae": round(float(pw.mean()), 2),
            "pooled_expected_mae": round(float(np.mean(err)), 2),
            "worst_wind_mae": round(float(pw.max()), 2),
            "per_wind_mae": [round(float(v), 2) for v in pw],
            "relative_change_vs_clean_pct": None,
        }
    clean_pw = out["clean"]["mean_per_wind_mae"]
    for k in out:
        out[k]["relative_change_vs_clean_pct"] = round((out[k]["mean_per_wind_mae"] - clean_pw) / clean_pw * 100, 1)
    return out


def main():
    D = w3.load_data()
    A = arrays(D)
    # ablations
    ablations = {}
    configs = {
        "no_age": dict(use_age=False, use_height=True, use_wind=True),
        "no_height": dict(use_age=True, use_height=False, use_wind=True),
        "no_wind": dict(use_age=True, use_height=True, use_wind=False),
        "rv_only": dict(use_age=False, use_height=False, use_wind=False),
    }
    for k, cfg in configs.items():
        P = run_ablation(D, A, **cfg)
        wind = A["wind"]; y = A["y"]
        pw = np.array([np.mean(np.abs(P[wind == wl] - y[wind == wl])) for wl in np.unique(wind)])
        ablations[k] = {
            "mean_per_wind_mae": round(float(pw.mean()), 2),
            "pooled_mae": round(float(np.mean(np.abs(P - y))), 2),
            "worst_wind_mae": round(float(pw.max()), 2),
            "per_wind_mae": [round(float(v), 2) for v in pw],
            "features": cfg,
        }
    pert = run_clean_and_perturb(D, A)
    ablations["full"] = {
        "mean_per_wind_mae": pert["clean"]["mean_per_wind_mae"],
        "pooled_mae": pert["clean"]["pooled_expected_mae"],
        "worst_wind_mae": pert["clean"]["worst_wind_mae"],
        "per_wind_mae": pert["clean"]["per_wind_mae"],
        "features": dict(use_age=True, use_height=True, use_wind=True),
    }
    base = ablations["full"]["mean_per_wind_mae"]
    for k in ablations:
        ablations[k]["relative_change_vs_full_pct"] = round((ablations[k]["mean_per_wind_mae"] - base) / base * 100, 1)
    report = {
        "description": "Input-variable availability (ablation) and test-time feature-error sensitivity of the feature-rich MLP",
        "n_samples": int(len(D)), "seeds": SEEDS, "epochs": EPOCHS, "noise_draws": N_DRAW,
        "ablation": ablations,
        "perturbation": pert,
        "notes": "Ablations retrain the MLP with the listed covariates removed. Perturbations keep the clean-trained model and add zero-mean Gaussian errors to test features (age sd 5/10 s, height sd 2/5 m, wind sd 0.25/0.5 m/s); metrics are expected MAE averaged over noise draws."
    }
    with open(os.path.join(RES, "wp11_input_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    make_figure(ablations, pert)
    print("saved:", os.path.join(RES, "wp11_input_sensitivity.json"))


def make_figure(ab, pe):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.0, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    keys = ["full", "no_age", "no_height", "no_wind", "rv_only"]
    labels = {"full": "Full", "no_age": "No age", "no_height": "No height", "no_wind": "No wind", "rv_only": "RV only"}
    vals = [ab[k]["mean_per_wind_mae"] for k in keys]
    ax = axes[0]
    ax.bar(range(len(keys)), vals, color=["#2a6f97", "#f4a261", "#f4a261", "#f4a261", "#9e9e9e"], width=0.68)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.35, "%.1f" % v, ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([labels[k] for k in keys], fontsize=6.2)
    ax.set_ylabel("Mean per-wind MAE (m$^2$/s)"); ax.set_title("(a) Feature ablation")
    ax.set_ylim(0, max(vals) * 1.16); ax.grid(axis="y", alpha=0.2, lw=0.4)
    pkeys = ["clean", "age_sd5", "age_sd10", "height_sd2", "height_sd5", "wind_sd0.25", "wind_sd0.5",
             "combined", "age_at_mean", "height_at_mean", "wind_at_zero"]
    plabels = ["Clean", "Age\n5 s", "Age\n10 s", "Height\n2 m", "Height\n5 m", "Wind\n0.25", "Wind\n0.5",
               "Combined", "Age=\nmean", "Height=\nmean", "Wind=\n0"]
    ch = [pe[k]["relative_change_vs_clean_pct"] for k in pkeys]
    ax = axes[1]
    colors = ["#2a6f97" if v <= 1 else "#c8445a" if v >= 10 else "#f4a261" for v in ch]
    ax.bar(range(len(pkeys)), ch, color=colors, width=0.7)
    for i, v in enumerate(ch):
        ax.text(i, v + 0.3, "%.0f" % v, ha="center", va="bottom", fontsize=5.0)
    ax.set_xticks(range(len(pkeys))); ax.set_xticklabels(plabels, fontsize=5.0, rotation=35, ha="right")
    ax.set_ylabel("MAE change vs clean (%)"); ax.set_title("(b) Test-time feature error / fallback")
    ax.axhline(0, color="#555555", lw=0.5)
    ax.set_ylim(min(-2, min(ch) * 1.2), max(ch) * 1.22)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, "fig15_input_sensitivity.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()