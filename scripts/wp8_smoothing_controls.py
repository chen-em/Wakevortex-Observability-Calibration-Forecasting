#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP8: smoothing, mean-shrinkage and age-only controls for physical consistency.

The controls are evaluated on the same 1879 paired samples used for calibration:
  centered 3-scan moving average (MA3),
  causal exponential smoothing (EWMA, alpha=0.5),
  shrinkage toward the training-fold mean (lambda=0.5),
  shrinkage toward the trajectory mean (lambda=0.5),
  age-only log-linear decay model (LOSO),
  global linear calibration, and the existing gated / MLP / hybrid / RF / HGB /
  symbolic calibrators.

Metrics: circulation MAE, K-J upper-bound violation, decay monotonicity
(Spearman rho between age and circulation), B-H peak-velocity MAE, P2P collapse
spread and pairwise RMS.

Outputs: results/wp8_smoothing_controls.json
         figs/fig13_smoothing_controls.pdf
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import wp3_baselines_ci as w3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
G0 = 433.9
ALPHA = 0.5
SHRINK_LAM = 0.5


def load_master():
    raw = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    d = pd.DataFrame({
        "LID": raw["LID"], "wind": num("wind"), "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"), "G_true": num("G_515_uw").abs(),
        "G_rv": num("conv rv G_515_uw").abs(), "rc": num("cr_uw"),
        "y_uw": num("y_uw"), "y_dw": num("y_dw"), "z_uw": num("z_uw"), "z_dw": num("z_dw"),
    })
    m = (np.isfinite(d.wind) & np.isfinite(d.age) & np.isfinite(d.height)
         & np.isfinite(d.G_true) & np.isfinite(d.G_rv) & (d.G_true > 0) & (d.G_rv > 0))
    d = d[m].reset_index(drop=True)
    pred = pd.read_csv(os.path.join(RES, "wp7_predictions.csv"))
    assert len(pred) == len(d)
    assert np.allclose(pred.G_true.to_numpy(), d.G_true.to_numpy())
    assert np.allclose(pred.G_rv.to_numpy(), d.G_rv.to_numpy())
    for c in ["raw", "global_linear", "physics_only", "mlp_full", "hybrid_residual",
              "gated_moe_wind", "rf_full", "hgb_full", "symbolic_oof"]:
        d[c] = pred[c].to_numpy()
    return d


def add_smoothing(d):
    d = d.copy()
    order = d.sort_values(["LID", "age"]).index
    ds = d.loc[order].copy()
    g = ds.groupby("LID")["G_rv"]
    ds["ma3"] = g.transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
    ds["ewma"] = g.transform(lambda s: s.ewm(alpha=ALPHA, adjust=False).mean())
    ds["traj_mean"] = g.transform("mean")
    ds["traj_shrink"] = SHRINK_LAM * ds["G_rv"] + (1 - SHRINK_LAM) * ds["traj_mean"]
    # global training-fold mean shrinkage and age-only model under LOSO
    global_shrink = np.zeros(len(ds))
    age_only = np.zeros(len(ds))
    wind = ds.wind.to_numpy()
    age = ds.age.to_numpy()
    y = ds.G_true.to_numpy()
    for wl in np.unique(wind):
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]
        mu = float(np.mean(ds.G_rv.to_numpy()[tr]))
        global_shrink[te] = SHRINK_LAM * ds.G_rv.to_numpy()[te] + (1 - SHRINK_LAM) * mu
        X = np.column_stack([np.ones(len(tr)), age[tr]])
        coef, *_ = np.linalg.lstsq(X, np.log(y[tr]), rcond=None)
        age_only[te] = np.exp(coef[0] + coef[1] * age[te])
    ds["global_shrink"] = global_shrink
    ds["age_only"] = age_only
    return ds.sort_index()


def collapse_metric(d, col):
    grid = np.linspace(0, 2.0, 20)
    curves = {}
    dd = d.copy()
    dd["b0"] = np.nan
    for lid, g in dd.groupby("LID"):
        g = g.sort_values("age")
        i0 = g.index[0]
        b = np.hypot(g.loc[i0, "y_uw"] - g.loc[i0, "y_dw"], g.loc[i0, "z_uw"] - g.loc[i0, "z_dw"])
        if np.isfinite(b) and b > 0:
            dd.loc[g.index, "b0"] = b
    cnt = dd.groupby("LID").size()
    dd = dd[dd.LID.isin(cnt[cnt >= 5].index)]
    for lid, g in dd.groupby("LID"):
        g = g.sort_values("age")
        age = g.age.to_numpy()
        G = g[col].to_numpy()
        b0 = g.b0.iloc[0]
        G0c = G[0]
        if G0c <= 0 or not np.isfinite(b0) or b0 <= 0:
            continue
        t0 = 2 * np.pi * b0 ** 2 / G0c
        ts = (age - age[0]) / t0
        Gs = G / G0c
        m = (ts >= 0) & (ts <= 2.0)
        if m.sum() < 3:
            continue
        ts2 = np.concatenate([[0.0], ts[m]])
        Gs2 = np.concatenate([[1.0], Gs[m]])
        u, ui = np.unique(ts2, return_index=True)
        ts2, Gs2 = ts2[ui], Gs2[ui]
        if len(ts2) < 2:
            continue
        curves[lid] = np.interp(grid, ts2, Gs2)
    if len(curves) < 3:
        return None, None, 0
    V = np.array(list(curves.values()))
    n = len(V)
    med = np.median(V, axis=0)
    dev = np.median(np.abs(V - med), axis=1)
    spread = float(np.median(dev) / np.median(med))
    s1 = np.sum(V, axis=0)
    s2 = np.sum(V ** 2, axis=0)
    ss = np.mean(n * s2 - s1 ** 2)
    pairwise = float(np.sqrt(ss / (n * (n - 1) / 2)))
    return round(spread, 4), round(pairwise, 4), int(n)


def metrics(d, col):
    y = d.G_true.to_numpy()
    pred = d[col].to_numpy()
    wind = d.wind.to_numpy()
    winds = np.unique(wind)
    pw = w3.per_wind_mae(pred, y, wind, winds)
    kj = float(np.mean(pred > G0) * 100)
    rho = float(spearmanr(d.age.to_numpy(), pred).statistic)
    vmae = float(np.mean(np.abs(pred - y) / (4 * np.pi * d.rc.to_numpy())))
    spread, pairwise, nc = collapse_metric(d, col)
    return {
        "mean_per_wind_mae": round(float(pw.mean()), 2),
        "pooled_mae": round(float(np.mean(np.abs(pred - y))), 2),
        "worst_wind_mae": round(float(pw.max()), 2),
        "kj_violation_pct": round(kj, 2),
        "monotonicity_rho": round(rho, 3),
        "bh_peak_mae_ms": round(vmae, 3),
        "collapse_spread": spread,
        "collapse_pairwise_rms": pairwise,
        "collapse_n_curves": nc,
    }


def main():
    d = add_smoothing(load_master())
    methods = ["raw", "ma3", "ewma", "traj_shrink", "global_shrink", "age_only",
               "global_linear", "physics_only", "gated_moe_wind", "mlp_full",
               "hybrid_residual", "rf_full", "hgb_full", "symbolic_oof", "G_true"]
    M = {m: metrics(d, m) for m in methods if m in d.columns}
    # true reference has zero error; compute only physical metrics
    if "G_true" in M:
        M["G_true"]["mean_per_wind_mae"] = 0.0
        M["G_true"]["pooled_mae"] = 0.0
        M["G_true"]["worst_wind_mae"] = 0.0
    report = {
        "description": "Smoothing, mean-shrinkage and age-only physical-consistency controls",
        "n_samples": int(len(d)), "kj_bound_G0_m2_s": G0,
        "smoothing_settings": {"ma_window": 3, "ma_centered": True, "ewma_alpha": ALPHA,
                               "mean_shrink_lambda": SHRINK_LAM},
        "metrics": M,
    }
    with open(os.path.join(RES, "wp8_smoothing_controls.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    make_figure(M)
    print("saved:", os.path.join(RES, "wp8_smoothing_controls.json"))


def make_figure(M):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 5.8, "xtick.labelsize": 6.8, "ytick.labelsize": 7.0,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    keys = ["raw", "ma3", "ewma", "traj_shrink", "global_shrink", "age_only",
            "global_linear", "gated_moe_wind", "mlp_full", "hybrid_residual", "rf_full", "hgb_full", "symbolic_oof"]
    labels = {"raw": "Raw", "ma3": "MA3", "ewma": "EWMA", "traj_shrink": "Traj. shrink",
              "global_shrink": "Mean shrink", "age_only": "Age only", "global_linear": "Linear",
              "gated_moe_wind": "Gated", "mlp_full": "MLP", "hybrid_residual": "Hybrid",
              "rf_full": "RF", "hgb_full": "HGB", "symbolic_oof": "Symbolic"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    for k in keys:
        if k not in M:
            continue
        ax.scatter(M[k]["mean_per_wind_mae"], M[k]["kj_violation_pct"], s=22, alpha=0.85)
        ax.annotate(labels[k], (M[k]["mean_per_wind_mae"], M[k]["kj_violation_pct"]),
                    textcoords="offset points", xytext=(3, 2), fontsize=5.0)
    ax.axhline(M["G_true"]["kj_violation_pct"], color="#555555", ls="--", lw=0.7, label="Truth ref.")
    ax.set_xlabel("Mean per-wind MAE (m$^2$/s)")
    ax.set_ylabel("K--J violation (%)")
    ax.set_title("(a) Physical consistency vs accuracy")
    ax.legend(frameon=False, loc="best")
    ax.grid(alpha=0.2, lw=0.4)
    ax = axes[1]
    for k in keys:
        if k not in M:
            continue
        ax.scatter(M[k]["mean_per_wind_mae"], M[k]["collapse_spread"], s=22, alpha=0.85)
        ax.annotate(labels[k], (M[k]["mean_per_wind_mae"], M[k]["collapse_spread"]),
                    textcoords="offset points", xytext=(3, 2), fontsize=5.0)
    ax.axhline(M["G_true"]["collapse_spread"], color="#555555", ls="--", lw=0.7)
    ax.set_xlabel("Mean per-wind MAE (m$^2$/s)")
    ax.set_ylabel("P2P collapse spread")
    ax.set_title("(b) Collapse dispersion vs accuracy")
    ax.grid(alpha=0.2, lw=0.4)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, "fig13_smoothing_controls.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()