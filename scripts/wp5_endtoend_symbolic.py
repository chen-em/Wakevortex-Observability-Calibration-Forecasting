#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP5: end-to-end short-horizon envelope on calibrated lidar trajectories and
symbolic-regression surrogate for the circulation correction.

Part A -- calibrated short-horizon backtest on the DLR paired table.
Calibrated circulation and total uncertainty are taken from the WP4 ensemble.
For the 70 trajectories with at least four paired scans, the first n-1 scans
form the prefix and the last scan is the one-step-ahead suffix. Rules compared:
  raw_pt   : log-linear extrapolation of raw RV circulation
  cal_pt   : log-linear extrapolation of calibrated circulation (mu)
  cal_env  : calibrated point + 1.645 predictive std (log space)
  cal_hold : hold-last calibrated circulation (non-identifiable fallback)
This closes the chain RV -> calibrated Gamma (+ uncertainty) -> envelope on
real lidar observations, although the paired trajectories are short.

Part B -- physics-guided sparse symbolic regression under the same
leave-one-wind-out protocol. Target is log(Gamma_true / Gamma_RV); the fixed
basis contains four interpretable terms involving Gamma_RV, age, height and
wind:
    [Gamma_RV/1000, age/100, Gamma_RV/height, wind^2/height].
Coefficients are refitted by ordinary least squares in each fold, and the
reported closed-form expression is fitted on all paired samples.

Outputs: results/wp5_endtoend_symbolic.json
         results/wp5_short_horizon_rows.csv
         results/wp5_symbolic_predictions.csv
         figs/fig10_endtoend_symbolic.pdf
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

Z = 1.645
UNDER_TOL5 = 0.05
RNG = np.random.default_rng(2026)


def load_paired():
    d = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    m = (np.isfinite(num("wind")) & np.isfinite(num("vortex age uw [s]"))
         & np.isfinite(num("uw height [m]"))
         & (num("G_515_uw").abs() > 0) & (num("conv rv G_515_uw").abs() > 0))
    q = d[m].reset_index(drop=True)
    q["case"] = q["scan"].str.extract(r"^(\d+_\d+)")[0]
    q["age"] = num("vortex age uw [s]")[m].values
    q["height"] = num("uw height [m]")[m].values
    q["wind"] = num("wind")[m].values
    q["G_true"] = num("G_515_uw").abs()[m].values
    q["G_rv"] = num("conv rv G_515_uw").abs()[m].values
    p = pd.read_csv(os.path.join(RES, "wp4_ensemble_predictions.csv"))
    assert len(p) == len(q)
    assert np.allclose(p["G_true"].to_numpy(), q["G_true"].to_numpy())
    q["mu"] = p["mu"].to_numpy()
    q["sig_tot"] = np.sqrt(p["sigma_epi"].to_numpy() ** 2 + p["sigma_ale"].to_numpy() ** 2)
    return q


def fit_extrapolate(t, y, sig, t_target):
    """OLS on log(y) with predictive variance = regression + endpoint noise."""
    X = np.column_stack([np.ones(len(t)), t])
    coef, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    resid = np.log(y) - X @ coef
    s2 = float(np.sum(resid ** 2) / max(len(t) - 2, 1))
    inv = np.linalg.pinv(X.T @ X)
    x0 = np.array([1.0, t_target])
    var = max(s2 * (1.0 + float(x0 @ inv @ x0)), 1e-12)
    var += float((sig[-1] / y[-1]) ** 2)
    return float(np.exp(x0 @ coef)), float(np.sqrt(var))


def short_horizon(q):
    rows = []
    for (case, lid), g in q.groupby(["case", "LID"]):
        g = g.sort_values("age").iloc[:5]
        if len(g) < 4:
            continue
        pre, te = g.iloc[:-1], g.iloc[-1]
        t = pre["age"].to_numpy()
        if not np.isfinite(t).all() or np.ptp(t) <= 0:
            continue
        raw, _ = fit_extrapolate(t, pre["G_rv"].to_numpy(), pre["sig_tot"].to_numpy(), te["age"])
        cal, se = fit_extrapolate(t, pre["mu"].to_numpy(), pre["sig_tot"].to_numpy(), te["age"])
        rows.append({
            "case": case, "LID": int(lid), "n": len(g), "age_target": float(te["age"]),
            "G_true": float(te["G_true"]),
            "raw_pt": raw, "cal_pt": cal,
            "cal_env": float(cal * np.exp(Z * se)),
            "cal_hold": float(pre["mu"].iloc[-1]),
            "se": se,
        })
    return pd.DataFrame(rows)


def short_metrics(r, col):
    pred = r[col].to_numpy()
    yt = r["G_true"].to_numpy()
    return {
        "under5_pct": round(float(np.mean(pred < yt * (1 - UNDER_TOL5)) * 100), 1),
        "under1_pct": round(float(np.mean(pred < yt * (1 - 0.01)) * 100), 1),
        "log_mae": round(float(np.mean(np.abs(np.log(pred / yt)))), 3),
        "mean_log_margin": round(float(np.mean(np.log(pred / yt))), 3),
    }


def bootstrap_short(r, B=2000):
    n = len(r)
    out = {}
    for col in ["raw_pt", "cal_pt", "cal_env", "cal_hold"]:
        vals_u5, vals_lm = [], []
        pred = r[col].to_numpy(); yt = r["G_true"].to_numpy()
        for _ in range(B):
            idx = RNG.integers(0, n, n)
            p, y = pred[idx], yt[idx]
            vals_u5.append(np.mean(p < y * 0.95) * 100)
            vals_lm.append(np.mean(np.abs(np.log(p / y))))
        out[col] = {
            "under5_ci": [round(float(np.percentile(vals_u5, 2.5)), 1),
                          round(float(np.percentile(vals_u5, 97.5)), 1)],
            "logmae_ci": [round(float(np.percentile(vals_lm, 2.5)), 3),
                          round(float(np.percentile(vals_lm, 97.5)), 3)],
        }
    return out


def symbolic_regression(q):
    """Physics-guided sparse symbolic fit with four interpretable basis terms."""
    G = q["G_rv"].to_numpy()
    y = q["G_true"].to_numpy()
    age = q["age"].to_numpy()
    h = q["height"].to_numpy()
    w = q["wind"].to_numpy()
    basis = np.column_stack([G / 1000.0, age / 100.0, G / h, w * w / h])
    basis_names = ["Gamma_RV/1000", "age/100", "Gamma_RV/h", "wind^2/h"]
    target = np.log(y / G)
    winds = np.unique(w)
    fold_rows = []
    expressions = []
    pred = np.full(len(q), np.nan)
    for wl in winds:
        te = np.where(w == wl)[0]
        tr = np.where(w != wl)[0]
        Xtr = np.column_stack([np.ones(len(tr)), basis[tr]])
        Xte = np.column_stack([np.ones(len(te)), basis[te]])
        coef, *_ = np.linalg.lstsq(Xtr, target[tr], rcond=None)
        logr = Xte @ coef
        pred[te] = G[te] * np.exp(logr)
        mae = float(np.mean(np.abs(pred[te] - y[te])))
        expr = "exp({:.4f} {:+.4f}*G/1000 {:+.4f}*age/100 {:+.4f}*G/h {:+.4f}*w^2/h)".format(
            coef[0], coef[1], coef[2], coef[3], coef[4])
        expressions.append({"wind": float(wl), "mae": round(mae, 2),
                            "coefs": [round(float(c), 5) for c in coef], "expr": expr})
        fold_rows.append({"wind": float(wl), "n": int(len(te)), "mae": round(mae, 2)})
    Xall = np.column_stack([np.ones(len(q)), basis])
    coef_all, *_ = np.linalg.lstsq(Xall, target, rcond=None)
    global_pred = G * np.exp(Xall @ coef_all)
    expr_all = "exp({:.4f} {:+.4f}*G/1000 {:+.4f}*age/100 {:+.4f}*G/h {:+.4f}*w^2/h)".format(
        coef_all[0], coef_all[1], coef_all[2], coef_all[3], coef_all[4])
    metrics = {
        "method": "physics-guided sparse symbolic basis (OLS, leave-one-wind-out)",
        "n": int(len(q)),
        "basis": basis_names,
        "intercept_full": round(float(coef_all[0]), 5),
        "coefs_full": [round(float(c), 5) for c in coef_all[1:]],
        "expression": expr_all,
        "mean_per_wind_mae": round(float(np.mean([f["mae"] for f in fold_rows])), 2),
        "pooled_mae": round(float(np.mean(np.abs(pred - y))), 2),
        "folds": fold_rows,
        "expressions": expressions,
        "global_insample_mae": round(float(np.mean(np.abs(global_pred - y))), 2),
    }
    return metrics, pred, global_pred


def make_figure(r, sym_pred, sym_global, q):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    names = ["raw_pt", "cal_pt", "cal_env", "cal_hold"]
    labels = ["Raw", "Cal.", "Cal.+env", "Hold"]
    u5 = [short_metrics(r, c)["under5_pct"] for c in names]
    lm = [short_metrics(r, c)["log_mae"] for c in names]
    x = np.arange(len(names))
    bars = ax.bar(x - 0.18, u5, width=0.36, color="#c0504d", label="Under 5% (%)")
    ax.set_ylabel("Under-prediction (%)", color="#c0504d")
    ax.set_ylim(0, max(u5) * 1.35 + 2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, lm, "o-", color="#1f4e79", lw=1.4, ms=4, label="log MAE")
    ax2.set_ylabel("log MAE", color="#1f4e79")
    ax.set_title("(a) Short-horizon, calibrated lidar", fontsize=9)
    ax.tick_params(labelsize=8); ax2.tick_params(labelsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    y = q["G_true"].to_numpy()
    ax.scatter(y, sym_global, s=8, alpha=0.35, color="#7f7f7f", label="symbolic (all data)")
    lim = [max(0, min(y.min(), sym_global.min()) * 0.85),
           max(y.max(), sym_global.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"Truth $\Gamma$ (m$^2$/s)", fontsize=8)
    ax.set_ylabel(r"Predicted $\Gamma$ (m$^2$/s)", fontsize=8)
    ax.set_title("(b) Symbolic correction", fontsize=9)
    ax.tick_params(labelsize=8); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_endtoend_symbolic.pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    q = load_paired()
    r = short_horizon(q)
    r.to_csv(os.path.join(RES, "wp5_short_horizon_rows.csv"), index=False)
    rule_metrics = {c: short_metrics(r, c) for c in
                    ["raw_pt", "cal_pt", "cal_env", "cal_hold"]}
    cis = bootstrap_short(r)
    sym, fold_pred, global_pred = symbolic_regression(q)
    pd.DataFrame({"G_rv": q["G_rv"], "G_true": q["G_true"],
                  "sym_oof": fold_pred, "sym_global": global_pred}).to_csv(
        os.path.join(RES, "wp5_symbolic_predictions.csv"), index=False)
    out = {
        "description": "WP5 short-horizon calibrated envelope + symbolic regression",
        "short_horizon": {
            "n_trajectories": int(len(r)),
            "n_suffix_points": int(len(r)),
            "n_scans_min": int(r["n"].min()),
            "n_scans_max": int(r["n"].max()),
            "rules": rule_metrics,
            "bootstrap": cis,
            "z": Z,
        },
        "symbolic": sym,
    }
    with open(os.path.join(RES, "wp5_endtoend_symbolic.json"), "w") as f:
        json.dump(out, f, indent=2)
    make_figure(r, fold_pred, global_pred, q)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()