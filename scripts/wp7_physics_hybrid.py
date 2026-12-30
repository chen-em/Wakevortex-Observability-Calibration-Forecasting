#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP7: physics-only, ML-only and physics+ML residual calibration.

The physics-only baseline uses the semi-analytical net bias A_fit/f_core at a
fixed nominal core radius (r_c = 4 m).  No truth core radius or truth
circulation enters the correction.  The hybrid calibrator first applies this
physics factor and then learns a residual log-correction with the same MLP
architecture and inputs as the plain ML feature-rich model.

Outputs: results/wp7_physics_hybrid.json
         results/wp7_predictions.csv
         figs/fig12_physics_hybrid.pdf
"""
import os
import json
import numpy as np
import pandas as pd
import torch

import wp2_error_propagation as w2
import wp3_baselines_ci as w3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

SEED0 = 123
RC_NOM = 4.0
SIGMA_N = 1.0
K_OBS = 2.0


def physics_factor(rc=RC_NOM, dz=w2.DZ, window="boxcar"):
    sim = w2.rv_fit_bias(rc=rc, dz=dz, window=window)
    fcore = float(w2.f_core(rc))
    a_fit = float(sim["G_ratio"])
    return a_fit, fcore, a_fit / fcore


def hybrid_predict(D, gp, seeds=5, epochs=2000, lr=2e-3, wd=1e-5):
    y = D.G_true.to_numpy(np.float64)
    wind = D.wind.to_numpy(np.float64)
    age = D.age.to_numpy(np.float64)
    h = D.height.to_numpy(np.float64)
    scale = float(np.max(np.abs(y)))
    ag = (age - age.mean()) / (age.std() + 1e-8)
    hz = (h - h.mean()) / (h.std() + 1e-8)
    wz = (wind - wind.mean()) / (wind.std() + 1e-8)
    F = np.column_stack([gp / scale, ag, hz, wz]).astype(np.float64)
    tgt = np.log(y / gp)
    out = np.zeros(len(D))
    for wl in np.unique(wind):
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]
        preds = []
        for s in range(seeds):
            m = w3.fit_mlp(F[tr], tgt[tr], seed=s, epochs=epochs, lr=lr, weight_decay=wd)
            pred_log = w3.pred_mlp(m, F[te])
            preds.append(gp[te] * np.exp(np.clip(pred_log, -2.0, 2.0)))
        out[te] = np.mean(preds, axis=0)
    return out


def obs_index(D):
    """Diagnostic observability index using truth r_c, truth G and truth range."""
    raw = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    tmp = pd.DataFrame({
        "LID": raw["LID"], "wind": num("wind"), "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"), "G_true": num("G_515_uw").abs(),
        "G_rv": num("conv rv G_515_uw").abs(), "rc": num("cr_uw"),
        "D": num("uw distance from lidar [m]"),
    })
    keep = (np.isfinite(tmp.wind) & np.isfinite(tmp.age) & np.isfinite(tmp.height)
            & np.isfinite(tmp.G_true) & np.isfinite(tmp.G_rv) & (tmp.G_true > 0)
            & (tmp.G_rv > 0) & np.isfinite(tmp.rc) & (tmp.rc > 0) & np.isfinite(tmp.D))
    tmp = tmp[keep].reset_index(drop=True)
    assert len(tmp) == len(D)
    assert np.allclose(tmp.G_true.to_numpy(), D.G_true.to_numpy())
    cache = {}
    O = np.zeros(len(tmp))
    for i, r in enumerate(tmp.itertuples(index=False)):
        key = (round(float(r.rc), 2), round(float(r.D), 1))
        if key not in cache:
            a = w2.a_peak_numeric(float(np.clip(r.rc, 1.0, 12.0)), w2.DZ, w2.DPHI_DEG,
                                  float(r.D), window="boxcar")
            cache[key] = float(a)
        a = cache[key]
        O[i] = a * float(r.G_true) / (4.0 * np.pi * float(np.clip(r.rc, 1.0, 12.0)) * SIGMA_N)
    return O


def metrics(pred, D, O, raw_pw):
    y = D.G_true.to_numpy()
    wind = D.wind.to_numpy()
    winds = np.unique(wind)
    pw = w3.per_wind_mae(pred, y, wind, winds)
    low = O < K_OBS
    err = np.abs(pred - y)
    return {
        "mean_per_wind_mae": round(float(pw.mean()), 2),
        "pooled_mae": round(float(np.mean(err)), 2),
        "bias": round(float(np.mean(pred - y)), 2),
        "relative_bias_pct": round(float(np.mean(pred - y) / np.mean(y) * 100), 2),
        "worst_wind_mae": round(float(pw.max()), 2),
        "worst_wind": float(winds[int(np.argmax(pw))]),
        "mean_relative_improvement_vs_raw_pct": round(float(np.mean((raw_pw - pw) / raw_pw * 100)), 1),
        "low_obs_mae": round(float(np.mean(err[low])), 2) if low.any() else None,
        "high_obs_mae": round(float(np.mean(err[~low])), 2) if (~low).any() else None,
        "low_obs_fraction": round(float(low.mean()), 4),
        "low_high_ratio": (round(float(np.mean(err[low]) / np.mean(err[~low])), 2) if low.any() and (~low).any() else None),
        "per_wind_mae": [round(float(v), 2) for v in pw],
        "per_wind_labels": [float(v) for v in winds],
    }


def paired_boot(pred_a, pred_b, D, B=2000, seed=123):
    """Positive value means model A has larger error than model B (A - B)."""
    y = D.G_true.to_numpy()
    wind = D.wind.to_numpy()
    LID = D.LID.to_numpy()
    winds = np.unique(wind)
    rng = np.random.default_rng(seed)
    groups = {}
    for wl in winds:
        m = wind == wl
        lids = LID[m]
        uniq = np.unique(lids)
        groups[wl] = [np.where(m & (LID == l))[0] for l in uniq]
    diffs = np.zeros(B)
    for b in range(B):
        pw_a, pw_b = [], []
        for wl in winds:
            gs = groups[wl]
            pick = rng.integers(0, len(gs), len(gs))
            idx = np.concatenate([gs[p] for p in pick])
            pw_a.append(np.mean(np.abs(pred_a[idx] - y[idx])))
            pw_b.append(np.mean(np.abs(pred_b[idx] - y[idx])))
        diffs[b] = np.mean(pw_a) - np.mean(pw_b)
    obs = float(np.mean([np.mean(np.abs(pred_a[wind == wl] - y[wind == wl])) for wl in winds])
                - np.mean([np.mean(np.abs(pred_b[wind == wl] - y[wind == wl])) for wl in winds]))
    return {"point_diff_A_minus_B": round(obs, 3),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
            "p_two_sided_approx": round(float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))), 4),
            "note": "positive means A has larger mean per-wind MAE than B"}


def main():
    D = w3.load_data()
    print("n =", len(D))
    P, gated_seeds, winds = w3.run_loso(D)
    y = D.G_true.to_numpy()
    raw_pw = w3.per_wind_mae(P["raw"], y, D.wind.to_numpy(), winds)

    a_fit, fcore, B_nom = physics_factor(RC_NOM)
    print("physics factor at rc=%.1f: A_fit=%.4f f_core=%.4f B=%.4f" % (RC_NOM, a_fit, fcore, B_nom))
    P["physics_only"] = D.G_rv.to_numpy() / B_nom

    # hybrid residual MLP
    P["hybrid_residual"] = hybrid_predict(D, P["physics_only"])

    # symbolic predictions saved by WP5, same row order
    sym = pd.read_csv(os.path.join(RES, "wp5_symbolic_predictions.csv"))
    if len(sym) != len(D) or not np.allclose(sym.G_true.to_numpy(), y):
        raise RuntimeError("WP5 symbolic predictions are not aligned with D")
    P["symbolic_oof"] = sym["sym_oof"].to_numpy()

    O = obs_index(D)
    print("fraction O<2:", round(float((O < K_OBS).mean()), 4))

    names = ["raw", "global_linear", "physics_only", "mlp_full", "gated_moe_wind",
             "gated_moe_nowind", "hybrid_residual", "rf_full", "hgb_full", "symbolic_oof",
             "oracle_per_wind_linear"]
    M = {nm: metrics(P[nm], D, O, raw_pw) for nm in names if nm in P}

    # sensitivity of the physics-only factor to the assumed nominal core radius
    rc_sens = []
    for rc in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
        af, fc, b = physics_factor(rc=rc)
        pr = D.G_rv.to_numpy() / b
        pw = w3.per_wind_mae(pr, y, D.wind.to_numpy(), winds)
        rc_sens.append({"rc_nom": rc, "A_fit": round(af, 4), "f_core": round(fc, 4),
                        "B_phys": round(b, 4),
                        "mean_per_wind_mae_physics_only": round(float(pw.mean()), 2),
                        "mean_relative_improvement_vs_raw_pct": round(float(np.mean((raw_pw - pw) / raw_pw * 100)), 1)})

    diffs = {}
    for a, b in [("physics_only", "raw"), ("mlp_full", "raw"), ("hybrid_residual", "raw"),
                 ("hybrid_residual", "physics_only"), ("hybrid_residual", "mlp_full"),
                 ("hybrid_residual", "gated_moe_wind"), ("physics_only", "global_linear")]:
        diffs["%s_vs_%s" % (a, b)] = paired_boot(P[a], P[b], D, B=2000, seed=SEED0)

    # predictions table for downstream smoothing / physical checks
    out = D.copy()
    for nm in ["raw", "global_linear", "physics_only", "mlp_full", "gated_moe_wind",
               "gated_moe_nowind", "hybrid_residual", "rf_full", "hgb_full", "symbolic_oof",
               "oracle_per_wind_linear"]:
        if nm in P:
            out[nm] = P[nm]
    out["O_diag"] = O
    out.to_csv(os.path.join(RES, "wp7_predictions.csv"), index=False, encoding="utf-8-sig")

    report = {
        "description": "Physics-only, ML-only and physics+ML residual calibration under leave-one-wind-out",
        "n_samples": int(len(D)),
        "physics_model": {"rc_nominal_m": RC_NOM, "A_fit": round(a_fit, 4), "f_core": round(fcore, 4),
                          "B_phys": round(B_nom, 4), "deployable": "uses fixed nominal rc and dz; no truth rc or truth circulation"},
        "metrics": M,
        "hybrid": {"target": "log(G_true / G_phys)", "architecture": "16-16 ReLU MLP, 5 seeds, 2000 epochs, lr=2e-3, wd=1e-5",
                   "input": "[G_phys, age, height, wind]", "fit_protocol": "leave-one-wind-out"},
        "physics_rc_sensitivity": rc_sens,
        "paired_bootstrap": diffs,
    }
    with open(os.path.join(RES, "wp7_physics_hybrid.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps({"metrics": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_wind_mae", "per_wind_labels")} for k, v in M.items()},
                      "paired": diffs}, indent=2, ensure_ascii=False))
    make_figure(M)
    print("saved:", os.path.join(RES, "wp7_physics_hybrid.json"))


def make_figure(M):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.8, "ytick.labelsize": 7.0,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    keys = ["raw", "physics_only", "global_linear", "gated_moe_wind", "mlp_full", "hybrid_residual", "rf_full", "hgb_full", "symbolic_oof"]
    labels = ["Raw RV", "Physics\nonly", "Global\nlinear", "Gated", "MLP", "Hybrid\nresidual", "RF", "HGB", "Symbolic"]
    vals = [M[k]["mean_per_wind_mae"] for k in keys]
    rel = [M[k]["mean_relative_improvement_vs_raw_pct"] for k in keys]
    colors = ["#9e9e9e", "#f4a261", "#8ab17d", "#2a9d8f", "#2a6f97", "#7b3f8c", "#5c8fb8", "#5c8fb8", "#c8445a"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax = axes[0]
    ax.bar(range(len(keys)), vals, color=colors, width=0.72)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, "%.1f" % v, ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, fontsize=5.6)
    ax.set_ylabel("Mean per-wind MAE (m$^2$/s)")
    ax.set_title("(a) Point accuracy")
    ax.set_ylim(0, max(vals) * 1.16)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    ax = axes[1]
    ax.bar(range(len(keys)), rel, color=colors, width=0.72)
    for i, v in enumerate(rel):
        ax.text(i, v + 0.8, "%.0f" % v, ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(labels, fontsize=5.6)
    ax.set_ylabel("Mean relative improvement vs raw (%)")
    ax.set_title("(b) Error reduction")
    ax.set_ylim(min(0, min(rel) * 1.2), max(rel) * 1.18)
    ax.axhline(0, color="#555555", lw=0.5)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, "fig12_physics_hybrid.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()