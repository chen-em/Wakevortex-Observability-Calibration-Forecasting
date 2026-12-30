#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP9: joint observability and uncertainty rejection.

Uses the saved out-of-fold heteroscedastic MLP ensemble predictions (WP4) on
the 1879 paired samples.  Two observability indices are compared:
  O_diag : truth r_c, truth Gamma and truth range (diagnostic upper bound).
  O_proxy: ensemble mean circulation, fixed nominal r_c = 4 m and measured
           RV range, i.e. only quantities available in an operational scan.

Rejection rules at a fixed retained coverage (80% main operating point) and over
the full risk-coverage grid:
  random, epistemic-only, total-only, observability-only, joint (observability
  first, then epistemic among the observable samples), no rejection.

Outputs: results/wp9_joint_rejection.json
         results/wp9_joint_rows.csv
         figs/fig14_joint_rejection.pdf
"""
import os
import json
import numpy as np
import pandas as pd

import wp2_error_propagation as w2
import wp3_baselines_ci as w3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
RC_NOM = 4.0
SIGMA_N = 1.0
K_OBS = 2.0
SEVERE = 30.0
Q_MAIN = 0.20
GRID = np.round(np.arange(0.05, 0.505, 0.05), 2)


def load_data():
    raw = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    d = pd.DataFrame({
        "LID": raw["LID"], "wind": num("wind"), "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"), "G_true": num("G_515_uw").abs(),
        "G_rv": num("conv rv G_515_uw").abs(), "rc": num("cr_uw"),
        "R_meas": num("conv rv uw range [m]"), "R_true": num("uw distance from lidar [m]"),
    })
    m = (np.isfinite(d.wind) & np.isfinite(d.age) & np.isfinite(d.height)
         & np.isfinite(d.G_true) & np.isfinite(d.G_rv) & (d.G_true > 0) & (d.G_rv > 0))
    d = d[m].reset_index(drop=True)
    p = pd.read_csv(os.path.join(RES, "wp4_ensemble_predictions.csv"))
    assert len(p) == len(d)
    assert np.allclose(p.G_true.to_numpy(), d.G_true.to_numpy())
    for c in ["mu", "sigma_epi", "sigma_ale"]:
        d[c] = p[c].to_numpy()
    wp7 = pd.read_csv(os.path.join(RES, "wp7_predictions.csv"))
    assert np.allclose(wp7.G_true.to_numpy(), d.G_true.to_numpy())
    d["O_diag"] = wp7["O_diag"].to_numpy()
    # operational proxy observability
    cache = {}
    A = np.zeros(len(d))
    for i, r in enumerate(d.itertuples(index=False)):
        R = float(r.R_meas) if np.isfinite(r.R_meas) else float(r.R_true)
        key = round(R, 1)
        if key not in cache:
            cache[key] = float(w2.a_peak_numeric(RC_NOM, w2.DZ, w2.DPHI_DEG, R, window="boxcar"))
        A[i] = cache[key]
    d["A_proxy"] = A
    d["O_proxy"] = A * d.mu.to_numpy() / (4.0 * np.pi * RC_NOM * SIGMA_N)
    d["sigma_tot"] = np.sqrt(d.sigma_epi.to_numpy() ** 2 + d.sigma_ale.to_numpy() ** 2)
    d["err"] = d.mu.to_numpy() - d.G_true.to_numpy()
    d["abs_err"] = np.abs(d.err)
    return d


def metric(d, keep, pred_col="mu"):
    """keep: boolean mask of retained samples."""
    y = d.G_true.to_numpy()
    pred = d[pred_col].to_numpy()
    err = np.abs(pred - y)
    wind = d.wind.to_numpy()
    winds = np.unique(wind)
    ret = err[keep]
    ret_pred = pred[keep]
    per_wind = []
    ret_frac_wind = []
    for wl in winds:
        m = keep & (wind == wl)
        per_wind.append(float(np.mean(np.abs(pred[m] - y[m]))) if m.any() else np.nan)
        ret_frac_wind.append(float(m.sum() / max(1, (wind == wl).sum())))
    per_wind = np.array(per_wind)
    no_wind = []
    for wl in winds:
        m = wind == wl
        no_wind.append(float(np.mean(np.abs(pred[m] - y[m]))))
    no_wind = np.array(no_wind)
    red = (no_wind - per_wind) / no_wind * 100
    red_valid = red[np.isfinite(red)]
    return {
        "coverage": round(float(keep.mean()), 3),
        "retained_mae": round(float(np.mean(ret)), 2),
        "retained_pooled_mae": round(float(np.mean(np.abs(pred[keep] - y[keep]))), 2),
        "mae_reduction_vs_no_rejection_pct": round(float((np.mean(err) - np.mean(ret)) / np.mean(err) * 100), 1),
        "retained_severe_rate_pct": round(float(np.mean(np.abs(pred[keep] - y[keep]) > SEVERE) * 100), 1),
        "severe_capture_pct": round(float(np.sum((err > SEVERE) & (~keep)) / max(1, np.sum(err > SEVERE)) * 100), 1),
        "worst_wind_retained_mae": round(float(np.nanmax(per_wind)), 2) if np.any(np.isfinite(per_wind)) else None,
        "min_wind_reduction_pct": round(float(np.min(red_valid)), 1) if len(red_valid) else None,
        "max_wind_reduction_pct": round(float(np.max(red_valid)), 1) if len(red_valid) else None,
        "n_winds_fully_abstained": int(np.sum(~np.isfinite(per_wind))),
        "retained_fraction_by_wind": [round(v, 2) for v in ret_frac_wind],
        "per_wind_retained_mae": [None if not np.isfinite(v) else round(v, 2) for v in per_wind],
        "wind_labels": [float(v) for v in winds],
    }


def ranking_order(d, method):
    """Return order from most likely rejected to most confidently retained."""
    if method == "epistemic":
        return np.argsort(-d.sigma_epi.to_numpy(), kind="stable")
    if method == "total":
        return np.argsort(-d.sigma_tot.to_numpy(), kind="stable")
    if method == "observability_proxy":
        return np.argsort(d.O_proxy.to_numpy(), kind="stable")
    if method == "observability_diag":
        return np.argsort(d.O_diag.to_numpy(), kind="stable")
    if method == "joint":
        O = d.O_proxy.to_numpy()
        epi = d.sigma_epi.to_numpy()
        # primary key: O < 2 is rejected first (lowest O first); among O >= 2
        # the largest epistemic uncertainty is rejected first.
        group = np.where(O < K_OBS, 0, 1)
        score_primary = np.where(group == 0, O, -epi)
        return np.lexsort((score_primary, group))
    raise ValueError(method)


def rule_mask(d, method, q):
    n = len(d)
    k = int(round(q * n))
    if method == "no_rejection":
        return np.ones(n, dtype=bool)
    if method == "random":
        order = np.random.default_rng(0).permutation(n)
    else:
        order = ranking_order(d, method)
    keep = np.ones(n, dtype=bool)
    keep[order[:k]] = False
    return keep


def aurc(d, method, lo=0.5, hi=1.0):
    """Mean retained MAE over coverage grid; lower is better."""
    vals = []
    for cov in np.arange(lo, hi + 1e-9, 0.05):
        q = 1.0 - cov
        keep = rule_mask(d, method, q)
        vals.append(np.mean(np.abs(d.mu.to_numpy()[keep] - d.G_true.to_numpy()[keep])))
    return round(float(np.mean(vals)), 2)


def paired_retained_boot(d, keep_a, keep_b, B=2000, seed=123):
    """Paired trajectory bootstrap for the pooled retained MAE difference A - B."""
    rng = np.random.default_rng(seed)
    err = d.abs_err.to_numpy()
    LID = d.LID.to_numpy()
    uniq = np.unique(LID)
    groups = [np.where(LID == l)[0] for l in uniq]
    boots = np.zeros(B)
    for b in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[p] for p in pick])
        ia = idx[keep_a[idx]]
        ib = idx[keep_b[idx]]
        boots[b] = np.mean(err[ia]) - np.mean(err[ib])
    diff = float(np.mean(err[keep_a]) - np.mean(err[keep_b]))
    return {"point_diff_A_minus_B": round(diff, 2),
            "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            "note": "pooled retained MAE over all retained samples; positive means A worse than B"}


def main():
    d = load_data()
    methods = ["no_rejection", "random", "epistemic", "total", "observability_proxy",
               "joint", "observability_diag"]
    # random baseline: average metrics over 100 random masks at q=0.2
    res_main = {}
    for m in methods:
        if m == "random":
            ms = [metric(d, rule_mask(d, "random", Q_MAIN)) for _ in range(100)]
            avg = {}
            for k in ms[0]:
                if isinstance(ms[0][k], list):
                    avg[k] = ms[0][k]
                else:
                    avg[k] = round(float(np.mean([x[k] for x in ms])), 2)
            res_main[m] = avg
        else:
            keep = rule_mask(d, m, Q_MAIN)
            res_main[m] = metric(d, keep)

    # risk-coverage rows (fixed random seed masks for each q)
    rows = []
    for m in methods:
        for q in GRID:
            if m == "random":
                vals = [metric(d, rule_mask(d, "random", q)) for _ in range(50)]
                r = {k: (v if isinstance(v, list) else round(float(np.mean([x[k] for x in vals])), 2)) for k, v in vals[0].items()}
            else:
                r = metric(d, rule_mask(d, m, q))
            r["method"] = m
            r["rejection_q"] = float(q)
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "wp9_joint_rows.csv"), index=False, encoding="utf-8-sig")

    # AURC over coverage 0.5..1.0
    aurc_res = {m: aurc(d, m) for m in methods}

    # fraction O<2 for proxy / diagnostic and summaries
    summary = {
        "n_samples": int(len(d)),
        "n_trajectories": int(d.LID.nunique()),
        "sigma_n_m_s": SIGMA_N,
        "severe_error_threshold_m2_s": SEVERE,
        "operating_rejection_fraction": Q_MAIN,
        "O_fraction_below_2_diag": round(float((d.O_diag < K_OBS).mean() * 100), 1),
        "O_fraction_below_2_proxy": round(float((d.O_proxy < K_OBS).mean() * 100), 1),
        "O_corr_diag_proxy_spearman": round(float(d.O_diag.corr(d.O_proxy, method="spearman")), 3),
        "sigma_epi_spearman_with_abs_err": round(float(d.sigma_epi.corr(d.abs_err, method="spearman")), 3),
        "sigma_tot_spearman_with_abs_err": round(float(d.sigma_tot.corr(d.abs_err, method="spearman")), 3),
        "O_proxy_spearman_with_abs_err": round(float(d.O_proxy.corr(d.abs_err, method="spearman")), 3),
        "O_diag_spearman_with_abs_err": round(float(d.O_diag.corr(d.abs_err, method="spearman")), 3),
    }

    # paired bootstrap for joint vs epistemic / observability_proxy at q=0.2
    keep_j = rule_mask(d, "joint", Q_MAIN)
    keep_e = rule_mask(d, "epistemic", Q_MAIN)
    keep_o = rule_mask(d, "observability_proxy", Q_MAIN)
    keep_t = rule_mask(d, "total", Q_MAIN)
    boot = {
        "joint_vs_epistemic": paired_retained_boot(d, keep_j, keep_e),
        "joint_vs_observability_proxy": paired_retained_boot(d, keep_j, keep_o),
        "joint_vs_total": paired_retained_boot(d, keep_j, keep_t),
        "epistemic_vs_observability_proxy": paired_retained_boot(d, keep_e, keep_o),
    }

    report = {"description": "Joint observability-uncertainty rejection on saved WP4 ensemble predictions",
              "summary": summary, "main_operating_point_q20": res_main,
              "aurc_coverage_0p5_to_1p0": aurc_res,
              "paired_bootstrap_retained_mae": boot,
              "main_operating_point_note": "q is rejection fraction; all rules evaluated at the same 80% retained coverage"}
    with open(os.path.join(RES, "wp9_joint_rejection.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    make_figure(d, methods)
    print("saved:", os.path.join(RES, "wp9_joint_rejection.json"))


def make_figure(d, methods):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.0, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    labels = {"no_rejection": "No rejection", "random": "Random", "epistemic": "Epistemic",
              "total": "Total", "observability_proxy": "Observability", "joint": "Joint",
              "observability_diag": "Observability (diag.)"}
    colors = {"no_rejection": "#9e9e9e", "random": "#bbbbbb", "epistemic": "#2a6f97",
              "total": "#6a9fb5", "observability_proxy": "#f4a261", "joint": "#c8445a",
              "observability_diag": "#7b3f8c"}
    ax = axes[0]
    y = d.G_true.to_numpy(); err = d.abs_err.to_numpy()
    cov_grid = np.array([1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5])
    for m in ["no_rejection", "random", "epistemic", "total", "observability_proxy", "joint"]:
        vals = []
        for cov in cov_grid:
            q = 1 - cov
            keep = rule_mask(d, m, q)
            vals.append(np.mean(err[keep]))
        ax.plot(cov_grid, vals, marker="o" if m == "joint" else None, ms=3, lw=1.2 if m == "joint" else 1.0,
                color=colors[m], label=labels[m])
    ax.set_xlim(1.0, 0.5)
    ax.set_xlabel("Retained coverage")
    ax.set_ylabel("Retained MAE (m$^2$/s)")
    ax.set_title("(a) Risk-coverage")
    ax.set_ylim(11.6, 17.4)
    ax.grid(alpha=0.2, lw=0.4)
    ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.2)
    # (b) per-wind retained MAE at 80% coverage
    ax = axes[1]
    winds = np.unique(d.wind.to_numpy())
    xpos = np.arange(len(winds))
    show = ["no_rejection", "epistemic", "total", "observability_proxy", "joint"]
    width = 0.16
    for j, m in enumerate(show):
        keep = rule_mask(d, m, Q_MAIN)
        vals = []
        for wl in winds:
            mk = keep & (d.wind.to_numpy() == wl)
            vals.append(np.mean(np.abs(d.mu.to_numpy()[mk] - d.G_true.to_numpy()[mk])))
        ax.bar(xpos + (j - (len(show) - 1) / 2) * width, vals, width=width, color=colors[m], label=labels[m])
    ax.set_xticks(xpos)
    ax.set_xticklabels(["%.1f" % w for w in winds])
    ax.set_xlabel("Crosswind (m/s)")
    ax.set_ylabel("Retained MAE (m$^2$/s)")
    ax.set_title("(b) Per-wind error at 80% coverage")
    ax.set_ylim(0, 31.5)
    ax.grid(axis="y", alpha=0.2, lw=0.4)
    ax.legend(frameon=False, fontsize=5.0, ncol=2, columnspacing=0.5)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(FIG, "fig14_joint_rejection.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()