#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP6: controlled trajectory truncation and sampling-density experiments.

Three paired designs on the same long trajectories:
  A. Same trajectories, progressively truncated at t*_max = 1.0 ... 3.0.
  B. Same trajectories, fixed window [0, 3.0], varying the number of samples.
  C. Same trajectories, fixed number of samples (n=8), varying the window.

Outputs: results/wp6_truncation.json
         results/wp6_truncation_rows.csv
         figs/fig11_truncation.pdf
"""
import os
import json
import numpy as np
import pandas as pd

import wp1_envelope_backtest as w1

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def fit_one(t, g, tau_tag, experiment, case, lid):
    m = len(t)
    if m < 6:
        return None
    y = np.log(g)
    sfit = w1.fit_single(t, y)
    hfit = w1.fit_hinge(t, y, min_seg=2)
    a1 = w1.aicc(sfit["rss"], m, 2)
    if hfit is None:
        return None
    a2 = w1.aicc(hfit["rss"], m, 4)
    d = a2 - a1
    tc = float(hfit["tc"])
    n_left = int(np.sum(t <= tc))
    n_right = int(m - n_left)
    return {
        "experiment": experiment, "condition": tau_tag, "case": case, "LID": lid,
        "n": int(m), "n_left": n_left, "n_right": n_right,
        "tmax_actual": float(t[-1]), "dAICc": float(d),
        "hinge_sel": bool(d < 0), "hinge_sel2": bool(d < -2),
        "tc": tc,
    }


def summarize(df):
    sel = df[df.hinge_sel]
    n_bal = int((df[["n_left", "n_right"]].min(axis=1) >= 3).sum())
    out = {
        "n_curves": int(df.groupby(["case", "LID"]).ngroups),
        "n_rows": int(len(df)),
        "median_n": float(df.n.median()),
        "min_n": int(df.n.min()),
        "max_n": int(df.n.max()),
        "preference_pct": round(float(df.hinge_sel.mean() * 100), 1),
        "preference_dAICc_lt_minus2_pct": round(float(df.hinge_sel2.mean() * 100), 1),
        "median_dAICc": round(float(df.dAICc.median()), 2),
        "median_tc_selected": round(float(sel.tc.median()), 3) if len(sel) else None,
        "iqr_tc_selected": ([round(float(sel.tc.quantile(0.25)), 3),
                             round(float(sel.tc.quantile(0.75)), 3)] if len(sel) else None),
        "median_min_side": float(df[["n_left", "n_right"]].min(axis=1).median()),
        "balanced_pct": round(n_bal / len(df) * 100, 1),
    }
    return out


def main():
    curves = w1.load_curves()
    cohort = [c for c in curves if c["t"].max() >= 3.0 and np.sum(c["t"] <= 1.0) >= 6]
    rows = []

    # A. same trajectories, progressive truncation at t*_max
    taus_A = [1.0, 1.5, 2.0, 2.5, 3.0]
    for c in cohort:
        for tau in taus_A:
            m = c["t"] <= tau
            if m.sum() < 6:
                continue
            r = fit_one(c["t"][m], c["g"][m], "tmax=%.1f" % tau, "A_truncate", c["case"], c["LID"])
            if r:
                r["tau"] = tau
                rows.append(r)

    # B. fixed window [0, 3.0], varying the number of samples
    cohort_B = [c for c in cohort if np.sum(c["t"] <= 3.0) >= 12]
    for c in cohort_B:
        base = c["t"] <= 3.0
        t_all, g_all = c["t"][base], c["g"][base]
        n = len(t_all)
        for target in [6, 8, 10, 12]:
            idx = np.unique(np.round(np.linspace(0, n - 1, target)).astype(int))
            if len(idx) < 6:
                continue
            r = fit_one(t_all[idx], g_all[idx], "n=%d" % target, "B_fixed_window", c["case"], c["LID"])
            if r:
                r["tau"] = 3.0
                r["n_target"] = target
                rows.append(r)

    # C. fixed number of samples (n=8), varying the window
    cohort_C = [c for c in cohort if np.sum(c["t"] <= 1.5) >= 8]
    for c in cohort_C:
        for tau in [1.5, 2.0, 2.5, 3.0]:
            m = c["t"] <= tau
            t_all, g_all = c["t"][m], c["g"][m]
            if len(t_all) < 8:
                continue
            idx = np.unique(np.round(np.linspace(0, len(t_all) - 1, 8)).astype(int))
            r = fit_one(t_all[idx], g_all[idx], "tmax=%.1f_n8" % tau, "C_fixed_n", c["case"], c["LID"])
            if r:
                r["tau"] = tau
                r["n_target"] = 8
                rows.append(r)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "wp6_truncation_rows.csv"), index=False, encoding="utf-8-sig")

    report = {
        "description": "Controlled truncation and sampling-density experiments on fixed long-trajectory cohorts",
        "cohort_definition": "t*_max >= 3.0 and at least 6 points with t* <= 1.0",
        "n_curves_A": int(R[R.experiment == "A_truncate"].groupby(["case", "LID"]).ngroups),
        "n_curves_B": int(R[R.experiment == "B_fixed_window"].groupby(["case", "LID"]).ngroups),
        "n_curves_C": int(R[R.experiment == "C_fixed_n"].groupby(["case", "LID"]).ngroups),
        "A_truncate": {}, "B_fixed_window": {}, "C_fixed_n": {}, "stability_A": {},
    }

    for tau in taus_A:
        sub = R[(R.experiment == "A_truncate") & (R.tau == tau)]
        report["A_truncate"]["tmax=%.1f" % tau] = summarize(sub)
    for target in [6, 8, 10, 12]:
        sub = R[(R.experiment == "B_fixed_window") & (R.n_target == target)]
        report["B_fixed_window"]["n=%d" % target] = summarize(sub)
    for tau in [1.5, 2.0, 2.5, 3.0]:
        sub = R[(R.experiment == "C_fixed_n") & (R.tau == tau)]
        report["C_fixed_n"]["tmax=%.1f" % tau] = summarize(sub)

    # breakpoint stability between adjacent truncation levels (same trajectories)
    for lo, hi in zip(taus_A[:-1], taus_A[1:]):
        a = R[(R.experiment == "A_truncate") & (R.tau == lo)].set_index(["case", "LID"])
        b = R[(R.experiment == "A_truncate") & (R.tau == hi)].set_index(["case", "LID"])
        j = a.join(b, lsuffix="_lo", rsuffix="_hi", how="inner")
        both = j[(j.hinge_sel_lo) & (j.hinge_sel_hi)]
        dt = (both.tc_hi - both.tc_lo).abs()
        report["stability_A"]["%.1f_to_%.1f" % (lo, hi)] = {
            "n_both_selected": int(len(both)),
            "median_abs_dtc": round(float(dt.median()), 3) if len(dt) else None,
            "p75_abs_dtc": round(float(dt.quantile(0.75)), 3) if len(dt) else None,
            "frac_abs_dtc_le_0p1": round(float((dt <= 0.1).mean()), 3) if len(dt) else None,
            "frac_abs_dtc_le_0.2": round(float((dt <= 0.2).mean()), 3) if len(dt) else None,
            "n_lo_only": int((j.hinge_sel_lo & ~j.hinge_sel_hi).sum()),
            "n_hi_only": int((~j.hinge_sel_lo & j.hinge_sel_hi).sum()),
            "n_neither": int((~j.hinge_sel_lo & ~j.hinge_sel_hi).sum()),
        }
    # fraction supported at all five truncation levels
    piv = R[R.experiment == "A_truncate"].pivot_table(index=["case", "LID"], columns="tau", values="hinge_sel", aggfunc="first")
    report["stability_A"]["always_selected_all_five_frac"] = round(float(piv.all(axis=1).mean()), 3)
    piv_tc = R[R.experiment == "A_truncate"].pivot_table(index=["case", "LID"], columns="tau", values="tc", aggfunc="first")
    common = piv_tc[piv.all(axis=1)]
    report["stability_A"]["n_always_selected_all_five"] = int(len(common))

    with open(os.path.join(RES, "wp6_truncation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    make_figure(report)
    print("saved:", os.path.join(RES, "wp6_truncation.json"))


def make_figure(report):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
    # (a) same trajectories, varying truncation horizon
    taus = [1.0, 1.5, 2.0, 2.5, 3.0]
    pref = [report["A_truncate"]["tmax=%.1f" % t]["preference_pct"] for t in taus]
    ns = [report["A_truncate"]["tmax=%.1f" % t]["median_n"] for t in taus]
    ax = axes[0]
    ax.plot(taus, pref, "-o", color="#2a6f97", ms=4, lw=1.4)
    for x, y, n in zip(taus, pref, ns):
        ax.annotate("n=%d" % n, (x, y), textcoords="offset points", xytext=(0, -11),
                    ha="center", fontsize=5.3, color="#555555")
    ax.set_xlabel("Truncation horizon $t^*_{max}$")
    ax.set_ylabel("AICc two-stage preference (%)")
    ax.set_title("(a) Same trajectories")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, lw=0.4)
    # (b) fixed window, varying n
    ns_b = [6, 8, 10, 12]
    pref_b = [report["B_fixed_window"]["n=%d" % n]["preference_pct"] for n in ns_b]
    ax = axes[1]
    ax.plot(ns_b, pref_b, "-s", color="#c8445a", ms=4, lw=1.4)
    ax.set_xlabel("Number of samples (fixed window $0$--$3$)")
    ax.set_ylabel("AICc two-stage preference (%)")
    ax.set_title("(b) Fixed window")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, lw=0.4)
    # (c) fixed n, varying window
    taus_c = [1.5, 2.0, 2.5, 3.0]
    pref_c = [report["C_fixed_n"]["tmax=%.1f" % t]["preference_pct"] for t in taus_c]
    ax = axes[2]
    ax.plot(taus_c, pref_c, "-^", color="#3a7d44", ms=4, lw=1.4)
    ax.set_xlabel("Truncation horizon $t^*_{max}$")
    ax.set_ylabel("AICc two-stage preference (%)")
    ax.set_title("(c) Fixed $n=8$")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, lw=0.4)
    fig.tight_layout(pad=0.6, w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig11_truncation.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()