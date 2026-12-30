#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP1: identifiability-gated conservative envelope backtest.

Question: if a spacing decision must be made after only part of a wake-vortex
decay trajectory has been observed, does AICc model selection plus a
conservative fallback envelope keep the prediction on the safe side (never
under-predict the remaining circulation) compared with naive extrapolation?

Inputs : data/*_labels_all.csv (truth-referenced DLR LES + virtual lidar)
Outputs: results/wp1_envelope_backtest.json
         results/wp1_envelope_rows.csv
         figs/fig_wp1_envelope.pdf

Protocols
---------
A (midpoint) : first floor(n/2) points are observed (prefix), the rest are
               the forecast horizon (suffix). All curves with n >= 8.
B (t* = 1.5) : operational split, prefix t* <= 1.5, suffix t* > 1.5.

Strategies
----------
single_pt  : single-segment log-linear OLS extrapolation (naive)
gate_pt    : hinge (two-stage) if dAICc < 0 on the prefix else single
single_env : single-segment + 1.645 * pred. std (always conservative)
gate_env   : AICc-selected model + 1.645 * pred. std
gate_flat  : hinge if identifiable else hold last observed circulation
gate2_env  : as gate_env but hinge requires dAICc < -2 (stronger evidence)
oracle     : hindsight model selection over candidate fits (reference only, not deployable)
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
THR = 0.60          # release threshold on Gamma*/Gamma0 for crossing-time check
UNDER_TOL = 0.01    # log-tolerance for "unsafe" under-prediction (~1%)
UNDER_TOL5 = 0.05


def aicc(rss, n, k):
    return n * np.log(max(rss / n, 1e-12)) + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)


def fit_single(t, y):
    X = np.column_stack([np.ones(len(t)), t])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ coef) ** 2))
    XtX_inv = np.linalg.pinv(X.T @ X)
    return {"coef": coef, "rss": rss, "XtX_inv": XtX_inv, "m": len(t)}


def pred_single(model, tnew):
    c, inv = model["coef"], model["XtX_inv"]
    m = model["m"]
    X0 = np.column_stack([np.ones(len(tnew)), tnew])
    yhat = X0 @ c
    s2 = model["rss"] / max(m - 2, 1)
    h = np.einsum("ij,jk,ik->i", X0, inv, X0)
    se = np.sqrt(np.maximum(s2 * (1.0 + h), 1e-12))
    return yhat, se


def fit_hinge(t, y, min_seg=2):
    n = len(t)
    best = None
    for j in range(min_seg - 1, n - min_seg):
        tc = t[j]
        X = np.column_stack([np.ones(n), t, np.maximum(0.0, t - tc)])
        if np.linalg.matrix_rank(X) < 3:
            continue
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((y - X @ coef) ** 2))
        if best is None or rss < best["rss"]:
            best = {"coef": coef, "rss": rss, "tc": float(tc), "m": n}
    if best is not None:
        X = np.column_stack([np.ones(n), t, np.maximum(0.0, t - best["tc"])])
        best["XtX_inv"] = np.linalg.pinv(X.T @ X)
    return best


def pred_hinge(model, tnew):
    c, tc, inv = model["coef"], model["tc"], model["XtX_inv"]
    m = model["m"]
    X0 = np.column_stack([np.ones(len(tnew)), tnew, np.maximum(0.0, tnew - tc)])
    yhat = X0 @ c
    s2 = model["rss"] / max(m - 4, 1)
    h = np.einsum("ij,jk,ik->i", X0, inv, X0)
    se = np.sqrt(np.maximum(s2 * (1.0 + h), 1e-12))
    return yhat, se


def cross_time(t, y, thr):
    """First time the curve crosses below log(thr); linear interp in log space."""
    ythr = np.log(thr)
    below = y < ythr
    if not below.any() or below[0]:
        return np.nan
    idx = int(np.argmax(below))
    t0, t1 = t[idx - 1], t[idx]
    y0, y1 = y[idx - 1], y[idx]
    if y1 == y0:
        return float(t1)
    return float(t0 + (ythr - y0) * (t1 - t0) / (y1 - y0))


def load_curves():
    parts = []
    for z in ["0_0", "0_5", "1_0", "2_0"]:
        d = pd.read_csv(os.path.join(DATA, "%s_labels_all.csv" % z))
        d.columns = [c.strip() for c in d.columns]
        d["case"] = z
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    curves = []
    for (case, lid), g in D.groupby(["case", "LID"]):
        g = g.sort_values("#Time")
        age = pd.to_numeric(g["vortex age uw [s]"], errors="coerce").to_numpy()
        G = pd.to_numeric(g["G_515_uw"], errors="coerce").abs().to_numpy()
        m = np.isfinite(age) & np.isfinite(G) & (age >= 0) & (G > 0) & (age <= 250.0)
        age, G = age[m], G[m]
        if len(age) < 6 or np.ptp(age) < 1:
            continue
        yu = pd.to_numeric(g["y_uw"], errors="coerce").to_numpy()
        yd = pd.to_numeric(g["y_dw"], errors="coerce").to_numpy()
        zu = pd.to_numeric(g["z_uw"], errors="coerce").to_numpy()
        zd = pd.to_numeric(g["z_dw"], errors="coerce").to_numpy()
        b = np.hypot(yu - yd, zu - zd)
        bm = b[m]
        if not np.isfinite(bm).any() or bm[0] <= 0:
            continue
        t0 = 2 * np.pi * bm[0] ** 2 / G[0]
        ts = (age - age[0]) / t0
        keep = (ts >= 0) & (ts <= 4.0)
        ts, G2 = ts[keep], G[keep]
        if len(ts) < 6:
            continue
        curves.append({"case": case, "LID": int(lid), "t": ts, "g": G2 / G2[0]})
    return curves


STRATS = ["single_pt", "gate_pt", "single_env", "gate_env", "gate_flat", "gate_mix", "gate2_env", "always_hold"]


def evaluate_curve(t, g, split_idx, min_seg_pre, use_flat=True):
    """split_idx: number of prefix points. Returns dict of metrics or None."""
    tp, yp_raw = t[:split_idx], np.log(g[:split_idx])
    ts, ys = t[split_idx:], np.log(g[split_idx:])
    m = len(tp)
    if m < 3 or len(ts) < 1:
        return None
    sfit = fit_single(tp, yp_raw)
    aicc1 = aicc(sfit["rss"], m, 2)
    # the k=4 hinge requires n >= k+2 = 6 for a positive AICc denominator
    hfit = fit_hinge(tp, yp_raw, min_seg=min_seg_pre) if (m >= 2 * min_seg_pre + 1 and m >= 6) else None
    if hfit is not None:
        aicc2 = aicc(hfit["rss"], m, 4)
        d_aicc = aicc2 - aicc1
        hinge_sel = bool(d_aicc < 0)
        hinge_sel2 = bool(d_aicc < -2)
        hinge_ok = hfit["rss"] < sfit["rss"]
    else:
        aicc2, d_aicc, hinge_sel, hinge_sel2, hinge_ok = np.nan, np.nan, False, False, False

    preds = {}
    yhat1, se1 = pred_single(sfit, ts)
    yhat2 = se2 = None
    if hfit is not None:
        yhat2, se2 = pred_hinge(hfit, ts)

    preds["single_pt"] = yhat1
    preds["single_env"] = yhat1 + Z * se1
    preds["always_hold"] = np.full_like(ts, yp_raw[-1])
    if hinge_sel and hinge_ok:
        preds["gate_pt"] = yhat2
        preds["gate_env"] = yhat2 + Z * se2
        preds["gate_flat"] = yhat2
        preds["gate_mix"] = yhat2 + Z * se2
    else:
        preds["gate_pt"] = yhat1
        preds["gate_env"] = yhat1 + Z * se1
        preds["gate_flat"] = np.full_like(ts, yp_raw[-1]) if use_flat else yhat1
        preds["gate_mix"] = np.full_like(ts, yp_raw[-1]) if use_flat else yhat1
    if hinge_sel2 and hinge_ok:
        preds["gate2_env"] = yhat2 + Z * se2
    else:
        preds["gate2_env"] = yhat1 + Z * se1

    # hindsight oracle (point prediction)
    err1 = np.sum((yhat1 - ys) ** 2)
    err2 = np.sum((yhat2 - ys) ** 2) if yhat2 is not None else np.inf
    preds["oracle"] = yhat2 if err2 < err1 else yhat1

    true_cross = cross_time(np.concatenate([tp, ts]), np.concatenate([yp_raw, ys]), THR)
    in_suffix_cross = np.isfinite(true_cross) and true_cross >= tp[-1]

    out = {
        "n": len(t), "m_pre": m, "n_suf": len(ts),
        "t_split": float(tp[-1]), "tmax": float(t[-1]),
        "case": None, "LID": None,
        "aicc1": aicc1, "aicc2": aicc2, "d_aicc": d_aicc,
        "hinge_sel": hinge_sel, "hinge_sel2": hinge_sel2,
        "hinge_ok": hinge_ok,
        "true_cross_in_suffix": bool(in_suffix_cross),
        "true_cross_t": float(true_cross) if np.isfinite(true_cross) else np.nan,
    }
    for s in STRATS + ["oracle"]:
        p = preds[s]
        diff = p - ys
        out[s + "_under1"] = float(np.mean(diff < -UNDER_TOL))
        out[s + "_under5"] = float(np.mean(diff < -UNDER_TOL5))
        out[s + "_any_under5"] = float(np.any(diff < -UNDER_TOL5))
        out[s + "_logmae"] = float(np.mean(np.abs(diff)))
        out[s + "_margin"] = float(np.mean(diff))
        out[s + "_cover"] = float(np.mean(ys <= p))
        # release-time check: all trajectories whose TRUE curve crosses THR in suffix
        pc = cross_time(ts, p, THR)
        if in_suffix_cross:
            if np.isfinite(pc):
                out[s + "_cross_delay"] = float(pc - true_cross)   # <0 = early release
                out[s + "_early_release"] = bool(pc < true_cross - 1e-9)
            else:
                out[s + "_cross_delay"] = np.nan   # never crosses within horizon = conservative
                out[s + "_early_release"] = False
        else:
            out[s + "_cross_delay"] = np.nan
            out[s + "_early_release"] = np.nan
    return out


def summarize(df):
    res = {"n_traj": int(len(df)),
           "hinge_selected_frac": round(float(df.hinge_sel.mean()), 4)}
    strat = {}
    for s in STRATS + ["oracle"]:
        sub = df
        d = {
            "under_pred_frac_gt1pct": round(float(sub[s + "_under1"].mean()), 4),
            "under_pred_frac_gt5pct": round(float(sub[s + "_under5"].mean()), 4),
            "traj_any_under_gt5pct": round(float(sub[s + "_any_under5"].mean()), 4),
            "log_mae": round(float(sub[s + "_logmae"].mean()), 4),
            "mean_margin": round(float(sub[s + "_margin"].mean()), 4),
            "empirical_upper_coverage": round(float(sub[s + "_cover"].mean()), 4),
        }
        allcross = sub[sub["true_cross_in_suffix"]]
        d["n_cross_eval"] = int(len(allcross))
        if len(allcross) > 0:
            valid = allcross[allcross[s + "_cross_delay"].notna()]
            d["median_cross_delay_given_cross"] = round(float(valid[s + "_cross_delay"].median()), 4) if len(valid) else None
            d["early_release_frac"] = round(float(allcross[s + "_early_release"].eq(True).mean()), 4)
            d["pred_cross_frac"] = round(float(allcross[s + "_cross_delay"].notna().mean()), 4)
        strat[s] = d
    res["strategies"] = strat
    return res


def main():
    curves = load_curves()
    rows = []

    # ---------------- Protocol A: midpoint ----------------
    for c in curves:
        t, g = c["t"], c["g"]
        n = len(t)
        if n < 8:
            continue
        m = n // 2
        min_seg_pre = 2
        r = evaluate_curve(t, g, m, min_seg_pre)
        if r is None:
            continue
        r["protocol"] = "A_midpoint"
        r["case"], r["LID"] = c["case"], c["LID"]
        rows.append(r)

    # ---------------- Protocol B: fixed t* = 1.5 ----------------
    for c in curves:
        t, g = c["t"], c["g"]
        pre = t <= 1.5
        m = int(pre.sum())
        if m < 6 or (len(t) - m) < 2:
            continue
        r = evaluate_curve(t, g, m, min_seg_pre=3)
        if r is None:
            continue
        r["protocol"] = "B_tstar1p5"
        r["case"], r["LID"] = c["case"], c["LID"]
        rows.append(r)

    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "wp1_envelope_rows.csv"), index=False, encoding="utf-8-sig")

    report = {
        "description": "Identifiability-gated conservative envelope backtest",
        "settings": {"z_one_sided": Z, "release_threshold_gamma_star": THR,
                     "under_tol_log": UNDER_TOL, "under_tol_log_5pct": UNDER_TOL5},
        "n_curves_total_n_ge_6": int(len(curves)),
        "protocols": {},
    }
    for proto, sub in R.groupby("protocol"):
        report["protocols"][proto] = summarize(sub)
        # subgroup by gate decision
        subg = {}
        for sel, group in sub.groupby("hinge_sel"):
            key = "hinge_selected" if sel else "fallback_selected"
            subg[key] = summarize(group)
        report["protocols"][proto]["by_gate_decision"] = subg

    with open(os.path.join(RES, "wp1_envelope_backtest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ---------------- figure ----------------
    fig = make_figure(R, curves)
    fig.savefig(os.path.join(FIG, "fig_wp1_envelope.pdf"))
    plt.close(fig)

    # ---------------- console summary ----------------
    for proto in ["A_midpoint", "B_tstar1p5"]:
        p = report["protocols"].get(proto)
        if not p:
            continue
        print("\n=====", proto, "n_traj =", p["n_traj"], "hinge_sel_frac =", p["hinge_selected_frac"])
        print("%-11s %8s %8s %8s %8s %8s %8s %8s" % (
            "strategy", "under1", "under5", "trajAny5", "logMAE", "margin", "crossN", "earlyRel"))
        for s, d in p["strategies"].items():
            print("%-11s %8.3f %8.3f %8.3f %8.3f %8.3f %8d %8s" % (
                s, d["under_pred_frac_gt1pct"], d["under_pred_frac_gt5pct"],
                d["traj_any_under_gt5pct"], d["log_mae"], d["mean_margin"],
                d["n_cross_eval"], ("%.3f" % d["early_release_frac"]) if "early_release_frac" in d else "-"))
        for grp in ["hinge_selected", "fallback_selected"]:
            g = p["by_gate_decision"][grp]
            print("  --", grp, "n=", g["n_traj"])
            for s in ["single_pt", "gate_pt", "gate_env", "gate_flat", "gate_mix"]:
                d = g["strategies"][s]
                print("     %-11s under5=%.3f logMAE=%.3f margin=%.3f" % (
                    s, d["under_pred_frac_gt5pct"], d["log_mae"], d["mean_margin"]))
    print("\nsaved:", os.path.join(RES, "wp1_envelope_backtest.json"))


def make_figure(R, curves):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35),
                             gridspec_kw={"width_ratios": [1.15, 0.95, 1.0]})
    subA = R[R.protocol == "A_midpoint"]

    # panel a: horizontal bars, protocol A
    ax = axes[0]
    strat = ["oracle", "gate_pt", "single_pt", "gate_env", "gate_flat", "gate_mix", "single_env", "always_hold"]
    names = ["Hindsight selection", "AICc-gated point", "Single point", "Gated +95% env.",
             "Gated hold-env.", "Mix (hinge env./hold)", "Single +95% env.", "Always hold"]
    cols = ["#555555", "#4c72b0", "#8a8a8a", "#c8445a", "#2a9d8f", "#7b3f8c", "#8fb8d8", "#b0b0b0"]
    under = [subA[s + "_under5"].mean() * 100 for s in strat]
    y = np.arange(len(strat))[::-1]
    ax.barh(y, under, color=cols, edgecolor="#333333", linewidth=0.4, height=0.68)
    for yi, v in zip(y, under):
        ax.text(v + 0.4, yi, f"{v:.1f}", va="center", ha="left", fontsize=6.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.0)
    ax.set_xlim(0, 26)
    ax.set_xlabel("Suffix points under-predicted >5% (%)")
    ax.set_title("(a) Protocol A: midpoint forecast")
    ax.grid(axis="x", alpha=0.25, lw=0.4); ax.set_axisbelow(True)

    # panel b: non-identifiable fallback region
    ax = axes[1]
    grp = subA[~subA.hinge_sel]
    strat2 = ["single_pt", "single_env", "gate_mix", "always_hold"]
    names2 = ["Single", "+95%\nenv.", "Mix /\nhold", "Hold\nall"]
    vals = [grp[s + "_under5"].mean() * 100 for s in strat2]
    maes = [grp[s + "_logmae"].mean() for s in strat2]
    bars = ax.bar(range(len(strat2)), vals, color=["#8a8a8a", "#8fb8d8", "#7b3f8c", "#b0b0b0"],
                  edgecolor="#333333", linewidth=0.4, width=0.58)
    for i, (v, ml) in enumerate(zip(vals, maes)):
        ax.text(i, v + 0.8, f"{v:.1f}%\nMAE\n{ml:.2f}", ha="center", va="bottom",
                fontsize=5.0, linespacing=1.05)
    ax.set_xticks(range(len(strat2))); ax.set_xticklabels(names2, fontsize=5.8)
    ax.set_ylabel("Under-predicted >5% (%)", fontsize=7.2, labelpad=1.5)
    ax.set_title("(b) Non-identifiable\nfallback (n=%d)" % len(grp), fontsize=7.6, pad=3.0)
    ax.set_ylim(0, 34)
    ax.grid(axis="y", alpha=0.25, lw=0.4); ax.set_axisbelow(True)

    # panel c: example fallback trajectory
    ax = axes[2]
    cand = R[(R.protocol == "B_tstar1p5") & (~R.hinge_sel) & (R.n >= 12) &
             (R.single_pt_under5 > 0.25) & (R.gate_mix_under5 == 0)]
    if len(cand) == 0:
        cand = R[(R.protocol == "B_tstar1p5") & (~R.hinge_sel) & (R.n >= 12)]
    if len(cand) == 0:
        cand = R[R.protocol == "B_tstar1p5"]
    row = cand.iloc[0] if len(cand) else R.iloc[0]
    c = next((cc for cc in curves if cc["case"] == row.case and cc["LID"] == row.LID), None)
    if c is not None:
        t, g = c["t"], c["g"]
        pre = t <= row.t_split + 1e-9
        tp, yp = t[pre], np.log(g[pre])
        ts, ys = t[~pre], np.log(g[~pre])
        sfit = fit_single(tp, yp)
        yh1, se1 = pred_single(sfit, ts)
        yh_flat = np.full_like(ts, yp[-1])
        ax.plot(t, g, "o-", color="#333333", ms=2.2, lw=0.9, label="Truth")
        ax.axvline(tp[-1], color="#999999", ls=":", lw=0.7)
        ax.plot(ts, np.exp(yh1), "--", color="#4c72b0", lw=1.1, label="Single point")
        ax.plot(ts, np.exp(yh1 + Z * se1), "-", color="#8fb8d8", lw=1.0, label="Single +95% env.")
        ax.plot(ts, np.exp(yh_flat), "-", color="#7b3f8c", lw=1.1, label="Hold-last env.")
        ax.set_xlabel("Normalized time $t^*$")
        ax.set_ylabel("$\\Gamma^*/\\Gamma_0$")
        ax.set_title("(c) Example fallback trajectory")
        ax.legend(frameon=False, loc="upper right", fontsize=5.2)
        ax.grid(alpha=0.2, lw=0.4); ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    return fig


if __name__ == "__main__":
    main()