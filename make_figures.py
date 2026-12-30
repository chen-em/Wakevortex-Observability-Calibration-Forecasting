#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the publication figures of the CJA manuscript from archived results.

All numbers are read from ./results (JSON/CSV copied from the
wake-validation workspace; see results/paper_values.json for the few
values only reported in markdown reports). No absolute paths.

Run:  python make_figures.py
"""
import os
import json
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_TRUE = "#1a6fb0"
C_GATED = "#c8445a"
C_RV = "#8a8a8a"
C_LIN = "#4c72b0"
C_ACC = "#2a9d8f"
C_WARN = "#e0a458"
C_TRUTH = "#3f3f3f"


def load_json(name):
    with open(os.path.join(RES, name), "r", encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


# ----------------------------------------------------------------------------
# Figure 1  Workflow overview (full text width)
# ----------------------------------------------------------------------------
def _fig_framework_legacy():
    fig, ax = plt.subplots(figsize=(7.0, 5.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title=None, fc="#ffffff", ec="#333333", tc="#111111",
            lw=0.85, title_fs=6.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0,rounding_size=1.0",
                                    linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2))
        if title:
            ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="center",
                    fontsize=title_fs, color=tc, fontweight="bold", zorder=4)

    def arrow(x1, y1, x2, y2, ls="-", color="#444444", lw=0.9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=lw, color=color,
                                     linestyle=ls, shrinkA=0, shrinkB=0, zorder=1))

    def txt(x, y, s, fs=4.7, ha="left", va="top", color="#111111", weight="normal"):
        ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color,
                linespacing=1.32, zorder=5, fontweight=weight)

    def inset(x, y, w, h):
        ia = ax.inset_axes([x, y, w, h], transform=ax.transData, zorder=5)
        ia.set_facecolor("#ffffff")
        for sp in ia.spines.values():
            sp.set_linewidth(0.45)
            sp.set_edgecolor("#999999")
        ia.tick_params(labelsize=3.3, length=1.5, width=0.35, pad=1.2)
        return ia

    c_in, e_in = "#edf2f8", "#4c72b0"
    c_phy, e_phy = "#e2f2f0", "#2a9d8f"
    c_met, e_met = "#fae8eb", "#c8445a"
    c_dec, e_dec = "#fdf0dc", "#c98a1b"
    c_fld, e_fld = "#eeeeee", "#777777"

    # ================= row 1 =================
    y1, h1 = 69.0, 29.0
    box(1.0, y1, 31.0, h1, "1  LES truth + virtual lidar", fc=c_in, ec=e_in, tc="#123a5e")
    txt(2.2, y1 + 24.2,
        "Input:\n"
        "LES of landing aircraft\n"
        "+ virtual RHI scans\n"
        "$\\Delta z$=35.6 m, $\\Delta\\phi$=0.2$^\\circ$\n"
        "Truth: $\\Gamma$, $r_c$, $b_0$, age;\n"
        "RV: $\\hat{\\Gamma}_{\\rm RV}$, $\\hat r_c$", fs=4.55)
    ia = inset(18.0, y1 + 10.5, 12.8, 11.5)
    X, Y = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(0, 1, 40))
    Z = (np.exp(-((X - 0.38) ** 2 + (Y - 0.45) ** 2) / 0.035)
         - np.exp(-((X + 0.38) ** 2 + (Y - 0.45) ** 2) / 0.035))
    ia.imshow(Z, cmap="RdBu_r", origin="lower", aspect="auto", vmin=-1, vmax=1)
    ia.axhline(8.0, color="#222222", lw=0.55, ls="--")
    ia.set_xticks([]); ia.set_yticks([])
    ia.text(0.5, 0.95, "range", transform=ia.transAxes, ha="center", va="top", fontsize=3.4, color="#555555")
    ia.text(0.02, 0.5, "height", transform=ia.transAxes, ha="left", va="center", rotation=90, fontsize=3.4, color="#555555")
    ia.text(0.67, 0.72, "+", transform=ia.transAxes, fontsize=5, ha="center", color="#8a1c2a")
    ia.text(0.28, 0.72, "−", transform=ia.transAxes, fontsize=5.5, ha="center", color="#123a5e")
    txt(2.2, y1 + 8.2,
        "paired: 2142 rows / 252 traj.\n"
        "full labels: 17 679 rows / 1121 traj.\n"
        "paired table: truth + RV; labels: truth", fs=4.55)

    box(34.0, y1, 31.0, h1, "2  Error propagation & observability", fc=c_phy, ec=e_phy, tc="#124a44")
    ia = inset(35.2, y1 + 12.5, 13.0, 10.0)
    rr = np.linspace(0.4, 12, 200)
    rc0 = 4.0
    v = rr / (rr ** 2 + rc0 ** 2)
    xi = 1.2 / (2 * np.sqrt(rr ** 2 + rc0 ** 2))
    va = v * np.arctan(xi) / xi
    ia.plot(rr, v / v.max(), color="#1a6fb0", lw=1.0, label="$v_r$")
    ia.plot(rr, va / v.max(), color="#c8445a", lw=1.0, ls="--", label="gate")
    ia.set_xlabel("$b$ (m)", fontsize=3.4, labelpad=0.4)
    ia.set_ylabel("norm.", fontsize=3.4, labelpad=0.4)
    ia.set_yticks([]); ia.set_xticks([0, 4, 8, 12])
    ia.legend(fontsize=3.0, frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    txt(49.2, y1 + 24.8,
        "RGA attenuation\n"
        "$A(b)=\\arctan\\xi/\\xi$\n"
        "core truncation\n"
        "$f_{\\rm core}(r_c)$\n"
        "observability $O$\n"
        "$\\Gamma_{\\min}\\!\\approx\\!2\\sqrt{2}\\,k\\sigma_n\\Delta z$", fs=4.55)
    txt(35.2, y1 + 0.8,
        "Net bias: predicted 1.078 vs observed 1.048",
        fs=4.55, va="bottom", color="#124a44", weight="bold")

    box(67.0, y1, 32.0, h1, "3  Correctability boundary", fc=c_met, ec=e_met, tc="#5b1d28")
    ia = inset(68.2, y1 + 7.6, 13.0, 13.8)
    names = ["$\\Gamma$", "$r_c$", "pos."]
    vals = [25.4, 1.9, 0.0]
    cols = ["#c8445a", "#e0a458", "#9a9a9a"]
    ia.bar(np.arange(3), vals, color=cols, width=0.62, edgecolor="#333333", lw=0.35)
    ia.set_xticks(np.arange(3)); ia.set_xticklabels(names)
    for i, v in enumerate(vals):
        ia.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=3.5)
    ia.set_ylim(0, 30)
    ia.set_ylabel("MAE red. %", fontsize=3.4, labelpad=0.4)
    ia.tick_params(labelsize=3.5)
    txt(82.3, y1 + 25.4,
        "Pair RV with truth\n"
        "leave-one-wind-out;\n"
        "score learnable\n"
        "bias $C_L=\\rho^2(e,z)$", fs=4.55)
    txt(82.3, y1 + 13.2,
        "$\\Gamma$: $C_L=0.16$, −25.4%\n"
        "$r_c$: −1.9%\n"
        "dist.: $C_L=0.007$, 0.0%", fs=4.5, color="#5b1d28")
    txt(68.2, y1 + 0.8,
        "Only $\\Gamma$ is learnable; position and $r_c$ are not",
        fs=4.55, va="bottom", color="#5b1d28", weight="bold")

    ax.plot([83.0, 83.0], [y1, 66.6], color="#555555", lw=0.9, zorder=1)
    ax.plot([83.0, 16.5], [66.6, 66.6], color="#555555", lw=0.9, zorder=1)
    arrow(16.5, 66.6, 16.5, 64.7, color="#555555")

    # ================= row 2 =================
    y2, h2 = 35.0, 29.0
    box(1.0, y2, 31.0, h2, "4  Uncertainty-aware calibration", fc=c_met, ec=e_met, tc="#5b1d28")
    ia = inset(2.0, y2 + 8.5, 14.2, 14.0)
    ia.set_xlim(0, 10); ia.set_ylim(0, 10); ia.axis("off")
    ia.add_patch(FancyBboxPatch((0.2, 3.6), 2.3, 2.8, boxstyle="round,pad=0,rounding_size=0.4",
                                fc="#f7d7dd", ec="#c8445a", lw=0.45))
    ia.text(1.35, 5.0, "features\nage, h, w", ha="center", va="center", fontsize=3.2)
    ia.add_patch(FancyBboxPatch((3.3, 3.6), 2.3, 2.8, boxstyle="round,pad=0,rounding_size=0.4",
                                fc="#ffffff", ec="#c8445a", lw=0.45))
    ia.text(4.45, 5.0, "softmax\ngate", ha="center", va="center", fontsize=3.2)
    for j, yy in enumerate([7.4, 5.5, 3.6, 1.7]):
        ia.add_patch(FancyBboxPatch((6.2, yy - 0.55), 1.8, 1.1, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc="#fff5f7", ec="#c8445a", lw=0.35))
        ia.text(7.1, yy, f"$E_{j+1}$", ha="center", va="center", fontsize=3.2)
    ia.add_patch(FancyBboxPatch((8.4, 3.6), 1.5, 2.8, boxstyle="round,pad=0,rounding_size=0.4",
                                fc="#ffffff", ec="#c8445a", lw=0.45))
    ia.text(9.15, 5.0, "$\\Sigma$", ha="center", va="center", fontsize=4.0)
    for yy in [7.4, 5.5, 3.6, 1.7]:
        ia.plot([5.6, 6.2], [5.0, yy], color="#c8445a", lw=0.4)
        ia.plot([8.0, 8.4], [yy, 5.0], color="#c8445a", lw=0.4)
    ia.annotate("", xy=(3.3, 5.0), xytext=(2.5, 5.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#444444", mutation_scale=4))
    ia.annotate("", xy=(6.2, 5.0), xytext=(5.6, 5.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#444444", mutation_scale=4))
    txt(17.0, y2 + 25.4,
        "MLP: 16.0 m$^2$/s (43%)\n"
        "compact gated: 18.2\n"
        "symbolic: 21.1\n"
        "ensemble $M=10$\n"
        "$\\sigma_{\\rm epi},\\sigma_{\\rm ale},\\sigma_{\\rm tot}$", fs=4.35)
    txt(2.2, y2 + 7.7,
        "MAE 28.2 → 16.0 m$^2$/s (43%)\n"
        "abstain top-20% $\\sigma_{\\rm epi}$: −11.6%\n"
        "low-$O$: $\\sigma_{\\rm epi}\\times1.9$", fs=4.45)

    box(34.0, y2, 31.0, h2, "5  Physical checks & P2P collapse", fc=c_phy, ec=e_phy, tc="#124a44")
    ia = inset(35.2, y2 + 8.5, 13.2, 14.0)
    tt = np.linspace(0.02, 2.0, 80)
    for k in range(8):
        ia.plot(tt, 1.0 - 0.35 * tt ** 1.5 + 0.05 * np.sin((k + 1) * tt), color="#b9b9b9", lw=0.35)
    ia.plot(tt, 1.0 - 0.35 * tt ** 1.5, color="#1a6fb0", lw=1.15)
    ia.plot(tt, 1.0 - 0.28 * tt ** 1.5 + 0.08 * (1 - np.exp(-tt)), color="#c8445a", lw=1.15, ls="--")
    ia.set_xlabel("$t^*$", fontsize=3.4, labelpad=0.4)
    ia.set_ylabel("$\\Gamma^*$", fontsize=3.4, labelpad=0.4)
    ia.set_xlim(0, 2); ia.set_ylim(0.1, 1.05)
    ia.tick_params(labelsize=3.3)
    ia.text(0.55, 0.55, "raw", transform=ia.transAxes, fontsize=3.1, color="#777777", ha="center")
    txt(49.2, y2 + 25.2,
        "K–J bound\n"
        "15.3% → 3.6%\n"
        "(truth 4.3%)\n"
        "monotonicity $\\rho$\n"
        "−0.814 → −0.922\n"
        "collapse spread\n"
        "0.1706 → 0.1177\n"
        "(truth 0.1131)", fs=4.55)
    txt(35.2, y2 + 0.8,
        "Calibration restores the P2P law; RF and GBDT agree",
        fs=4.45, va="bottom", color="#124a44", weight="bold")

    box(67.0, y2, 32.0, h2, "6  Identifiability → safe envelope", fc=c_dec, ec=e_dec, tc="#5c3c00")
    ia = inset(68.2, y2 + 9.5, 13.5, 12.8)
    tt = np.linspace(0.05, 2.0, 80)
    ytrue = 0.98 - 0.22 * tt - 0.25 * np.maximum(0, tt - 1.0)
    ypref = tt <= 1.45
    ia.plot(tt[ypref], ytrue[ypref], color="#222222", lw=1.0)
    ia.plot(tt[~ypref], ytrue[~ypref], color="#222222", lw=1.15)
    tt2 = np.linspace(1.45, 2.0, 30)
    ia.plot(tt2, 0.98 - 0.22 * tt2 - 0.25 * np.maximum(0, tt2 - 1.05), color="#c98a1b", lw=0.9, ls="-")
    ia.plot(tt2, 0.98 - 0.22 * tt2 - 0.25 * np.maximum(0, tt2 - 1.05) + 0.08, color="#c98a1b", lw=0.9, ls=":")
    ia.plot(tt2, np.full_like(tt2, 0.98 - 0.22 * 1.45), color="#2a9d8f", lw=0.9, ls="--")
    ia.axvline(1.45, color="#888888", lw=0.45, ls="--")
    ia.set_xlabel("$t^*$", fontsize=3.4, labelpad=0.4)
    ia.set_ylabel("$\\Gamma^*$", fontsize=3.4, labelpad=0.4)
    ia.set_xlim(0.4, 2); ia.set_ylim(0.15, 1.0)
    ia.tick_params(labelsize=3.3)
    txt(82.6, y2 + 25.4,
        "prefix fit, suffix test\n"
        "single vs hinge AICc\n"
        "two-stage: 69.6%\n"
        "90.4% for $t^*>3$\n"
        "$t_c\\approx1.1$", fs=4.5)
    txt(82.6, y2 + 15.0,
        "hinge + 95% env.\n"
        "fallback: hold-last\n"
        "under-pred. >5%\n"
        "14.2% → 7.0% (A)\n"
        "11.3% → 5.8% (B)", fs=4.45)
    txt(68.2, y2 + 0.8,
        "Hinge point forecast is unsafe; the mixed rule halves it",
        fs=4.45, va="bottom", color="#5c3c00", weight="bold")

    arrow(32.0, y2 + h2 / 2, 34.0, y2 + h2 / 2)
    arrow(65.0, y2 + h2 / 2, 67.0, y2 + h2 / 2)

    # ================= bottom field branch =================
    y3, h3 = 4.0, 25.5
    ax.text(1.0, y3 + h3 + 2.1, "Field-data branch (unlabeled): weak labels + negative control",
            fontsize=5.9, style="italic", color="#444444", va="center")
    box(1.0, y3, 22.0, h3, "IEEE Wind3D 6000", fc=c_fld, ec=e_fld, tc="#333333", title_fs=6.0)
    ia = inset(2.0, y3 + 9.6, 12.8, 10.6)
    rng = np.random.default_rng(2)
    Zf = rng.normal(0, 0.22, (45, 60))
    yy, xx = np.mgrid[0:45, 0:60]
    Zf += 0.9 * np.exp(-((xx - 22) ** 2 / 30 + (yy - 20) ** 2 / 16)) \
          + 0.9 * np.exp(-((xx - 34) ** 2 / 30 + (yy - 25) ** 2 / 16))
    ia.imshow(Zf, cmap="RdBu_r", origin="lower", aspect="auto")
    ia.set_xticks([]); ia.set_yticks([])
    txt(2.2, y3 + 7.0, "113 RHI scans, 56 range gates\nno truth labels", fs=4.55)

    box(25.0, y3, 27.5, h3, "2-D RV map → weak labels", fc=c_met, ec=e_met, tc="#5b1d28", title_fs=6.0)
    ia = inset(26.2, y3 + 6.5, 10.8, 10.5)
    ia.set_xlim(0, 10); ia.set_ylim(0, 10); ia.axis("off")
    ia.add_patch(plt.Circle((3.2, 5.0), 1.15, fc="#d6e6f5", ec="#1a6fb0", lw=0.6))
    ia.add_patch(plt.Circle((6.8, 5.0), 1.15, fc="#f6d5da", ec="#c8445a", lw=0.6))
    ia.annotate("", xy=(3.2, 7.0), xytext=(3.2, 6.2), arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#1a6fb0"))
    ia.annotate("", xy=(6.8, 3.0), xytext=(6.8, 3.8), arrowprops=dict(arrowstyle="-|>", lw=0.5, color="#c8445a"))
    ia.text(5.0, 8.6, "dipole pairing", ha="center", fontsize=3.2, color="#333333")
    txt(38.0, y3 + 18.0,
        "Gaussian smooth,\n"
        "SNR mask\n"
        "pair +/− peaks\n"
        "→ 54/113 scans (47.8%)\n"
        "→ 160 weak labels\n"
        "back-end only", fs=4.5)

    box(54.5, y3, 26.0, h3, "Calibrator + negative control", fc=c_met, ec=e_met, tc="#5b1d28", title_fs=6.0)
    ia = inset(55.6, y3 + 6.5, 11.0, 10.5)
    ia.set_xlim(0, 10); ia.set_ylim(0, 10); ia.axis("off")
    ia.text(5, 8.2, "weak $\\hat\\Gamma$", ha="center", fontsize=3.4)
    ia.add_patch(FancyArrowPatch((3.0, 6.8), (7.0, 6.8), arrowstyle="-|>", mutation_scale=5, lw=0.5, color="#444444"))
    ia.add_patch(FancyBboxPatch((1.2, 3.8), 7.6, 2.2, boxstyle="round,pad=0,rounding_size=0.4", fc="#fff5f7", ec="#c8445a", lw=0.45))
    ia.text(5, 4.9, "DLR-trained calibrator", ha="center", va="center", fontsize=3.2)
    ia.text(5, 1.8, "$\\Gamma_{\\rm corr}\\pm\\sigma$", ha="center", fontsize=3.4)
    txt(67.5, y3 + 18.0,
        "$\\Gamma$ + uncertainty\n"
        "pure-wind control:\n"
        "0/936 false positives\n"
        "400/400 vortex scans\n"
        "threshold-robust", fs=4.45)

    box(82.0, y3, 17.0, h3, "Operational output", fc=c_dec, ec=e_dec, tc="#5c3c00", title_fs=6.0)
    txt(83.2, y3 + 19.2,
        "if $O\\geq2$:\n"
        "  calibrated $\\Gamma$ +\n"
        "  upper envelope\n"
        "  → spacing release\n\n"
        "if $O<2$:\n"
        "  abstain / hold-last\n"
        "  → conservative", fs=4.45)
    arrow(23.0, y3 + h3 / 2, 25.0, y3 + h3 / 2)
    arrow(52.5, y3 + h3 / 2, 54.5, y3 + h3 / 2)
    arrow(80.5, y3 + h3 / 2, 82.0, y3 + h3 / 2)

    ax.plot([67.5, 67.5], [y3 + h3, 32.7], color="#999999", lw=0.8, ls="--", zorder=1)
    arrow(67.5, 32.7, 67.5, y3 + h3, ls="--", color="#999999")
    ax.text(68.3, 32.8, "model reuse (no retraining)", fontsize=4.4, color="#666666", va="center")

    ax.text(1.0, 99.4, "Truth-referenced branch  (DLR LES + virtual lidar)", fontsize=6.6,
            style="italic", color="#444444", va="center")
    ax.text(98.8, 99.4, "red = modules proposed in this work", fontsize=4.6,
            color="#666666", va="center", ha="right")
    fig.tight_layout(pad=0.15)
    save(fig, "fig1_framework.pdf")


def fig_framework():
    """Run the current four-module Fig. 1 generator."""
    import runpy
    runpy.run_path(os.path.join(HERE, "make_fig1_restructured.py"), run_name="__main__")


# ----------------------------------------------------------------------------
# Figure 2  Three-parameter correctability boundary
# ----------------------------------------------------------------------------
def fig_correctability():
    pv = load_json("paper_values.json")
    cr = load_json("direction_a_cr_report.json")["summary"]["mean_cr_improve_pct"]
    da = load_json("direction_a_report.json")["A2_correction"]["mean_improvement_pct"]
    vals = [pv["circulation_linear_reduction_pct"], cr, da]
    labels = ["Circulation  $\\Gamma$", "Core radius  $r_c$", "Vortex position"]
    cols = [C_GATED, C_WARN, "#9a9a9a"]

    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    bars = ax.bar(labels, vals, color=cols, width=0.56, edgecolor="#333333", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylabel("MAE reduction by linear correction (%)")
    ax.set_ylim(0, 30)
    ax.axhline(0, color="#333333", lw=0.6)
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig2_correctability.pdf")


# ----------------------------------------------------------------------------
# Figure 3  Gated per-wind MAE
# ----------------------------------------------------------------------------
def fig_perwind():
    d = load_json("wp3_baselines_ci.json")["summary"]
    winds = [f"{float(k):.1f}" for k in d["raw"]["per_wind_mae"].keys()]
    raw = list(d["raw"]["per_wind_mae"].values())
    lin = list(d["global_linear"]["per_wind_mae"].values())
    gat = list(d["gated_moe_wind"]["per_wind_mae"].values())
    mlp = list(d["mlp_full"]["per_wind_mae"].values())

    x = np.arange(len(winds))
    w = 0.20
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x - 1.5 * w, raw, w, label="Raw RV", color=C_RV, edgecolor="#333333", linewidth=0.4)
    ax.bar(x - 0.5 * w, lin, w, label="Global linear", color=C_LIN, edgecolor="#333333", linewidth=0.4)
    ax.bar(x + 0.5 * w, gat, w, label="Gated", color=C_GATED, edgecolor="#333333", linewidth=0.4)
    ax.bar(x + 1.5 * w, mlp, w, label="Feature MLP", color="#2e7d32", edgecolor="#333333", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(winds)
    ax.set_xlabel("Crosswind case (m/s)")
    ax.set_ylabel("Circulation MAE (m$^2$/s)")
    ax.set_ylim(0, 48)
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              frameon=False, handlelength=1.2, columnspacing=0.8, fontsize=7)
    fig.tight_layout()
    save(fig, "fig3_gated_perwind.pdf")


# ----------------------------------------------------------------------------
# Figure 4  Physical consistency (three panels, full text width)
# ----------------------------------------------------------------------------
def fig_physics():
    p = load_json("physics_check_report.json")
    keys = ["raw", "linear", "gated", "true"]
    methods = ["Raw", "Linear", "Gated", "Truth"]
    cols = [C_RV, C_LIN, C_GATED, C_TRUTH]

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.05))

    # (a) K-J violation
    a = axes[0]
    v1 = [p["P1_kj_upper_bound"][k]["violation_pct"] for k in keys]
    b1 = a.bar(methods, v1, color=cols, edgecolor="#333333", linewidth=0.4, width=0.62)
    for b, v in zip(b1, v1):
        a.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2)
    a.set_ylabel("Violation rate (%)")
    a.set_title("(a) Kutta-Joukowski bound")
    a.set_ylim(0, 18.5)
    a.grid(axis="y", alpha=0.25, lw=0.4)
    a.set_axisbelow(True)

    # (b) decay monotonicity
    b = axes[1]
    v2 = [p["P2_decay_monotonicity"][k]["spearman_rho"] for k in keys]
    b2 = b.bar(methods, v2, color=cols, edgecolor="#333333", linewidth=0.4, width=0.62)
    for bb, v in zip(b2, v2):
        b.text(bb.get_x() + bb.get_width() / 2, v - 0.04, f"{v:.3f}", ha="center", va="top", fontsize=6.2)
    b.set_ylabel("Spearman $\\rho$ ($\\Gamma/\\Gamma_0$ vs age)")
    b.set_title("(b) Decay monotonicity")
    b.set_ylim(-1.12, 0.05)
    b.axhline(0, color="#333333", lw=0.5)
    b.grid(axis="y", alpha=0.25, lw=0.4)
    b.set_axisbelow(True)

    # (c) B-H peak velocity
    c = axes[2]
    v3 = [p["P3_bh_peak_velocity"][k]["vmax_mae"] for k in keys[:3]]
    b3 = c.bar(methods[:3], v3, color=cols[:3], edgecolor="#333333", linewidth=0.4, width=0.62)
    for bb, v in zip(b3, v3):
        c.text(bb.get_x() + bb.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2)
    c.set_ylabel("Peak-velocity MAE (m/s)")
    c.set_title("(c) Burnham-Hallock peak")
    c.set_ylim(0, 0.66)
    c.grid(axis="y", alpha=0.25, lw=0.4)
    c.set_axisbelow(True)

    for ax in axes:
        ax.tick_params(axis="x", labelsize=6.6)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4_physics.pdf")


# ----------------------------------------------------------------------------
# Figure 5  P2P dimensionless collapse
# ----------------------------------------------------------------------------
def fig_collapse():
    c = load_json("wp3_baselines_ci.json")["collapse_test"]["metrics"]
    t = np.linspace(0, 2, 20)
    fig, ax = plt.subplots(figsize=(3.3, 2.55))
    for key, color, marker, lab in [
        ("G_rv", C_RV, "s", "Raw RV"),
        ("G_gated", C_GATED, "o", "Gated"),
        ("G_true", C_TRUE, "^", "Truth"),
    ]:
        spread = c[key]["inter_curve_MAD_over_median"]
        ax.plot(t, c[key]["median_curve_at_grid"], marker=marker, ms=2.6, lw=1.1,
                color=color, label=f"{lab} (spread = {spread:.4f})")
    ax.set_xlabel("Normalized time $t^* = t/t_0$")
    ax.set_ylabel("Normalized circulation $\\Gamma^* = \\Gamma/\\Gamma_0$")
    ax.set_xlim(-0.03, 2.05)
    ax.set_ylim(0.69, 1.03)
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, handlelength=1.4)
    fig.tight_layout()
    save(fig, "fig5_collapse.pdf")


# ----------------------------------------------------------------------------
# Figure 6  Two-stage window effect
# ----------------------------------------------------------------------------
def fig_window():
    d = load_json("p2p_full_labels_report.json")
    keys = list(d["by_coverage_bin"].keys())
    pretty = {"t*<1.5": "$t^*<1.5$", "1.5-2": "1.5-2", "2-3": "2-3", ">3": "$t^*>3$"}
    bins = [pretty.get(k, k) for k in keys]
    frac = [d["by_coverage_bin"][k]["two_stage_aicc_frac"] * 100 for k in keys]
    ns = [d["by_coverage_bin"][k]["n"] for k in keys]
    overall = d["two_stage_better_aicc_frac"] * 100

    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    cols = ["#c9d6e3", "#8fb8d8", "#5a9bd4", "#1a6fb0"]
    bars = ax.bar(bins, frac, color=cols, edgecolor="#333333", linewidth=0.5, width=0.62)
    for b, v, n in zip(bars, frac, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=6.8, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, 4.0, f"n={n}", ha="center", va="bottom",
                fontsize=6.0, color="white")
    ax.axhline(overall, ls="--", color=C_GATED, lw=0.9,
               label=f"Overall: {overall:.1f}%")
    ax.set_ylabel("Two-stage preference by AICc (%)")
    ax.set_xlabel("Observation-window coverage $t^*$")
    ax.set_ylim(0, 106)
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "fig6_window.pdf")


# ----------------------------------------------------------------------------
# Figure 7  Delta AICc by trajectory length
# ----------------------------------------------------------------------------
def fig_daicc():
    rows = list(csv.DictReader(open(os.path.join(RES, "p2p_n8_aicc_rows.csv"), encoding="utf-8-sig")))
    by_n = {}
    for r in rows:
        try:
            n = int(float(r["n"]))
            v = float(r["delta_aicc_hinge"])
        except (ValueError, TypeError):
            continue
        if np.isfinite(v):
            by_n.setdefault(n, []).append(v)

    groups = [
        ("8", by_n.get(8, [])),
        ("9-16", [v for n, vs in by_n.items() if 9 <= n <= 16 for v in vs]),
        (">16", [v for n, vs in by_n.items() if n > 16 for v in vs]),
    ]
    labels = [g[0] for g in groups if len(g[1])]
    vals = [np.asarray(g[1]) for g in groups if len(g[1])]

    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    bp = ax.boxplot(vals, tick_labels=labels, patch_artist=True, widths=0.52,
                    medianprops=dict(color="black", lw=1.0),
                    boxprops=dict(edgecolor="#333333", linewidth=0.6),
                    whiskerprops=dict(linewidth=0.6),
                    capprops=dict(linewidth=0.6),
                    flierprops=dict(marker=".", markersize=1.8, alpha=0.35))
    for p in bp["boxes"]:
        p.set_facecolor("#9ecae1")
    ax.axhline(0, color=C_GATED, ls="--", lw=0.9, label="$\\Delta$AICc = 0 (tie)")
    ax.set_xlabel("Trajectory length $n$ (points)")
    ax.set_ylabel("$\\Delta$AICc (hinge $k=4$ $-$ single $k=2$)")
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    save(fig, "fig7_daicc_by_n.pdf")


# ----------------------------------------------------------------------------
# Figure 8  Observation-domain time-scale bias (full text width)
# ----------------------------------------------------------------------------
def fig_taubias():
    d = load_json("oc_tau_validation_results.json")
    loco = d["loco"]
    labels = ["P2P\nbaseline", "Global\nscalar", "Scalar +\n$h_0/b_0$, wind"]
    lm = [loco["tau_P2P_baseline"]["logMAE"], loco["scalar_phi"]["logMAE"], loco["h_b_wind_phi"]["logMAE"]]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.15),
                                 gridspec_kw={"width_ratios": [1.0, 1.25]})
    bars = a1.bar(labels, lm, color=[C_RV, C_LIN, C_GATED], edgecolor="#333333",
                  linewidth=0.4, width=0.58)
    for b, v in zip(bars, lm):
        a1.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    a1.set_ylabel("log-scale MAE (leave-one-case-out)")
    a1.set_title("(a) Correction of time-scale bias")
    a1.set_ylim(0, 3.35)
    a1.grid(axis="y", alpha=0.25, lw=0.4)
    a1.set_axisbelow(True)

    ratios = []
    with open(os.path.join(RES, "oc_tau_validation_rows.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                v = float(r["log_phi"])
            except (ValueError, TypeError):
                continue
            if np.isfinite(v):
                ratios.append(np.exp(v))
    ratios = np.asarray(ratios)
    lo, hi = np.log10(ratios.min()), np.log10(ratios.max())
    bins = np.logspace(lo, hi, 36)
    a2.hist(ratios, bins=bins, color="#6a5acd", edgecolor="white", linewidth=0.25)
    a2.set_xscale("log")
    a2.axvline(d["phi_median"], color=C_GATED, ls="--", lw=1.0,
               label=f"median = {d['phi_median']:.2f}")
    a2.set_xlabel("$\\tau_{\\rm obs}/\\tau_{\\rm P2P}$ (log scale)")
    a2.set_ylabel("Count")
    a2.set_title("(b) Observed / theoretical time scale")
    a2.legend(frameon=False)
    a2.grid(alpha=0.2, lw=0.4)
    a2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig9_tau_bias.pdf")


# ----------------------------------------------------------------------------
# Figure 9  Negative control on background-wind scans (full text width)
# ----------------------------------------------------------------------------
def fig_negctrl():
    d = load_json("fpr_experiment_report.json")
    det = [d["W_loose_detected_scans"] / d["n_W_scans"] * 100,
           d["pos_loose_detected_scans"] / d["n_pos_scans"] * 100]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 2.15),
                                 gridspec_kw={"width_ratios": [1.0, 1.25]})
    labels = ["Pure wind\n(W class)", "Vortex-containing\n(positive)"]
    bars = a1.bar(labels, det, color=[C_ACC, C_GATED], edgecolor="#333333",
                  linewidth=0.4, width=0.52)
    counts = [f"{d['W_loose_detected_scans']}/{d['n_W_scans']}",
              f"{d['pos_loose_detected_scans']}/{d['n_pos_scans']}"]
    for b, v, cnt in zip(bars, det, counts):
        a1.text(b.get_x() + b.get_width() / 2, v + 3, f"{cnt}\n({v:.0f}%)", ha="center",
                va="bottom", fontsize=6.5, fontweight="bold")
    a1.set_ylabel("Scans with detected dipole (%)")
    a1.set_ylim(0, 125)
    a1.set_title("(a) Scan-level detection")
    a1.grid(axis="y", alpha=0.25, lw=0.4)
    a1.set_axisbelow(True)

    rows = d["strength_ablation"]
    thr = [r["strength_thr"] for r in rows]
    pos = [r["pos_voxel_frac"] * 100 for r in rows]
    wfp = [r["W_scan_false_positive"] for r in rows]
    a2.plot(thr, pos, "s-", color=C_GATED, ms=3.2, lw=1.0, label="Vortex-containing")
    a2.plot(thr, wfp, "o--", color=C_ACC, ms=3.4, lw=1.0, label="Pure wind (false positives)")
    a2.set_xlabel("Dipole strength threshold")
    a2.set_ylabel("Scans detected (%)")
    a2.set_ylim(-6, 112)
    a2.set_title("(b) Threshold robustness")
    a2.grid(alpha=0.2, lw=0.4)
    a2.set_axisbelow(True)
    a2.legend(loc="center left", frameon=False)

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig8_negative_control.pdf")


if __name__ == "__main__":
    fig_framework()
    fig_correctability()
    fig_perwind()
    fig_physics()
    fig_collapse()
    fig_window()
    fig_daicc()
    fig_taubias()
    fig_negctrl()
    print("all figures written to", FIG)
