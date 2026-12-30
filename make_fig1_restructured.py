#!/usr/bin/env python3
"""Generate the revised four-module framework used as Fig. 1."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Rectangle
import numpy as np

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#18324A"
TEXT = "#263746"
MUTED = "#5D6C78"
ARROW = "#536878"
COLORS = [
    ("#EAF2F8", "#3973A5"),
    ("#E9F5F0", "#2E7D6B"),
    ("#F1EEF8", "#7562A6"),
    ("#FFF3E2", "#B77824"),
]

fig = plt.figure(figsize=(7.5, 5.05), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")


def box(x, y, w, h, fc, ec, radius=0.010, lw=0.9, z=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.003,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(x1, y1, x2, y2, color=ARROW, lw=1.05, ls="-", z=5):
    patch = FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9.5,
        linewidth=lw, color=color, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def txt(x, y, text, size=6.2, color=TEXT, weight="normal", ha="left", va="center", **kwargs):
    return ax.text(
        x, y, text, fontsize=size, color=color, fontweight=weight,
        ha=ha, va=va, linespacing=1.22, zorder=8, **kwargs,
    )


def result_badge(x, y, w, title, value, fc, color, value_size=6.6):
    box(x, y, w, 0.074, fc, "none", radius=0.006, lw=0)
    txt(x + w / 2, y + 0.050, title, 5.7, color, "bold", ha="center")
    txt(x + w / 2, y + 0.022, value, value_size, color, "bold", ha="center")


# Title band
ax.add_patch(Rectangle((0, 0.930), 1, 0.070, facecolor=NAVY, edgecolor="none"))
txt(0.032, 0.968, "Reliability-aware wake-vortex retrieval and forecasting", 11.4, "white", "bold")
txt(
    0.032, 0.943,
    "Doppler lidar  ·  measurement physics  ·  calibrated circulation  ·  conservative decay envelope",
    6.4, "#DCE7EF",
)
txt(0.030, 0.905, "TRUTH-REFERENCED DEVELOPMENT  ·  DLR LES + VIRTUAL LIDAR", 6.5, NAVY, "bold")
txt(0.970, 0.905, "paired retrievals + simulation truth", 5.8, MUTED, ha="right")

# Four main steps
xs = [0.025, 0.2675, 0.5100, 0.7525]
w, y, h = 0.2225, 0.375, 0.500
heads = [
    "Measurement error\nand observability",
    "Correctability\nand calibration",
    "Uncertainty and\nphysical validity",
    "Decay identification\nand forecast envelope",
]
for i, x in enumerate(xs):
    fc, ec = COLORS[i]
    box(x, y, w, h, fc, ec, lw=1.1)
    ax.add_patch(Rectangle((x, y + h - 0.078), w, 0.078, facecolor=ec, edgecolor="none", zorder=2))
    ax.add_patch(Circle((x + 0.023, y + h - 0.039), 0.015, facecolor="white", edgecolor="none", zorder=4))
    txt(x + 0.023, y + h - 0.039, str(i + 1), 7.5, ec, "bold", ha="center")
    txt(x + 0.045, y + h - 0.039, heads[i], 6.8 if i < 3 else 6.25, "white", "bold")

for i in range(3):
    arrow(xs[i] + w + 0.003, 0.630, xs[i + 1] - 0.004, 0.630)

# 1. Measurement physics
x = xs[0]
txt(x + 0.018, 0.770, "Range-gate averaging", 5.8, MUTED)
px = np.linspace(0, 1, 100)
xx = x + 0.025 + (w - 0.050) * px
y0, y1 = 0.689, 0.748
raw = np.exp(-((px - 0.5) / 0.20) ** 2)
smooth = 0.50 * np.exp(-((px - 0.5) / 0.30) ** 2)
ax.plot(xx, y0 + (y1 - y0) * raw, color=COLORS[0][1], lw=1.15, zorder=6)
ax.plot(xx, y0 + (y1 - y0) * smooth, color="#C65D4B", lw=1.15, zorder=6)
ax.plot([xx[0], xx[-1]], [y0, y0], color="#9AA8B3", lw=0.55, zorder=5)
txt(xx[-1], 0.751, "raw", 4.9, COLORS[0][1], ha="right")
txt(xx[-1], 0.707, "averaged", 4.9, "#C65D4B", ha="right")
txt(x + 0.018, 0.658, "B–H profile fitting\nFinite-radius reference circulation", 6.0, TEXT, va="top")
box(x + 0.016, 0.551, w - 0.032, 0.058, "white", "#B9CCDA", radius=0.006, lw=0.6)
txt(x + w / 2, 0.580, r"Outputs:  $A_{\rm fit}/f_{\rm core}$,  $O$,  $\Gamma_{\min}$", 6.2, NAVY, ha="center")
txt(x + w / 2, 0.521, r"Observability threshold:  $O \geq 2$", 5.9, MUTED, ha="center")
result_badge(x + 0.016, 0.397, w - 0.032, "Net circulation bias", "+7.8% pred.  |  +4.8% obs.", "#DCEAF4", NAVY)

# 2. Correctability and calibration
x = xs[1]
txt(x + 0.018, 0.770, "Linear error reduction", 5.8, MUTED)
for j, (label, value, value_text) in enumerate([("Γ", 1.0, "25.4%"), ("rc", 0.075, "1.9%"), ("position", 0.015, "0.0%")]):
    yy = 0.739 - j * 0.032
    txt(x + 0.018, yy, label, 5.8, TEXT)
    bx = x + 0.073
    ax.add_patch(Rectangle((bx, yy - 0.006), 0.073, 0.012, facecolor="#D8E2E7", edgecolor="none"))
    ax.add_patch(Rectangle((bx, yy - 0.006), 0.073 * value, 0.012, facecolor=COLORS[1][1], edgecolor="none"))
    txt(x + w - 0.015, yy, value_text, 5.6, TEXT, ha="right")
txt(x + 0.018, 0.628, "Primary: feature-rich MLP\nReferences: RF · HGB · gated MoE", 6.0, TEXT, va="top")
box(x + 0.016, 0.522, w - 0.032, 0.064, "white", "#BBD8CE", radius=0.006, lw=0.6)
txt(x + w / 2, 0.554, "Four-variable symbolic surrogate\n" + r"$f(\hat{\Gamma},t_{\rm age},h,w)$", 5.9, NAVY, ha="center")
txt(x + w / 2, 0.495, "Physics-only and hybrid controls", 5.6, MUTED, ha="center")
result_badge(x + 0.016, 0.397, w - 0.032, "Calibration MAE", r"28.18 $\rightarrow$ 16.01 m$^2$/s", "#DCEFE8", "#205F52")

# 3. Uncertainty and validity
x = xs[2]
txt(x + 0.018, 0.770, "Heteroscedastic ensemble  (M = 10)", 5.7, MUTED)
px = np.linspace(0, 1, 80)
xx = x + 0.025 + (w - 0.050) * px
mid = 0.727 - 0.026 * px + 0.006 * np.sin(2 * np.pi * px)
band = 0.010 + 0.009 * px
ax.fill_between(xx, mid - band, mid + band, color="#CFC6E2", alpha=0.90, zorder=5)
ax.plot(xx, mid, color=COLORS[2][1], lw=1.15, zorder=6)
txt(x + w / 2, 0.674, r"$\bar{\mu}$   ·   $\sigma_{\rm ale}$   ·   $\sigma_{\rm epi}$   ·   $\sigma_{\rm tot}$", 6.1, NAVY, ha="center")
txt(x + 0.018, 0.651, "P2P collapse · K–J bound\nPeak-velocity error\nSmoothing and shrinkage controls", 5.7, TEXT, va="top")
box(x + 0.016, 0.520, w - 0.032, 0.066, "white", "#D3C9E3", radius=0.006, lw=0.6)
txt(x + w / 2, 0.553, "Decision gate\n" + r"Prefer $\sigma_{\rm tot}$ or observability", 5.9, NAVY, ha="center")
txt(x + w / 2, 0.493, "Joint rule: no gain; one wind fold rejected", 5.35, MUTED, ha="center")
result_badge(x + 0.016, 0.397, w - 0.032, "Top-20% abstention", "11.4% lower retained MAE", "#E7E0F1", "#584482")

# 4. Decay identification and conservative envelope
x = xs[3]
txt(x + 0.018, 0.770, "Window and sampling-density controls", 5.45, MUTED)
px = np.linspace(0, 1, 100)
xx = x + 0.025 + (w - 0.050) * px
curve = 0.749 - 0.018 * px - 0.062 * np.maximum(0, px - 0.48)
envelope = curve + 0.014 + 0.008 * px
ax.fill_between(xx, curve, envelope, color="#F4D7A9", alpha=0.95, zorder=5)
ax.plot(xx, curve, color=COLORS[3][1], lw=1.15, zorder=6)
ax.plot([xx[48], xx[48]], [0.680, 0.758], color="#8B939A", lw=0.6, ls="--", zorder=5)
txt(x + w / 2, 0.665, "AICc: single segment vs. hinge", 5.9, NAVY, ha="center")
box(x + 0.016, 0.515, w - 0.032, 0.112, "white", "#E7CEAA", radius=0.006, lw=0.6)
txt(x + 0.027, 0.606, "Hinge supported?", 6.0, NAVY, "bold", va="top")
txt(x + 0.027, 0.578, "Yes  →  hinge + upper envelope", 5.55, TEXT, va="top")
txt(x + 0.027, 0.543, "No    →  hold-last fallback", 5.55, TEXT, va="top")
txt(x + w / 2, 0.488, "Long- and short-horizon backtests\nEarly release is protocol-dependent", 5.45, MUTED, ha="center")
result_badge(x + 0.016, 0.397, w - 0.032, "Severe under-prediction", r"A: 14.2 $\rightarrow$ 7.0%  ·  B: 11.3 $\rightarrow$ 5.8%", "#F9E7CB", "#8B5715", value_size=5.7)

# Direct physics-to-gate relationship
bx1, bx3 = xs[0] + w / 2, xs[2] + w / 2
ax.plot([bx1, bx1], [0.375, 0.352], color="#7D8B96", lw=0.75, ls=(0, (3, 2)), zorder=5)
ax.plot([bx1, bx3], [0.352, 0.352], color="#7D8B96", lw=0.75, ls=(0, (3, 2)), zorder=5)
arrow(bx3, 0.352, bx3, 0.374, color="#7D8B96", lw=0.75, ls=(0, (3, 2)))
txt((bx1 + bx3) / 2, 0.335, "observability informs the rejection gate", 5.3, MUTED, ha="center")

# Field application branch
ax.add_patch(Rectangle((0, 0.015), 1, 0.295, facecolor="#F5F7F9", edgecolor="none"))
txt(0.030, 0.283, "UNLABELLED FIELD APPLICATION  ·  WIND3D 6000", 6.5, NAVY, "bold")
txt(0.970, 0.283, "DLR-trained models · inference only", 5.8, MUTED, ha="right")
txt(0.030, 0.250, "Controls: 400/400 vortex scans detected · 0 false detections in 936 pure-wind scans", 5.4, MUTED)
txt(0.970, 0.250, "No field circulation truth", 5.4, MUTED, ha="right")

fy, fh = 0.075, 0.137
field_boxes = [
    (0.030, 0.155, "Field RHI scans", "113 scans · 56 gates\nRV map + SNR mask"),
    (0.225, 0.155, "Weak labels", "Dipole pairing\n54 scans · 160 labels"),
    (0.420, 0.190, "Shared inference", "Calibrated circulation\nObservability + uncertainty"),
    (0.650, 0.135, "Decision", "Accept estimate\nor abstain"),
    (0.825, 0.145, "Output", "Circulation + envelope\nor hold-last fallback"),
]
for bx, bw, head, body in field_boxes:
    box(bx, fy, bw, fh, "white", "#9AAAB6", radius=0.008, lw=0.8)
    txt(bx + 0.012, fy + fh - 0.029, head, 6.4, NAVY, "bold", va="top")
    txt(bx + 0.012, fy + fh - 0.070, body, 5.65, TEXT, va="top")
for i in range(len(field_boxes) - 1):
    bx, bw = field_boxes[i][0], field_boxes[i][1]
    nx = field_boxes[i + 1][0]
    arrow(bx + bw + 0.005, fy + fh / 2, nx - 0.005, fy + fh / 2, lw=0.9)

txt(
    0.030, 0.038,
    "Readout: calibrated circulation and a conservative envelope when supported; otherwise explicit abstention or hold last.",
    5.9, NAVY, "bold",
)

fig.savefig(OUT / "fig1_framework.pdf", facecolor="white")
for extension in ("png", "svg"):
    fig.savefig(
        OUT / f"fig1_framework_restructured_preview.{extension}",
        dpi=320 if extension == "png" else None,
        facecolor="white",
    )
print(OUT / "fig1_framework.pdf")
