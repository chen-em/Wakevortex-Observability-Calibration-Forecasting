#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP2: semi-analytical error propagation for Doppler-lidar wake-vortex circulation.

Two physical mechanisms are derived and propagated to the RV retrieval:

1. Range-gate averaging (RGA).  A lidar does not sample a point but averages the
   line-of-sight (LOS) velocity over a sensing volume of length dz.  For a
   Burnham-Hallock (B-H) vortex the LOS velocity along a beam with impact
   parameter b is a Lorentzian in the along-beam coordinate s:
       v_r(s; b) = -Gamma * b / (2*pi*( (s-s0)^2 + b^2 + rc^2 )).
   Averaging over a boxcar gate of length dz gives the closed-form attenuation
       A(b; rc, dz) = atan( xi ) / xi,   xi = dz / (2*sqrt(b^2 + rc^2)).
   The tangential peak of the un-averaged B-H vortex is v_max = Gamma/(4*pi*rc);
   after RGA the LOS peak is reduced by A(b_peak).

2. Core truncation of the truth label.  The DLR truth circulation is the disc
   averaged circulation Gamma_5-15 = 0.1 * integral_5^15 Gamma(r) dr.  For a B-H
   profile Gamma(r) = Gamma_inf * r^2/(r^2+rc^2), so
       f_core(rc) = Gamma_5-15 / Gamma_inf
                  = 1 - (rc/10) * ( atan(15/rc) - atan(5/rc) ).
   The RV retrieval fits the un-averaged point B-H model, so its fitted Gamma is
   compared with Gamma_inf, whereas the label is Gamma_5-15.

The two mechanisms act in opposite directions:
   Gamma_RV / Gamma_5-15  ~  [Gamma_fit(Gamma_inf; RGA) / Gamma_inf] / f_core(rc).

We propagate RGA through the actual RV estimator geometry (1-D LOS profile at
the vortex range, fitted by un-averaged B-H) by numerical least squares, and
validate the predicted net bias against the DLR labels_with_rv table.

Finally, an observability criterion is derived: the RGA-filtered LOS peak must
remain above the turbulence/noise velocity floor k*sigma_n,
   O = A_comb * Gamma / (4*pi*rc*sigma_n) >= k
which yields the minimum retrievable circulation Gamma_min(rc, dz, dphi, R, sigma_n).

Outputs: results/wp2_error_propagation.json
         figs/fig_wp2_errorprop.pdf
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import erf
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ---- DLR virtual lidar parameters (Wartha et al. 2025, Optics Express) ----
DZ = 35.6          # sensing volume length [m] (FWHM of range-gate weighting)
DR = 3.0           # range-gate spacing [m]
DPHI_DEG = 0.2     # elevation-angle resolution [deg]
OMEGA_S = 4.0      # scanning rate [deg/s]
SIGMA_G = DZ / 2.354820045  # Gaussian window std corresponding to FWHM = DZ
K_OBS = 2.0        # peak-SNR threshold for observability


# =============================================================================
# 1. Analytical factors
# =============================================================================
def f_core(rc):
    """Gamma_5-15 / Gamma_inf for a B-H vortex of core radius rc."""
    rc = np.asarray(rc, dtype=float)
    return 1.0 - (rc / 10.0) * (np.arctan(15.0 / rc) - np.arctan(5.0 / rc))


def a_boxcar_peak(rc, dz=DZ):
    """RGA attenuation of the LOS peak at b = rc for a boxcar gate of length dz."""
    rc = np.asarray(rc, dtype=float)
    a = np.sqrt(2.0) * rc
    xi = dz / (2.0 * a)
    return np.arctan(xi) / xi


def a_boxcar_peak_limit(rc, dz=DZ):
    """Long-gate asymptote of a_boxcar_peak: ~ pi*rc/(sqrt(2)*dz)."""
    return np.pi * np.asarray(rc, dtype=float) / (np.sqrt(2.0) * dz)


def _gl_nodes(a, b, n):
    t, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * t + 0.5 * (a + b), 0.5 * (b - a) * w


def a_peak_numeric(rc, dz=DZ, dphi_deg=0.0, R=0.0, window="boxcar", n=14):
    """2-D average (along-LOS gate x transverse angular window) of the B-H LOS
    profile, normalized by the un-averaged tangential peak Gamma/(4*pi*rc).

    Returns the peak attenuation factor (max over impact parameter b).
    """
    if dz <= 0:
        return 1.0
    b = np.linspace(0.02 * rc, 4.0 * rc, 160)
    u, wu = _gl_nodes(-dz / 2.0, dz / 2.0, n)
    if window == "gauss":
        wu = wu * np.exp(-u ** 2 / (2.0 * SIGMA_G ** 2))
    w = 0.0
    if dphi_deg > 0 and R > 0:
        w_perp = R * np.deg2rad(dphi_deg)
        v, wv = _gl_nodes(-w_perp / 2.0, w_perp / 2.0, 8)
    else:
        v, wv = np.array([0.0]), np.array([1.0])
    U, V = np.meshgrid(u, v, indexing="ij")
    W = np.outer(wu, wv)
    W = W / W.sum()
    B = b[:, None, None] + V[None, :, :]
    UU = U[None, :, :]
    # LOS velocity (sign irrelevant, take absolute peak); fix s_c = 0
    integrand = -B / (2.0 * np.pi * (UU ** 2 + B ** 2 + rc ** 2))
    vavg = np.abs((integrand * W[None, :, :]).sum(axis=(1, 2)))
    a = r_c_peak = 1.0 / (4.0 * np.pi * rc)
    return float(vavg.max() / r_c_peak)


# =============================================================================
# 2. Numerical propagation through the RV profile estimator
# =============================================================================
def profile_rga(Y, H, G, rc, Rfix, ele_deg, dz=DZ, nq=24, window="boxcar"):
    """LOS velocity at fixed range Rfix across elevation angles, after RGA."""
    e = np.deg2rad(np.asarray(ele_deg, dtype=float))
    x = Rfix * np.cos(e)
    z = Rfix * np.sin(e)
    ex, ez = np.cos(e), np.sin(e)
    if dz <= 0:
        dy, dzz = x - Y, z - H
        r2 = dy ** 2 + dzz ** 2 + rc ** 2
        return G / (2.0 * np.pi * r2) * (-dzz * ex + dy * ez)
    t, wt = np.polynomial.legendre.leggauss(nq)
    u = t * dz / 2.0
    w = wt / 2.0
    if window == "gauss":
        w = w * np.exp(-u ** 2 / (2.0 * SIGMA_G ** 2))
    w = w / w.sum()
    v = np.zeros_like(x)
    for ui, wi in zip(u, w):
        xs = x + ui * ex
        zs = z + ui * ez
        dy, dzz = xs - Y, zs - H
        r2 = dy ** 2 + dzz ** 2 + rc ** 2
        v += wi * G / (2.0 * np.pi * r2) * (-dzz * ex + dy * ez)
    return v


def rv_fit_bias(G=350.0, rc=4.0, Y=300.0, H=25.0, dz=DZ, window="boxcar"):
    """Emulate the RV estimator (1-D LOS profile at the vortex range, un-averaged
    B-H model) on RGA-smeared data.  Returns fitted G, rc, Y, H, Rfix."""
    Rfix = DR * np.round(np.hypot(Y, H) / DR)
    phi0 = np.rad2deg(np.arctan2(H, Y))
    ele = np.arange(DPHI_DEG, 20.0 + 1e-9, DPHI_DEG)
    sel = np.abs(ele - phi0) <= 10.0
    e = ele[sel]
    y = profile_rga(Y, H, G, rc, Rfix, e, dz=dz, window=window)

    def resid(p):
        return profile_rga(p[2], p[3], p[0], p[1], Rfix, e, dz=0.0) - y

    p0 = [G * 0.9, rc * 1.5, Y, H]
    lb = [50.0, 0.3, Y - 15.0, H - 8.0]
    ub = [1500.0, 30.0, Y + 15.0, H + 8.0]
    res = least_squares(resid, p0, bounds=(lb, ub), max_nfev=250)
    p = res.x
    return {"G_fit": float(p[0]), "G_ratio": float(p[0] / G), "rc_fit": float(p[1]),
            "Y_fit": float(p[2]), "H_fit": float(p[3]), "Rfix": float(Rfix),
            "y": y, "ele": e}


def load_labels():
    d = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    g = lambda c: pd.to_numeric(d[c], errors="coerce")
    df = pd.DataFrame({
        "G_true": g("G_515_uw").abs(),
        "G_rv": g("conv rv G_515_uw").abs(),
        "rc": g("cr_uw"),
        "H": g("uw height [m]"),
        "D": g("uw distance from lidar [m]"),
        "phi": g("uw phi [deg]"),
        "age": g("vortex age uw [s]"),
        "wind": g("wind"),
    })
    m = (df.G_true > 0) & df.G_rv.notna() & df.rc.notna() & (df.rc > 0) & df.D.notna()
    return df[m].reset_index(drop=True)


# =============================================================================
# 3. Main
# =============================================================================
def main():
    lab = load_labels()
    ratio = (lab.G_rv / lab.G_true).to_numpy()
    rc_data = lab.rc.to_numpy()

    # ---------- reference values ----------
    rc_med = float(np.median(rc_data))
    a_peak_box = a_boxcar_peak(rc_med, DZ)
    a_peak_gauss = a_peak_numeric(rc_med, DZ, 0.0, 0.0, window="gauss")
    fc_med = float(f_core(rc_med))

    # ---------- rc table: analytical + numerical RV propagation ----------
    rc_grid = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0]
    rc_table = []
    for rc in rc_grid:
        sim = rv_fit_bias(rc=rc)
        sim_g = rv_fit_bias(rc=rc, window="gauss")
        row = {
            "rc": rc,
            "f_core": round(float(f_core(rc)), 4),
            "A_boxcar_peak": round(float(a_boxcar_peak(rc, DZ)), 4),
            "A_gauss_peak": round(float(a_peak_numeric(rc, DZ, window="gauss")), 4),
            "A_sim_boxcar": round(sim["G_ratio"], 4),
            "A_sim_gauss": round(sim_g["G_ratio"], 4),
            "rc_fit_sim": round(sim["rc_fit"], 2),
            "predicted_ratio_boxcar": round(sim["G_ratio"] / float(f_core(rc)), 4),
            "predicted_ratio_gauss": round(sim_g["G_ratio"] / float(f_core(rc)), 4),
        }
        rc_table.append(row)

    # observed ratio in rc bins
    bins = [0, 3, 4, 5, 6, 7, 15]
    obs_bins = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (rc_data >= lo) & (rc_data < hi)
        if m.sum() < 10:
            continue
        # predicted at bin median rc
        rcm = float(np.median(rc_data[m]))
        sim = rv_fit_bias(rc=rcm)
        obs_bins.append({
            "rc_lo": lo, "rc_hi": hi, "n": int(m.sum()), "rc_median": round(rcm, 2),
            "observed_median_ratio": round(float(np.median(ratio[m])), 4),
            "observed_mean_ratio": round(float(np.mean(ratio[m])), 4),
            "observed_iqr": round(float(np.subtract(*np.percentile(ratio[m], [75, 25]))), 4),
            "predicted_ratio_boxcar": round(sim["G_ratio"] / float(f_core(rcm)), 4),
            "predicted_ratio_gauss": round(rv_fit_bias(rc=rcm, window="gauss")["G_ratio"] / float(f_core(rcm)), 4),
        })

    # global predicted vs observed (using each sample's truth rc)
    pred_each = np.array([rv_fit_bias(rc=float(r), dz=DZ, window="boxcar")["G_ratio"] / float(f_core(float(r)))
                          for r in np.clip(rc_data, 1.0, 12.0)])  # coarse, deterministic

    # ---------- sensitivity to gate length dz ----------
    dz_tab = []
    for dz in [0.0, 5.0, 10.0, 20.0, 35.6, 50.0, 70.0, 100.0]:
        sim = rv_fit_bias(dz=dz, rc=4.0)
        dz_tab.append({
            "dz": dz,
            "A_boxcar_peak_rc4": None if dz == 0 else round(float(a_boxcar_peak(4.0, dz)), 4),
            "G_fit_over_G_inf": round(sim["G_ratio"], 4),
            "rc_fit": round(sim["rc_fit"], 2),
            "predicted_ratio_rc4": round(sim["G_ratio"] / float(f_core(4.0)), 4),
        })

    # ---------- sensitivity to geometry (distance Y, height H) ----------
    geom_tab = []
    for Y in [150.0, 220.0, 300.0, 380.0, 460.0]:
        for H in [10.0, 25.0, 50.0, 80.0]:
            sim = rv_fit_bias(Y=Y, H=H, rc=4.0)
            geom_tab.append({"Y": Y, "H": H, "phi_deg": round(float(np.rad2deg(np.arctan2(H, Y))), 2),
                             "G_fit_over_G_inf": round(sim["G_ratio"], 4),
                             "rc_fit": round(sim["rc_fit"], 2)})

    # ---------- angular resolution sensitivity (2-D gate+angle averaging) ----------
    ang_tab = []
    for R in [200.0, 380.0, 600.0, 800.0, 1000.0]:
        for dphi in [0.1, 0.2, 0.5, 1.0]:
            a = a_peak_numeric(4.0, DZ, dphi, R, window="boxcar")
            ang_tab.append({"R": R, "dphi_deg": dphi, "w_perp_m": round(R * np.deg2rad(dphi), 2),
                            "A_comb_rc4": round(a, 4)})

    # ---------- observability criterion ----------
    # O = A_comb * Gamma / (4*pi*rc*sigma_n) >= k  =>  Gamma >= Gamma_min
    sigmas = [0.25, 0.5, 1.0, 1.5, 2.0]
    obs_tab = []
    for s in sigmas:
        for rc in [2.0, 4.0, 6.0, 8.0]:
            a = a_peak_numeric(rc, DZ, DPHI_DEG, 380.0, window="boxcar")
            gmin = K_OBS * 4.0 * np.pi * rc * s / a
            obs_tab.append({"sigma_n": s, "rc": rc, "A_comb_R380": round(a, 4),
                            "Gamma_min": round(float(gmin), 1),
                            "long_gate_asymptote_Gamma_min": round(float(2 * np.sqrt(2) * K_OBS * s * DZ), 1)})
    # per-sample observability index at sigma_n = 1 m/s using truth rc and actual range
    obs_frac = {}
    for s in sigmas:
        O = np.array([a_peak_numeric(float(r), DZ, DPHI_DEG, float(R), window="boxcar")
                      for r, R in zip(np.clip(rc_data, 1.0, 12.0), lab.D.to_numpy())])
        O = O * lab.G_true.to_numpy() / (4 * np.pi * np.clip(rc_data, 1.0, 12.0) * s)
        obs_frac[str(s)] = {"frac_O_below_k": round(float((O < K_OBS).mean()), 4),
                            "median_O": round(float(np.median(O)), 3)}

    # ---------- assemble ----------
    report = {
        "description": "Semi-analytical error propagation: range-gate averaging + B-H core truncation + observability criterion",
        "lidar_parameters": {"range_gate_length_dz_m": DZ, "range_gate_spacing_m": DR,
                             "elevation_resolution_deg": DPHI_DEG, "scan_rate_deg_s": OMEGA_S,
                             "gaussian_window_sigma_m": round(SIGMA_G, 3)},
        "reference": {
            "rc_median_m": round(rc_med, 3),
            "f_core_at_rc_median": round(fc_med, 4),
            "A_boxcar_peak_at_rc_median": round(float(a_peak_box), 4),
            "A_gauss_peak_at_rc_median": round(float(a_peak_gauss), 4),
            "observed_ratio_median": round(float(np.median(ratio)), 4),
            "observed_ratio_mean": round(float(np.mean(ratio)), 4),
            "observed_ratio_std": round(float(np.std(ratio)), 4),
            "predicted_ratio_boxcar_median_rc": round(float(rv_fit_bias(rc=rc_med, window="boxcar")["G_ratio"] / fc_med), 4),
            "predicted_ratio_gauss_median_rc": round(float(rv_fit_bias(rc=rc_med, window="gauss")["G_ratio"] / fc_med), 4),
        },
        "rc_table": rc_table,
        "observed_ratio_by_rc_bin": obs_bins,
        "obs_vs_pred_corr": {
            "spearman_pred_boxcar_vs_observed_ratio": round(float(spearmanr(pred_each, ratio).statistic), 4),
            "n": int(len(ratio)),
        },
        "dz_sensitivity": dz_tab,
        "geometry_sensitivity": geom_tab,
        "angular_sensitivity": ang_tab,
        "observability": {
            "criterion": "O = A_comb(rc,dz,dphi,R) * Gamma / (4*pi*rc*sigma_n) >= k,  k=%.1f" % K_OBS,
            "long_gate_asymptote": "A_boxcar ~ pi*rc/(sqrt(2)*dz)  =>  Gamma_min -> 2*sqrt(2)*k*sigma_n*dz",
            "Gamma_min_table": obs_tab,
            "fraction_below_threshold": obs_frac,
        },
    }
    with open(os.path.join(RES, "wp2_error_propagation.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    make_figure(report, lab, ratio)

    print("=== WP2 summary ===")
    print("rc_med=%.2f f_core=%.3f A_box=%.3f A_gauss=%.3f obs_ratio_med=%.3f pred_box=%.3f pred_gauss=%.3f"
          % (rc_med, fc_med, a_peak_box, a_peak_gauss, np.median(ratio),
             report["reference"]["predicted_ratio_boxcar_median_rc"],
             report["reference"]["predicted_ratio_gauss_median_rc"]))
    print("\n-- rc table --")
    for r in rc_table:
        print("  rc=%4.1f f_core=%.3f A_box=%.3f A_sim=%.3f rcfit=%.2f pred=%.3f pred_g=%.3f"
              % (r["rc"], r["f_core"], r["A_boxcar_peak"], r["A_sim_boxcar"], r["rc_fit_sim"],
                 r["predicted_ratio_boxcar"], r["predicted_ratio_gauss"]))
    print("\n-- observed by rc bin --")
    for r in obs_bins:
        print("  rc[%s,%s) n=%d obs_med=%.3f pred=%.3f" % (r["rc_lo"], r["rc_hi"], r["n"],
                                                           r["observed_median_ratio"], r["predicted_ratio_boxcar"]))
    print("\n-- dz sensitivity --")
    for r in dz_tab:
        print("  dz=%5.1f Gfit/G=%.3f rcfit=%.2f pred=%.3f" % (r["dz"], r["G_fit_over_G_inf"], r["rc_fit"], r["predicted_ratio_rc4"]))
    print("\n-- observability Gamma_min table (R=380m) --")
    for r in obs_tab:
        print("  sigma=%.2f rc=%.1f A=%.3f Gmin=%.0f (asymptote %.0f)" % (
            r["sigma_n"], r["rc"], r["A_comb_R380"], r["Gamma_min"], r["long_gate_asymptote_Gamma_min"]))
    print("frac below k:", obs_frac)
    print("saved:", os.path.join(RES, "wp2_error_propagation.json"))


def make_figure(report, lab, ratio):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.4))

    # (a) attenuation vs rc
    ax = axes[0]
    rc = np.linspace(1.5, 10, 100)
    ax.plot(rc, a_boxcar_peak(rc, DZ), color="#2a9d8f", lw=1.3, label="RGA peak attenuation $A$")
    ax.plot(rc, f_core(rc), color="#7b3f8c", lw=1.3, label="Core truncation $f_{core}$ (truth label)")
    ax.plot(rc, a_boxcar_peak(rc, DZ) / f_core(rc), color="#c8445a", lw=1.3, ls="--",
            label="Predicted $\\Gamma_{RV}/\\Gamma_{5-15}$")
    ax.axhline(1.0, color="#888888", lw=0.6, ls=":")
    ax.set_xlabel("Core radius $r_c$ (m)")
    ax.set_ylabel("Factor / ratio")
    ax.set_title("(a) Two competing mechanisms")
    ax.set_ylim(0, 1.8)
    ax.legend(frameon=False, loc="upper left", fontsize=5.4)
    ax.grid(alpha=0.2, lw=0.4)

    # (b) observed net ratio distribution vs predicted net bias at median rc
    ax = axes[1]
    dens, _, _ = ax.hist(ratio, bins=45, color="#8fb8d8", edgecolor="#4a6b8a", lw=0.3, density=True)
    ax.axvline(1.0, color="#888888", lw=0.7, ls=":")
    obs_med = float(np.median(ratio))
    pred_b = report["reference"]["predicted_ratio_boxcar_median_rc"]
    ax.axvline(obs_med, color="#1f3b57", lw=1.2, label="Obs. %.3f" % obs_med)
    ax.axvline(pred_b, color="#c8445a", lw=1.2, ls="--", label="Pred. %.3f" % pred_b)
    ax.set_xlim(0.75, 1.35)
    ax.set_ylim(0, float(np.max(dens)) * 1.34)
    ax.set_xlabel("$\\Gamma_{RV}/\\Gamma_{5-15}$")
    ax.set_ylabel("Density")
    ax.set_title("(b) Net bias at $r_c$=%.1f m" % report["reference"]["rc_median_m"])
    ax.legend(frameon=False, loc="upper left", fontsize=5.0,
              handlelength=1.0, borderaxespad=0.4, labelspacing=0.35)
    ax.grid(alpha=0.2, lw=0.4)

    # (c) observability boundary in (sigma_n, Gamma) for rc=4 m
    ax = axes[2]
    sig = np.linspace(0.1, 2.5, 120)
    for rc_v, col in [(2.0, "#e0a458"), (4.0, "#2a9d8f"), (6.0, "#4c72b0"), (8.0, "#c8445a")]:
        a = a_peak_numeric(rc_v, DZ, DPHI_DEG, 380.0)
        gmin = K_OBS * 4 * np.pi * rc_v * sig / a
        ax.plot(sig, gmin, color=col, lw=1.1, label="$r_c$=%g m" % rc_v)
    ax.axhline(350, color="#333333", ls="--", lw=0.8)
    ax.text(0.12, 392, "typical $\\Gamma\\approx350$ m$^2$/s", fontsize=5.4, color="#333333")
    ax.set_xlabel("Turbulence / noise velocity $\\sigma_n$ (m/s)")
    ax.set_ylabel("$\\Gamma_{\\min}$ for 2$\\sigma$ peak (m$^2$/s)")
    ax.set_title("(c) Observability limit ($\\Delta z$=35.6 m, $R$=380 m)")
    ax.set_xlim(0.1, 2.5)
    ax.set_ylim(0, 1400)
    ax.legend(frameon=False, loc="upper left", fontsize=5.4, ncol=2)
    ax.grid(alpha=0.2, lw=0.4)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "fig_wp2_errorprop.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()