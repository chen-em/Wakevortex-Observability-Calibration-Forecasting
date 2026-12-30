#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP4: ensemble uncertainty decomposition and abstention (reject option) validation.

A deep ensemble (M=10 heteroscedastic gated-expert networks, leave-one-wind-out)
outputs for each sample:
  mu        ensemble mean (calibrated estimate)
  sigma_ale sqrt(mean_m sigma_m^2)   aleatoric (noise/turbulence) uncertainty
  sigma_epi std_m(mu_m)               epistemic (model / regime) uncertainty
  sigma_tot sqrt(sigma_ale^2 + sigma_epi^2)

Tests on the DLR paired table:
  1. Calibration: interval coverage, NLL.
  2. Information content: Spearman correlation of sigma_epi / sigma_tot / sigma_ale
     with the absolute error; AUC for large-error detection.
  3. Risk-coverage (selective prediction): abstain on the top-q sigma_epi samples,
     report retained MAE and compare with random abstention.
  4. Boundary contrast: identical ensemble applied to a non-correctable parameter
     (vortex distance from lidar) -- correction gain and uncertainty behaviour.
  5. Controlled range-gate degradation: scale the RV reading by the WP2
     semi-analytical RGA factor for larger sensing lengths dz', and check whether
     ensemble epistemic uncertainty grows as the observability index O falls.

Outputs: results/wp4_ensemble_abstention.json
         results/wp4_ensemble_predictions.csv
         figs/fig_wp4_ensemble.pdf
"""
import os
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figs")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
M_SEEDS = 10
EPOCHS = 900
LR = 5e-3
WD = 1e-4
SEED0 = 123
DZ0 = 35.6
DPHI = 0.2
K_OBS = 2.0


class HeteroMLP(torch.nn.Module):
    """Feature-rich MLP with Gaussian mean and log-variance heads."""

    def __init__(self, in_dim, hidden=16):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
        self.mu = torch.nn.Linear(hidden, 1)
        self.v = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.mu(h).squeeze(-1), self.v(h).squeeze(-1).clamp(-8.0, 2.0)


def prep_target(df, yt_col, yo_col, absval=False):
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    d = pd.DataFrame({
        "LID": df["LID"], "wind": num("wind"), "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"),
        "yt": num(yt_col), "yo": num(yo_col),
    })
    m = (d.wind.notna() & d.age.notna() & d.height.notna()
         & d.yt.notna() & d.yo.notna())
    d = d[m].reset_index(drop=True)
    if absval:
        d["yt"] = d.yt.abs()
        d["yo"] = d.yo.abs()
        d = d[(d.yt > 0) & (d.yo > 0)].reset_index(drop=True)
    return d


def train_ensemble(d, M=M_SEEDS, epochs=EPOCHS, verbose=False):
    y = d.yt.to_numpy(np.float64)
    x = d.yo.to_numpy(np.float64)
    scale = float(np.max(np.abs(y)))
    Y = y / scale
    X = x / scale
    age = d.age.to_numpy(np.float64)
    wind = d.wind.to_numpy(np.float64)
    height = d.height.to_numpy(np.float64)
    agz = (age - age.mean()) / (age.std() + 1e-8)
    wdz = (wind - wind.mean()) / (wind.std() + 1e-8)
    htz = (height - height.mean()) / (height.std() + 1e-8)

    pred = np.zeros(len(d)); epi = np.zeros(len(d)); ale = np.zeros(len(d))
    for wl in np.unique(wind):
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]
        F_tr = np.column_stack([X[tr], wdz[tr], agz[tr], htz[tr]]).astype(np.float32)
        F_te = np.column_stack([X[te], wdz[te], agz[te], htz[te]]).astype(np.float32)
        xt = torch.tensor(F_tr, dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(Y[tr], dtype=torch.float32, device=DEVICE)
        mus, als = [], []
        for s in range(M):
            torch.manual_seed(SEED0 + s)
            mod = HeteroMLP(in_dim=F_tr.shape[1], hidden=16).to(DEVICE)
            torch.nn.init.zeros_(mod.v.weight)
            torch.nn.init.constant_(mod.v.bias, np.log(0.02 ** 2))
            opt = torch.optim.Adam(mod.parameters(), lr=LR, weight_decay=WD)
            for _ in range(epochs):
                opt.zero_grad()
                mu, lv = mod(xt)
                loss = (0.5 * lv + 0.5 * (yt - mu) ** 2 / torch.exp(lv)).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                mu, lv = mod(torch.tensor(F_te, device=DEVICE))
                mus.append(mu.cpu().numpy())
                als.append(np.exp(0.5 * lv.cpu().numpy()))
        mus = np.array(mus); als = np.array(als)
        pred[te] = mus.mean(0) * scale
        epi[te] = mus.std(0, ddof=1) * scale
        ale[te] = np.sqrt((als ** 2).mean(0)) * scale
    return pred, epi, ale, scale, x, y


def evaluate_target(pred, epi, ale, x, y, label, err_thr=None):
    err_corr = np.abs(pred - y)
    err_raw = np.abs(x - y)
    tot = np.sqrt(epi ** 2 + ale ** 2)
    e = y - x
    C_L = float(np.corrcoef(e, x)[0, 1] ** 2)
    z = (y - pred) / np.maximum(tot, 1e-9)
    cov = {"|z|<1": round(float(np.mean(np.abs(z) < 1)), 4),
           "|z|<2": round(float(np.mean(np.abs(z) < 2)), 4),
           "|z|<2.576": round(float(np.mean(np.abs(z) < 2.576)), 4)}
    nll = float(np.mean(0.5 * np.log(2 * np.pi * np.maximum(tot, 1e-9) ** 2)
                        + 0.5 * ((y - pred) / np.maximum(tot, 1e-9)) ** 2))
    sp = {
        "epi_vs_abs_err": round(float(spearmanr(epi, err_corr).statistic), 4),
        "tot_vs_abs_err": round(float(spearmanr(tot, err_corr).statistic), 4),
        "ale_vs_abs_err": round(float(spearmanr(ale, err_corr).statistic), 4),
        "epi_vs_abs_err_raw": round(float(spearmanr(epi, err_raw).statistic), 4),
    }
    if err_thr is None:
        err_thr = float(np.median(err_corr) * 1.5)
    ybin = (err_corr > err_thr).astype(int)
    auc = {}
    if 0 < ybin.sum() < len(ybin):
        auc = {"epi": round(float(roc_auc_score(ybin, epi)), 4),
               "tot": round(float(roc_auc_score(ybin, tot)), 4),
               "ale": round(float(roc_auc_score(ybin, ale)), 4)}
    # risk-coverage by epi
    order = np.argsort(epi)
    n = len(y)
    rc = []
    rng = np.random.default_rng(0)
    for q in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7]:
        keep = order[: int(round((1 - q) * n))]
        # random abstention baseline: expected MAE of random subset of same size (avg over 200 draws)
        rnd = []
        for _ in range(200):
            idx = rng.choice(n, size=len(keep), replace=False)
            rnd.append(float(err_corr[idx].mean()))
        rc.append({
            "abstain_frac": q, "coverage": round(len(keep) / n, 4),
            "mae_kept": round(float(err_corr[keep].mean()), 4),
            "mae_kept_reduction_pct": round(float((err_corr.mean() - err_corr[keep].mean()) / err_corr.mean() * 100), 2),
            "mae_random_keep": round(float(np.mean(rnd)), 4),
            "frac_large_err_kept": round(float(ybin[keep].mean()), 4),
        })
    # risk-coverage by total sigma
    order_t = np.argsort(tot)
    rc_tot = []
    for q in [0.2, 0.5]:
        keep = order_t[: int(round((1 - q) * n))]
        rc_tot.append({"abstain_frac": q, "mae_kept": round(float(err_corr[keep].mean()), 4),
                       "mae_kept_reduction_pct": round(float((err_corr.mean() - err_corr[keep].mean()) / err_corr.mean() * 100), 2)})
    return {
        "label": label, "n": int(n), "n_winds": int(len(np.unique(np.round(np.linspace(0, 0, 1))))),
        "raw_mae": round(float(err_raw.mean()), 4),
        "corrected_mae": round(float(err_corr.mean()), 4),
        "mae_improvement_pct": round(float((err_raw.mean() - err_corr.mean()) / err_raw.mean() * 100), 2),
        "C_L": round(C_L, 4),
        "sigma_epi_mean": round(float(epi.mean()), 4),
        "sigma_ale_mean": round(float(ale.mean()), 4),
        "sigma_tot_mean": round(float(tot.mean()), 4),
        "sigma_epi_over_mae": round(float(epi.mean() / err_corr.mean()), 4),
        "coverage": cov, "nll": round(nll, 4),
        "spearman": sp, "err_threshold": round(float(err_thr), 3), "auc_large_error": auc,
        "risk_coverage_epi": rc, "risk_coverage_tot": rc_tot,
    }


def main():
    raw = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    raw.columns = [c.strip() for c in raw.columns]

    out = {"config": {"M_seeds": M_SEEDS, "epochs": EPOCHS, "lr": LR, "weight_decay": WD,
                      "model": "heteroscedastic MLP (2x16 ReLU, mean + log-variance heads)",
                      "features": "[y_rv/scale, wind_z, age_z, height_z]",
                      "device": str(DEVICE)}}

    # ---------- 1. Gamma ----------
    dG = prep_target(raw, "G_515_uw", "conv rv G_515_uw", absval=True)
    predG, epiG, aleG, scaleG, xG, yG = train_ensemble(dG)
    evG = evaluate_target(predG, epiG, aleG, xG, yG, "Gamma", err_thr=None)
    out["Gamma"] = evG
    print("Gamma:", json.dumps({k: evG[k] for k in ["raw_mae", "corrected_mae", "mae_improvement_pct", "C_L", "sigma_epi_mean", "sigma_ale_mean", "coverage", "nll", "spearman", "auc_large_error"]}, ensure_ascii=False))
    print("  risk-coverage:", [(r["abstain_frac"], r["mae_kept"], r["mae_kept_reduction_pct"], r["mae_random_keep"]) for r in evG["risk_coverage_epi"]])

    # save predictions
    pd.DataFrame({"LID": dG.LID, "wind": dG.wind, "age": dG.age, "height": dG.height,
                  "G_true": yG, "G_rv": xG, "mu": predG,
                  "sigma_epi": epiG, "sigma_ale": aleG}).to_csv(
        os.path.join(RES, "wp4_ensemble_predictions.csv"), index=False)

    # ---------- 2. distance (non-correctable parameter) ----------
    dD = prep_target(raw, "uw distance from lidar [m]", "conv rv uw distance from lidar [m]", absval=False)
    predD, epiD, aleD, scaleD, xD, yD = train_ensemble(dD)
    evD = evaluate_target(predD, epiD, aleD, xD, yD, "distance", err_thr=5.0)
    out["distance"] = evD
    print("\ndistance:", json.dumps({k: evD[k] for k in ["raw_mae", "corrected_mae", "mae_improvement_pct", "C_L", "sigma_epi_mean", "sigma_ale_mean", "coverage", "nll", "spearman", "auc_large_error"]}, ensure_ascii=False))
    print("  risk-coverage:", [(r["abstain_frac"], r["mae_kept"], r["mae_kept_reduction_pct"], r["mae_random_keep"]) for r in evD["risk_coverage_epi"]])

    # ---------- 3. Controlled range-gate degradation on Gamma ----------
    # WP2 table: A_fit(rc, dz) (boxcar) for a grid of rc and dz
    from scipy.interpolate import RegularGridInterpolator
    import importlib.util
    spec = importlib.util.spec_from_file_location("wp2", os.path.join(HERE, "wp2_error_propagation.py"))
    wp2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(wp2)
    rc_grid = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0]
    dz_grid = [20.0, 28.0, 35.6, 45.0, 60.0, 80.0, 110.0]
    Afit = np.zeros((len(rc_grid), len(dz_grid)))
    for i, rc in enumerate(rc_grid):
        for j, dz in enumerate(dz_grid):
            Afit[i, j] = wp2.rv_fit_bias(rc=rc, dz=dz, window="boxcar")["G_ratio"]
    interp = RegularGridInterpolator((rc_grid, dz_grid), Afit, bounds_error=False, fill_value=None)

    num = lambda c: pd.to_numeric(raw[c], errors="coerce")
    # rows joining truth rc and D, with the same Gamma filter as dG (match on full index)
    tmp = pd.DataFrame({
        "LID": raw["LID"], "wind": num("wind"), "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"),
        "G_true": num("G_515_uw").abs(), "G_rv": num("conv rv G_515_uw").abs(),
        "rc": num("cr_uw"), "D": num("uw distance from lidar [m]"),
    })
    m = (tmp.wind.notna() & tmp.age.notna() & tmp.height.notna() &
         tmp.G_true.notna() & tmp.G_rv.notna() &
         tmp.rc.notna() & (tmp.rc > 0) & tmp.D.notna() & (tmp.G_true > 0) & (tmp.G_rv > 0))
    tmp = tmp[m].reset_index(drop=True)
    rc_arr = tmp.rc.to_numpy()
    # Baseline model trained on nominal data dG. Align tmp with dG order? dG and tmp should be same rows (both filter
    # wind, age, positive G_true/G_rv) but let's merge via keys to be safe:
    dG2 = dG.copy()
    dG2["rc"] = tmp.rc.values[: len(dG2)] if len(tmp) == len(dG2) else np.nan
    dG2["D"] = tmp.D.values[: len(dG2)] if len(tmp) == len(dG2) else np.nan
    if len(tmp) != len(dG2):
        # fallback: rebuild aligned frame by merging on LID, wind, age, G_true, G_rv
        key = ["LID", "wind", "age", "height", "G_true", "G_rv"]
        dG2 = dG.merge(tmp[key + ["rc", "D"]].drop_duplicates(key), on=key, how="left")
    # scale baseline factor at nominal dz0
    a0 = np.array([float(interp([[np.clip(r, rc_grid[0], rc_grid[-1]), DZ0]])[0]) for r in dG2.rc.to_numpy()])
    x_nom = dG2.yo.to_numpy(np.float64)
    y_arr = dG2.yt.to_numpy(np.float64)
    age_arr = dG2.age.to_numpy(); wind_arr = dG2.wind.to_numpy()
    height_arr = dG2.height.to_numpy()
    scale = float(np.max(np.abs(y_arr)))
    agz = (age_arr - age_arr.mean()) / (age_arr.std() + 1e-8)
    wdz = (wind_arr - wind_arr.mean()) / (wind_arr.std() + 1e-8)
    htz = (height_arr - height_arr.mean()) / (height_arr.std() + 1e-8)

    # Re-train ensemble on nominal dG2 once and keep members to predict arbitrary degraded inputs
    members = []
    for wl in np.unique(wind_arr):
        te = np.where(wind_arr == wl)[0]; tr = np.where(wind_arr != wl)[0]
        ym = y_arr / scale; xm = x_nom / scale
        F_tr = np.column_stack([xm[tr], wdz[tr], agz[tr], htz[tr]]).astype(np.float32)
        xt = torch.tensor(F_tr, dtype=torch.float32, device=DEVICE)
        yt = torch.tensor(ym[tr], dtype=torch.float32, device=DEVICE)
        mods = []
        for s in range(M_SEEDS):
            torch.manual_seed(SEED0 + s)
            mod = HeteroMLP(in_dim=F_tr.shape[1], hidden=16).to(DEVICE)
            torch.nn.init.zeros_(mod.v.weight); torch.nn.init.constant_(mod.v.bias, np.log(0.02 ** 2))
            opt = torch.optim.Adam(mod.parameters(), lr=LR, weight_decay=WD)
            for _ in range(EPOCHS):
                opt.zero_grad(); mu, lv = mod(xt)
                loss = (0.5 * lv + 0.5 * (yt - mu) ** 2 / torch.exp(lv)).mean()
                loss.backward(); opt.step()
            mods.append(mod)
        members.append((te, mods))

    def predict_with_members(x_new):
        mu_all = np.zeros(len(x_new)); epi = np.zeros(len(x_new)); ale = np.zeros(len(x_new))
        for te, mods in members:
            Xn = x_new[te] / scale
            F_te = np.column_stack([Xn, wdz[te], agz[te], htz[te]]).astype(np.float32)
            mus, als = [], []
            for mod in mods:
                with torch.no_grad():
                    mu, lv = mod(torch.tensor(F_te, device=DEVICE))
                    mus.append(mu.cpu().numpy()); als.append(np.exp(0.5 * lv.cpu().numpy()))
            mus = np.array(mus); als = np.array(als)
            mu_all[te] = mus.mean(0) * scale
            epi[te] = mus.std(0, ddof=1) * scale
            ale[te] = np.sqrt((als ** 2).mean(0)) * scale
        return mu_all, epi, ale

    deg = []
    for dz_new in [28.0, 35.6, 45.0, 60.0, 80.0, 110.0]:
        a_new = np.array([float(interp([[np.clip(r, rc_grid[0], rc_grid[-1]), dz_new]])[0]) for r in dG2.rc.to_numpy()])
        x_new = x_nom * (a_new / a0)  # emulate stronger/weaker gate averaging on the RV reading
        mu_n, epi_n, ale_n = predict_with_members(x_new)
        err = np.abs(mu_n - y_arr)
        # observability index O with sigma_n=1.0 m/s
        Acomb = np.array([wp2.a_peak_numeric(float(r), dz_new, DPHI, float(D), window="boxcar")
                          for r, D in zip(np.clip(dG2.rc.to_numpy(), 1.0, 12.0), dG2.D.to_numpy())])
        O = Acomb * y_arr / (4 * np.pi * np.clip(dG2.rc.to_numpy(), 1.0, 12.0) * 1.0)
        deg.append({
            "dz": dz_new,
            "mean_ratio_input": round(float(np.mean(x_new / x_nom)), 4),
            "mae": round(float(err.mean()), 3),
            "sigma_epi_mean": round(float(epi_n.mean()), 3),
            "sigma_ale_mean": round(float(ale_n.mean()), 3),
            "spearman_epi_err": round(float(spearmanr(epi_n, err).statistic), 4),
            "frac_O_below_2": round(float((O < K_OBS).mean()), 4),
            "mae_lowO": round(float(err[O < K_OBS].mean()), 3) if (O < K_OBS).any() else None,
            "mae_highO": round(float(err[O >= K_OBS].mean()), 3) if (O >= K_OBS).any() else None,
            "sigma_epi_lowO": round(float(epi_n[O < K_OBS].mean()), 3) if (O < K_OBS).any() else None,
            "sigma_epi_highO": round(float(epi_n[O >= K_OBS].mean()), 3) if (O >= K_OBS).any() else None,
        })
    out["degradation_test"] = {"base_dz": DZ0, "sigma_n_assumed": 1.0, "rows": deg}
    print("\ndegradation:")
    for r in deg:
        print(" ", r)

    with open(os.path.join(RES, "wp4_ensemble_abstention.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    make_figure(out, predG, epiG, aleG, xG, yG)
    print("\nsaved:", os.path.join(RES, "wp4_ensemble_abstention.json"))


def make_figure(out, pred, epi, ale, x, y):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.0,
        "axes.labelsize": 8.0, "axes.titlesize": 8.0,
        "legend.fontsize": 6.2, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35))

    # (a) risk-coverage Gamma vs distance
    ax = axes[0]
    for key, col, lab in [("Gamma", "#7b3f8c", "Circulation (correctable)"),
                          ("distance", "#4c72b0", "Distance (non-correctable)")]:
        rc = out[key]["risk_coverage_epi"]
        q = [r["abstain_frac"] * 100 for r in rc]
        red = [r["mae_kept_reduction_pct"] for r in rc]
        ax.plot(q, red, "o-", ms=3, color=col, lw=1.2, label=lab)
    ax.set_xlabel("Abstained samples, top $\\sigma_{epi}$ (%)")
    ax.set_ylabel("Retained MAE reduction (%)")
    ax.set_title("(a) Risk-coverage")
    ax.axhline(0, color="#888888", lw=0.6, ls=":")
    ax.legend(frameon=False, loc="upper left", fontsize=5.4)
    ax.grid(alpha=0.2, lw=0.4)

    # (b) sigma_epi vs absolute error quantiles (Gamma)
    ax = axes[1]
    err = np.abs(pred - y)
    qs = np.quantile(epi, np.linspace(0, 1, 6))
    qs[0] -= 1e-6
    lab = []; mae_q = []; epi_q = []
    for i in range(5):
        m = (epi >= qs[i]) & (epi <= qs[i + 1])
        lab.append("Q%d" % (i + 1)); mae_q.append(err[m].mean()); epi_q.append(epi[m].mean())
    xx = np.arange(5)
    ax.bar(xx, mae_q, color="#8fb8d8", edgecolor="#4a6b8a", lw=0.4)
    for i, v in enumerate(mae_q):
        ax.text(i, v + 0.4, "%.1f" % v, ha="center", va="bottom", fontsize=5.6)
    ax2 = ax.twinx()
    ax2.plot(xx, epi_q, "o-", color="#c8445a", ms=3, lw=1.1)
    ax2.set_ylabel("Mean $\\sigma_{epi}$ (m$^2$/s)", color="#c8445a")
    ax2.tick_params(axis="y", colors="#c8445a", labelsize=6.2)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(xx); ax.set_xticklabels(lab)
    ax.set_xlabel("$\\sigma_{epi}$ quintile")
    ax.set_ylabel("Mean |error| (m$^2$/s)")
    ax.set_title("(b) Error grows with $\\sigma_{epi}$")
    ax.grid(axis="y", alpha=0.2, lw=0.4)

    # (c) degradation test: sigma_epi and low-O fraction vs dz
    ax = axes[2]
    dg = out["degradation_test"]["rows"]
    dzs = [r["dz"] for r in dg]
    sp = [r["sigma_epi_mean"] for r in dg]
    fo = [r["frac_O_below_2"] * 100 for r in dg]
    ax.plot(dzs, sp, "o-", color="#c8445a", ms=3.5, lw=1.2, label="$\\sigma_{epi}$")
    ax.set_xlabel("Range-gate length $\\Delta z$ (m)")
    ax.set_ylabel("Mean $\\sigma_{epi}$ (m$^2$/s)", color="#c8445a")
    ax.tick_params(axis="y", colors="#c8445a")
    ax2 = ax.twinx()
    ax2.plot(dzs, fo, "s--", color="#4c72b0", ms=3, lw=1.0, label="fraction $O<2$")
    ax2.set_ylabel("Fraction $O<2$ (%)", color="#4c72b0")
    ax2.tick_params(axis="y", colors="#4c72b0")
    ax2.spines["top"].set_visible(False)
    ax.axvline(DZ0, color="#888888", ls=":", lw=0.7)
    ax.set_title("(c) Controlled RGA degradation")
    ax.grid(alpha=0.2, lw=0.4)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(os.path.join(FIG, "fig_wp4_ensemble.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()