#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP3: baseline comparison and bootstrap confidence intervals.

Part A -- circulation calibration baselines under leave-one-crosswind-out (LOSO)
  raw RV
  global linear (RV only)
  MLP (RV only)                              [deep model, no side information]
  gated multi-expert (K=4; age, height, wind)  [proposed, original protocol]
  gated multi-expert (K=4; age, height)       [no-wind ablation]
  MLP (RV + age + height + wind)
  Random Forest (RV + age + height + wind)
  Histogram Gradient Boosting (RV + age + height + wind)
  per-wind linear oracle (reference only; trained on the test fold)

Part B -- trajectory-cluster bootstrap CIs (B=2000) for
  per-wind mean MAE, pooled MAE, pairwise differences vs the gated model,
  relative reductions, and the P2P collapse metrics (B=500).

Outputs: results/wp3_baselines_ci.json
"""
import os
import json
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

SEED = 42
B_MAIN = 2000
B_COLLAPSE = 500
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WIND_COL = "wind"


# =============================================================================
# Data
# =============================================================================
def load_data():
    df = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    d = pd.DataFrame({
        "LID": df["LID"],
        "wind": num("wind"),
        "age": num("vortex age uw [s]"),
        "height": num("uw height [m]"),
        "G_true": num("G_515_uw").abs(),
        "G_rv": num("conv rv G_515_uw").abs(),
    })
    m = (np.isfinite(d.wind) & np.isfinite(d.age) & np.isfinite(d.height)
         & np.isfinite(d.G_true) & np.isfinite(d.G_rv) & (d.G_true > 0) & (d.G_rv > 0))
    return d[m].reset_index(drop=True)


# =============================================================================
# Models
# =============================================================================
class GatedExperts(torch.nn.Module):
    def __init__(self, cond_dim, K=4):
        super().__init__()
        self.a = torch.nn.Parameter(torch.ones(K))
        self.b = torch.nn.Parameter(torch.zeros(K))
        self.gate = torch.nn.Linear(cond_dim, K)

    def forward(self, x, c):
        ex = self.a.view(1, -1) * x + self.b.view(1, -1)
        w = torch.softmax(self.gate(c), dim=-1)
        return (ex * w).sum(-1, keepdim=True)


def fit_gated(x, c, y, seed=0, K=4, epochs=600, lr=5e-3):
    torch.manual_seed(seed)
    model = GatedExperts(c.shape[1], K).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    xt = torch.tensor(x, dtype=torch.float32, device=DEVICE).view(-1, 1)
    ct = torch.tensor(c, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE).view(-1, 1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xt, ct), yt)
        loss.backward()
        opt.step()
    return model


def pred_gated(model, x, c):
    with torch.no_grad():
        xt = torch.tensor(x, dtype=torch.float32, device=DEVICE).view(-1, 1)
        ct = torch.tensor(c, dtype=torch.float32, device=DEVICE)
        return model(xt, ct).cpu().numpy().ravel()


class MLP(torch.nn.Module):
    def __init__(self, in_dim, hidden=16):
        super().__init__()
        self.f = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1))

    def forward(self, x):
        return self.f(x)


def fit_mlp(X, y, seed=0, epochs=300, lr=1e-3, weight_decay=1e-4):
    torch.manual_seed(seed)
    model = MLP(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE).view(-1, 1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xt), yt)
        loss.backward()
        opt.step()
    return model


def pred_mlp(model, X):
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
        return model(xt).cpu().numpy().ravel()


def zscore_train(v, ref):
    return (v - ref.mean()) / (ref.std() + 1e-8)


# =============================================================================
# Part A: LOSO baseline comparison
# =============================================================================
def run_loso(D):
    y_true = D.G_true.to_numpy(np.float64)
    y_rv = D.G_rv.to_numpy(np.float64)
    wind = D.wind.to_numpy(np.float64)
    age = D.age.to_numpy(np.float64)
    height = D.height.to_numpy(np.float64)
    scale = float(np.max(np.abs(y_true)))
    Y = y_true / scale
    Xrv = y_rv / scale

    # global normalization (same protocol as the original gated-expert study)
    ag_z = (age - age.mean()) / (age.std() + 1e-8)
    ht_z = (height - height.mean()) / (height.std() + 1e-8)
    wd_z = (wind - wind.mean()) / (wind.std() + 1e-8)
    C_wind = np.column_stack([wd_z, ag_z, ht_z]).astype(np.float32)
    C_nowind = np.column_stack([ag_z, ht_z]).astype(np.float32)
    F_wind = np.column_stack([Xrv, ag_z, ht_z, wd_z]).astype(np.float64)
    F_nowind = np.column_stack([Xrv, ag_z, ht_z]).astype(np.float64)

    winds = np.unique(wind)
    # per-sample prediction containers (m^2/s)
    P = {k: np.full(len(D), np.nan) for k in [
        "raw", "global_linear", "mlp_rv_only", "gated_moe_wind", "gated_moe_nowind",
        "mlp_full", "rf_full", "hgb_full", "mlp_nowind", "rf_nowind", "hgb_nowind",
        "oracle_per_wind_linear"]}
    # gated per-seed predictions for variability
    gated_seed_preds = {s: np.full(len(D), np.nan) for s in range(5)}

    for wl in winds:
        te = np.where(wind == wl)[0]
        tr = np.where(wind != wl)[0]

        P["raw"][te] = y_rv[te]

        # global linear on RV only
        A = np.column_stack([Xrv[tr], np.ones(len(tr))])
        coef, *_ = np.linalg.lstsq(A, Y[tr], rcond=None)
        P["global_linear"][te] = (coef[0] * Xrv[te] + coef[1]) * scale

        # per-wind oracle linear (reference, trained on test fold itself)
        Ao = np.column_stack([Xrv[te], np.ones(len(te))])
        co, *_ = np.linalg.lstsq(Ao, Y[te], rcond=None)
        P["oracle_per_wind_linear"][te] = (co[0] * Xrv[te] + co[1]) * scale

        # MLP RV only (5 seeds averaged), converged setting
        preds = []
        for s in range(5):
            m = fit_mlp(Xrv[tr].reshape(-1, 1), Y[tr], seed=s, epochs=2000, lr=2e-3, weight_decay=1e-5)
            preds.append(pred_mlp(m, Xrv[te].reshape(-1, 1)))
        P["mlp_rv_only"][te] = np.mean(preds, axis=0) * scale

        # gated MoE with wind (5 seeds)
        gp = []
        for s in range(5):
            gm = fit_gated(Xrv[tr], C_wind[tr], Y[tr], seed=s, K=4)
            pp = pred_gated(gm, Xrv[te], C_wind[te])
            gated_seed_preds[s][te] = pp * scale
            gp.append(pp)
        P["gated_moe_wind"][te] = np.mean(gp, axis=0) * scale
        P["gated_moe_nowind"][te] = pred_gated(
            fit_gated(Xrv[tr], C_nowind[tr], Y[tr], seed=0, K=4), Xrv[te], C_nowind[te]) * scale

        # MLP full features (5 seeds, converged setting)
        preds = []
        for s in range(5):
            m = fit_mlp(F_wind[tr], Y[tr], seed=s, epochs=2000, lr=2e-3, weight_decay=1e-5)
            preds.append(pred_mlp(m, F_wind[te]))
        P["mlp_full"][te] = np.mean(preds, axis=0) * scale

        preds = []
        for s in range(5):
            m = fit_mlp(F_nowind[tr], Y[tr], seed=s, epochs=2000, lr=2e-3, weight_decay=1e-5)
            preds.append(pred_mlp(m, F_nowind[te]))
        P["mlp_nowind"][te] = np.mean(preds, axis=0) * scale

        # Random Forest full
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.8,
                                   random_state=SEED, n_jobs=-1)
        rf.fit(F_wind[tr], Y[tr])
        P["rf_full"][te] = rf.predict(F_wind[te]) * scale
        rf2 = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.8,
                                    random_state=SEED, n_jobs=-1)
        rf2.fit(F_nowind[tr], Y[tr])
        P["rf_nowind"][te] = rf2.predict(F_nowind[te]) * scale

        # Histogram Gradient Boosting full
        hg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                           l2_regularization=1.0, min_samples_leaf=15, random_state=SEED)
        hg.fit(F_wind[tr], Y[tr])
        P["hgb_full"][te] = hg.predict(F_wind[te]) * scale
        hg2 = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                            l2_regularization=1.0, min_samples_leaf=15, random_state=SEED)
        hg2.fit(F_nowind[tr], Y[tr])
        P["hgb_nowind"][te] = hg2.predict(F_nowind[te]) * scale

    return P, gated_seed_preds, winds


# =============================================================================
# Bootstrap helpers
# =============================================================================
def per_wind_mae(pred, y, wind, winds):
    out = []
    for wl in winds:
        m = wind == wl
        out.append(float(np.mean(np.abs(pred[m] - y[m]))))
    return np.array(out)


def cluster_bootstrap_metrics(preds, y, wind, LID, winds, B=B_MAIN, seed=SEED):
    """Trajectory-cluster bootstrap within each wind regime.
    Returns dict model -> dict with CIs for per-wind mean MAE, pooled MAE and diff vs gated.
    """
    rng = np.random.default_rng(seed)
    names = list(preds.keys())
    # precompute cluster indices per wind
    cl = {}
    for wl in winds:
        m = wind == wl
        lids = LID[m].to_numpy()
        uniq = np.unique(lids)
        cl[wl] = [np.where((wind == wl) & (LID == l))[0] for l in uniq]
    boot = {nm: {"perwind": np.zeros((B, len(winds))), "pooled": np.zeros(B)} for nm in names}
    for b in range(B):
        idx_all = []
        for wi, wl in enumerate(winds):
            groups = cl[wl]
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[p] for p in pick])
            idx_all.append(idx)
            for nm in names:
                e = np.abs(preds[nm][idx] - y[idx])
                boot[nm]["perwind"][b, wi] = e.mean()
        idx_cat = np.concatenate(idx_all)
        for nm in names:
            boot[nm]["pooled"][b] = np.mean(np.abs(preds[nm][idx_cat] - y[idx_cat]))
        # progress not printed

    out = {}
    ref = preds["gated_moe_wind"]
    ref_e = np.abs(ref - y)
    # For paired diff we need same resample; recompute jointly per model in a second loop? store abs error sums per resample instead
    # Redo with stored per-resample per-model abs error sums (vectorised enough)
    # We store per-wind MAE arrays already; diff of per-wind mean MAE is simply difference of perwind arrays.
    for nm in names:
        pw = boot[nm]["perwind"].mean(axis=1)
        pooled = boot[nm]["pooled"]
        d = boot[nm]["perwind"].mean(axis=1) - boot["gated_moe_wind"]["perwind"].mean(axis=1)
        out[nm] = {
            "perwind_mean_mae_ci95": [round(float(np.percentile(pw, 2.5)), 3), round(float(np.percentile(pw, 97.5)), 3)],
            "pooled_mae_ci95": [round(float(np.percentile(pooled, 2.5)), 3), round(float(np.percentile(pooled, 97.5)), 3)],
            "diff_vs_gated_perwind_ci95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)],
            "diff_vs_gated_p_two_sided_approx": round(float(2 * min(np.mean(d <= 0), np.mean(d >= 0))), 4),
            "prob_better_than_gated": round(float(np.mean(d < 0)), 4),
        }
    return out


def collapse_metrics(D_g, gated_pred, extra_preds=None, B=B_COLLAPSE, seed=SEED):
    """Reproduce collapse_test.py metric and bootstrap it over trajectories."""
    extra_preds = extra_preds or {}
    d = D_g.copy()
    d["G_gated"] = gated_pred
    for k, v in extra_preds.items():
        d[k] = v
    # b0 from first point of each trajectory
    b0_map = {}
    for lid, g in d.groupby("LID"):
        i = g["age"].idxmin()
        b = np.hypot(d.loc[i, "y_uw"] - d.loc[i, "y_dw"], d.loc[i, "z_uw"] - d.loc[i, "z_dw"])
        if b > 0:
            b0_map[lid] = b
    d["b0"] = d["LID"].map(b0_map)
    d = d[np.isfinite(d.b0)].copy()
    cnt = d.groupby("LID").size()
    d = d[d["LID"].isin(cnt[cnt >= 5].index)].copy()

    grid = np.linspace(0, 2.0, 20)

    def curves_for(col):
        curves = {}
        for lid, g in d.groupby("LID"):
            g = g.sort_values("age")
            age = g["age"].to_numpy()
            G = g[col].to_numpy()
            b0 = g["b0"].iloc[0]
            G0 = G[0]
            if G0 <= 0 or b0 <= 0:
                continue
            t0 = 2 * np.pi * b0 ** 2 / G0
            ts = (age - age[0]) / t0
            Gs = G / G0
            m = (ts >= 0) & (ts <= 2.0)
            if m.sum() < 3:
                continue
            ts2 = np.concatenate([[0.0], ts[m]])
            Gs2 = np.concatenate([[1.0], Gs[m]])
            uniq, ui = np.unique(ts2, return_index=True)
            ts2, Gs2 = ts2[ui], Gs2[ui]
            if len(ts2) < 2:
                continue
            curves[lid] = np.interp(grid, ts2, Gs2)
        return curves

    def metric_from_V(V):
        n = len(V)
        med = np.median(V, axis=0)
        dev = np.median(np.abs(V - med), axis=1)
        spread = float(np.median(dev) / np.median(med))
        # fast pairwise RMS
        s1 = np.sum(V, axis=0)
        s2 = np.sum(V ** 2, axis=0)
        ss = np.mean(n * s2 - s1 ** 2)  # sum over grid of sum_{i<j}(Vi-Vj)^2 *? sum_{i<j}(vi-vj)^2 = n*sum vi^2 - (sum vi)^2
        pairwise = float(np.sqrt(ss / (n * (n - 1) / 2)))
        return spread, pairwise, med

    curve_keys = ["G_true", "G_rv", "G_gated"] + list(extra_preds.keys())
    curves = {k: curves_for(k) for k in curve_keys}
    base = {}
    for k, cv in curves.items():
        lids = list(cv.keys())
        V = np.array([cv[l] for l in lids])
        sp, pw, med = metric_from_V(V)
        base[k] = {"n_curves": int(len(V)), "inter_curve_MAD_over_median": round(sp, 4),
                   "pairwise_RMS": round(pw, 4), "median_curve_at_grid": np.round(med, 4).tolist()}

    # bootstrap over trajectory ids
    rng = np.random.default_rng(seed)
    boots = {k: np.zeros((B, 2)) for k in curves}
    for b in range(B):
        for k, cv in curves.items():
            lids = np.array(list(cv.keys()))
            pick = rng.integers(0, len(lids), len(lids))
            V = np.array([cv[lids[p]] for p in pick])
            sp, pw, _ = metric_from_V(V)
            boots[k][b, 0] = sp
            boots[k][b, 1] = pw

    out = {"metrics": base, "bootstrap_B": B,
           "metric_definition": "inter_curve_MAD_over_median = median_i(median_grid |V_i(t*)-median_i V_i(t*)|) / median_grid(median_i V_i(t*)); pairwise_RMS = RMS over all curve pairs and t* grid"}
    sp_raw = boots["G_rv"][:, 0]
    pw_raw = boots["G_rv"][:, 1]
    for k in ["G_gated"] + list(extra_preds.keys()):
        sp_m = boots[k][:, 0]
        pw_m = boots[k][:, 1]
        out[k + "_vs_raw"] = {
            "spread_improvement_pct_ci95": [round(float(np.percentile((sp_raw - sp_m) / sp_raw * 100, 2.5)), 2),
                                            round(float(np.percentile((sp_raw - sp_m) / sp_raw * 100, 97.5)), 2)],
            "spread_minus_true_ci95": [round(float(np.percentile(sp_m - boots["G_true"][:, 0], 2.5)), 4),
                                       round(float(np.percentile(sp_m - boots["G_true"][:, 0], 97.5)), 4)],
            "pairwise_rms_ci95": [round(float(np.percentile(pw_m, 2.5)), 4), round(float(np.percentile(pw_m, 97.5)), 4)],
            "pairwise_rms_improvement_pct_ci95": [round(float(np.percentile((pw_raw - pw_m) / pw_raw * 100, 2.5)), 2),
                                                  round(float(np.percentile((pw_raw - pw_m) / pw_raw * 100, 97.5)), 2)],
        }
    return out


# =============================================================================
# Main
# =============================================================================
def main():
    D = load_data()
    print("n =", len(D), "winds =", sorted(D.wind.unique()), "trajectories =", D.LID.nunique())
    P, gated_seed_preds, winds = run_loso(D)
    y = D.G_true.to_numpy()
    wind = D.wind.to_numpy()
    LID = D.LID

    # single-seed performance spread for gated MoE
    seed_stats = {}
    for s in range(5):
        pw = per_wind_mae(gated_seed_preds[s], y, wind, winds)
        seed_stats[str(s)] = {"perwind_mean_mae": round(float(pw.mean()), 2), "pooled_mae": round(float(np.mean(np.abs(gated_seed_preds[s] - y))), 2)}

    # summary table
    summary = {}
    raw_pw = per_wind_mae(P["raw"], y, wind, winds)
    for nm in ["raw", "global_linear", "mlp_rv_only", "gated_moe_wind", "gated_moe_nowind",
               "mlp_full", "rf_full", "hgb_full", "mlp_nowind", "rf_nowind", "hgb_nowind", "oracle_per_wind_linear"]:
        pw = per_wind_mae(P[nm], y, wind, winds)
        per_wind = {str(w): round(float(v), 2) for w, v in zip(winds, pw)}
        summary[nm] = {
            "per_wind_mae": per_wind,
            "mean_per_wind_mae": round(float(pw.mean()), 2),
            "pooled_mae": round(float(np.mean(np.abs(P[nm] - y))), 2),
            "mean_relative_improvement_vs_raw_pct": round(float(np.mean((raw_pw - pw) / raw_pw * 100)), 1),
            "reduction_of_mean_mae_vs_raw_pct": round(float((raw_pw.mean() - pw.mean()) / raw_pw.mean() * 100), 1),
        }

    print("\n=== WP3 baseline summary ===")
    for nm, v in summary.items():
        print("%-24s perwind=%6.2f pooled=%6.2f rel_impr=%5.1f%% mae_red=%5.1f%%" % (
            nm, v["mean_per_wind_mae"], v["pooled_mae"], v["mean_relative_improvement_vs_raw_pct"],
            v["reduction_of_mean_mae_vs_raw_pct"]))
    print("gated single-seed stats:", seed_stats)

    boot = cluster_bootstrap_metrics(P, y, wind, LID, winds, B=B_MAIN)
    print("\n=== bootstrap (B=%d) ===" % B_MAIN)
    for nm in ["global_linear", "gated_moe_wind", "gated_moe_nowind", "mlp_full", "rf_full", "hgb_full"]:
        print("%-18s CI perwind %s  diff vs gated %s  p~%.3f" % (
            nm, boot[nm]["perwind_mean_mae_ci95"], boot[nm]["diff_vs_gated_perwind_ci95"],
            boot[nm]["diff_vs_gated_p_two_sided_approx"]))

    # collapse test + bootstrap
    dfull = pd.read_csv(os.path.join(DATA, "labels_with_rv.csv"), skipinitialspace=True)
    dfull.columns = [c.strip() for c in dfull.columns]
    num = lambda c: pd.to_numeric(dfull[c], errors="coerce")
    Dg = pd.DataFrame({
        "LID": dfull["LID"], "age": num("vortex age uw [s]"),
        "G_true": num("G_515_uw").abs(), "G_rv": num("conv rv G_515_uw").abs(),
        "y_uw": num("y_uw"), "y_dw": num("y_dw"), "z_uw": num("z_uw"), "z_dw": num("z_dw"),
        "h": num("uw height [m]"), "wind": num("wind"),
    })
    m = (np.isfinite(Dg.age) & np.isfinite(Dg.G_true) & np.isfinite(Dg.G_rv) &
         np.isfinite(Dg.y_uw) & np.isfinite(Dg.y_dw) & np.isfinite(Dg.h) &
         np.isfinite(Dg.wind) & (Dg.age >= 0) & (Dg.G_true > 0) & (Dg.G_rv > 0))
    Dg = Dg[m].reset_index(drop=True)
    # Need gated predictions on Dg order: D is a superset filter of Dg? D has same rows maybe fewer due age finite; map by index
    # Build gated predictions for all rows of Dg using same LOSO protocol on Dg itself.
    y_true_g = Dg.G_true.to_numpy(); y_rv_g = Dg.G_rv.to_numpy(); wind_g = Dg.wind.to_numpy()
    age_g = Dg.age.to_numpy(); h_g = np.nan_to_num(Dg.h.to_numpy()); w_g = Dg.wind.to_numpy()
    scale_g = float(np.max(np.abs(y_true_g)))
    Gt = y_true_g / scale_g; Gr = y_rv_g / scale_g
    ag_z = (age_g - age_g.mean()) / (age_g.std() + 1e-8)
    ht_z = (h_g - h_g.mean()) / (h_g.std() + 1e-8)
    wd_z = (w_g - w_g.mean()) / (w_g.std() + 1e-8)
    Cg = np.column_stack([wd_z, ag_z, ht_z]).astype(np.float32)
    gated_g = np.zeros(len(Dg))
    for wl in np.unique(wind_g):
        te = np.where(wind_g == wl)[0]; tr = np.where(wind_g != wl)[0]
        gm = fit_gated(Gr[tr], Cg[tr], Gt[tr], seed=SEED % 1000, K=4)
        gated_g[te] = pred_gated(gm, Gr[te], Cg[te]) * scale_g
    # RF and HGB predictions on Dg (same LOSO protocol) for collapse comparison
    Fg = np.column_stack([Gr, ag_z, ht_z, wd_z])
    rf_g = np.zeros(len(Dg)); hgb_g = np.zeros(len(Dg))
    for wl in np.unique(wind_g):
        te = np.where(wind_g == wl)[0]; tr = np.where(wind_g != wl)[0]
        rf_g[te] = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.8,
                                         random_state=SEED, n_jobs=-1).fit(Fg[tr], Gt[tr]).predict(Fg[te]) * scale_g
        hgb_g[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                  l2_regularization=1.0, min_samples_leaf=15,
                                                  random_state=SEED).fit(Fg[tr], Gt[tr]).predict(Fg[te]) * scale_g
    col = collapse_metrics(Dg, gated_g, extra_preds={"G_rf": rf_g, "G_hgb": hgb_g}, B=B_COLLAPSE)
    print("\n=== collapse metrics ===")
    print(json.dumps(col, indent=2))

    report = {
        "description": "WP3: baselines under leave-one-wind-out + trajectory-cluster bootstrap CI",
        "n_samples": int(len(D)), "n_winds": int(len(winds)), "winds": [float(w) for w in winds],
        "protocol": {"scale": "global max|G_true| (same as original study)",
                     "seed": SEED, "gated_K": 4, "gated_epochs": 600, "gated_lr": 0.005,
                     "mlp_arch": "16-16 ReLU", "bootstrap_B_main": B_MAIN, "bootstrap_B_collapse": B_COLLAPSE},
        "summary": summary,
        "gated_single_seed_stats": seed_stats,
        "bootstrap_ci": boot,
        "collapse_test": col,
    }
    with open(os.path.join(RES, "wp3_baselines_ci.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nsaved:", os.path.join(RES, "wp3_baselines_ci.json"))


if __name__ == "__main__":
    main()