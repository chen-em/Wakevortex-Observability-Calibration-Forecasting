#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WP10: trajectory-cluster paired bootstrap for long-horizon envelope rules.

Resamples whole trajectories (case + LID clusters), preserving pairing between
rules.  Reports per-rule bootstrap CIs and paired differences/one-sided bounds
for under-prediction rate (u5), log MAE and early-release rate on the
t*=1.5 Protocol A/B backtests.

Outputs: results/wp10_paired_bootstrap.json
"""
import os
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
B = 3000
SEED = 123
RULES = ["single_pt", "gate_pt", "single_env", "gate_env", "gate_flat", "gate_mix",
         "gate2_env", "always_hold", "oracle"]
PAIRS = [
    ("gate_mix", "single_pt"),
    ("gate_mix", "gate_pt"),
    ("gate_pt", "single_pt"),
    ("gate_mix", "always_hold"),
    ("gate_mix", "oracle"),
    ("single_env", "single_pt"),
    ("gate_env", "single_pt"),
]
MARGIN_LOGMAAE = 0.02  # 2% in natural-log units


def metrics(sub, rule):
    n = len(sub)
    allc = sub[sub.true_cross_in_suffix.to_numpy(dtype=bool)]
    out = {
        "u5": float(sub[rule + "_under5"].mean()),
        "logmae": float(sub[rule + "_logmae"].mean()),
        "early_release": (float(allc[rule + "_early_release"].eq(True).mean()) if len(allc) else np.nan),
        "n_cross": int(len(allc)),
    }
    return out


def boot_metrics(sub, rng):
    groups = [g.index.to_numpy() for _, g in sub.groupby(["case", "LID"], sort=False)]
    n = len(groups)
    out = {r: {"u5": np.zeros(B), "logmae": np.zeros(B), "early_release": np.zeros(B)} for r in RULES}
    # pre-extract arrays
    idx_all = sub.index.to_numpy()
    cols = {
        "u5": {r: sub[r + "_under5"].to_numpy() for r in RULES},
        "logmae": {r: sub[r + "_logmae"].to_numpy() for r in RULES},
        "er": {r: sub[r + "_early_release"].to_numpy() for r in RULES},
    }
    cross = sub.true_cross_in_suffix.to_numpy(dtype=bool)
    for b in range(B):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([groups[p] for p in pick])
        # groups store row positions because sub has a reset 0..N-1 index
        p = idx
        for r in RULES:
            out[r]["u5"][b] = cols["u5"][r][p].mean()
            out[r]["logmae"][b] = cols["logmae"][r][p].mean()
            cr = cross[p]
            if cr.any():
                er = cols["er"][r][p][cr]
                out[r]["early_release"][b] = np.mean(er == True)  # noqa: E712
            else:
                out[r]["early_release"][b] = np.nan
    return out


def main():
    R = pd.read_csv(os.path.join(RES, "wp1_envelope_rows.csv"))
    rng = np.random.default_rng(SEED)
    report = {"description": "Long-horizon rule paired trajectory-cluster bootstrap",
              "bootstrap_B": B, "seed": SEED,
              "design": "resample whole trajectories (case, LID) with replacement; rules stay paired",
              "non_inferiority_margin_logmae": MARGIN_LOGMAAE,
              "protocols": {}}
    for proto, sub in R.groupby("protocol", sort=True):
        sub = sub.reset_index(drop=True)
        point = {r: metrics(sub, r) for r in RULES}
        boots = boot_metrics(sub, rng)
        p_out = {"n_traj": int(len(sub)), "n_cross": int(sub.true_cross_in_suffix.sum()),
                 "point": point, "rules_ci95": {}, "paired": {}}
        for r in RULES:
            p_out["rules_ci95"][r] = {}
            for k in ["u5", "logmae", "early_release"]:
                vals = boots[r][k]
                p_out["rules_ci95"][r][k] = [round(float(np.nanpercentile(vals, 2.5)), 4),
                                             round(float(np.nanpercentile(vals, 97.5)), 4)]
        for a, b in PAIRS:
            entry = {}
            for k in ["u5", "logmae", "early_release"]:
                d = boots[a][k] - boots[b][k]
                d = d[np.isfinite(d)]
                obs = point[a][k] - point[b][k]
                entry[k] = {
                    "point_diff_A_minus_B": round(float(obs), 4),
                    "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                    "p_two_sided_approx": round(float(2 * min(np.mean(d <= 0), np.mean(d >= 0))), 4),
                }
                if k == "logmae":
                    upper95 = float(np.percentile(d, 95))
                    entry[k]["one_sided_95_upper"] = round(upper95, 4)
                    entry[k]["non_inferior_at_margin_0p02"] = bool(upper95 < MARGIN_LOGMAAE)
            p_out["paired"]["%s_minus_%s" % (a, b)] = entry
        report["protocols"][proto] = p_out

    with open(os.path.join(RES, "wp10_paired_bootstrap.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()