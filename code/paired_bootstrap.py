# -*- coding: utf-8 -*-
"""Paired bootstrap intervals for differences between the methods run here, on the same persons.

Persons (texts) are resampled jointly across methods, so each interval reflects only the disagreement between the
methods, not the sampling of persons twice. For Essays, the resampling unit is the essay, drawn jointly across all
five traits. Chiron and GPT-6 Sol released no per-person outputs, so comparisons with them are unpaired: they are
reported with Zou (2007) intervals for two correlations sharing the criterion, under assumed correlations between
the two readers' predictions (0, .5, .7, .9).

Usage: python paired_bootstrap.py    (after fit.py e5l, fit.py oai3l, fit.py tfidf and frontier.py fit)
Writes results/paired_bootstrap.csv / .json and results/unpaired_vs_chiron.json.
"""
import itertools
import json
import math

import numpy as np
import pandas as pd

from common import (CHIRON, CHIRON_ESSAYS_ACC, CHIRON_ESSAYS_SEM, GPT_ESSAYS_ACC, PRED, RESULTS, SEED, TRAITS,
                    biserial, write_json)

B = 5000
rng = np.random.default_rng(SEED)
METHODS = ["e5l", "oai3l", "tfidf", "sol_direct", "sol_hybrid"]


def load(kind):
    """kind: 'test' or 'essays_cv10'. Returns a long frame with a 'method' column."""
    out = []
    for k in ("e5l", "oai3l", "tfidf"):
        d = pd.read_csv(PRED / f"{k}_{kind}.csv")
        d["method"] = k
        out.append(d)
    d = pd.read_csv(PRED / f"sol_{kind}.csv")
    d["method"] = "sol_" + d["method"]
    out.append(d)
    d = pd.concat(out, ignore_index=True)
    return d[d.method.isin(METHODS)]


def wide(df, value):
    w = df.pivot_table(index=["pid", "construct"], columns="method", values=value, aggfunc="first")
    y = df.groupby(["pid", "construct"])["y"].first()
    w = w.join(y).dropna()
    return w


def rows_for(stat_fn, base_index, label_fn, extra):
    """stat_fn(index array) -> dict method -> value. Returns point, CIs for each method and each pair."""
    point = stat_fn(np.arange(base_index))
    boots = [stat_fn(rng.integers(0, base_index, base_index)) for _ in range(B)]
    res = []
    for a, b in itertools.combinations(METHODS, 2):
        diffs = np.array([bt[a] - bt[b] for bt in boots])
        res.append({**extra, "comparison": f"{a} - {b}", "estimate": round(point[a] - point[b], 3),
                    "ci95": [round(float(np.percentile(diffs, q)), 3) for q in (2.5, 97.5)],
                    "share_boot_gt_0": round(float((diffs > 0).mean()), 3), "statistic": label_fn})
    for m in METHODS:
        v = np.array([bt[m] for bt in boots])
        res.append({**extra, "comparison": m, "estimate": round(point[m], 3),
                    "ci95": [round(float(np.percentile(v, q)), 3) for q in (2.5, 97.5)], "statistic": label_fn})
    return res


out = []
# 1. Continuous constructs: held-out Pearson r on Chiron's test persons
test = load("test")
for c in ["anger", "anxiety", "empathic_concern"]:
    w = wide(test[test.construct == c], "pred").reset_index()
    P, y = w[METHODS].to_numpy(), w["y"].to_numpy()

    def stat(k, P=P, y=y):
        return {m: float(np.corrcoef(P[k, j], y[k])[0, 1]) for j, m in enumerate(METHODS)}
    out += rows_for(stat, len(w), "held-out r", {"construct": c, "n": len(w)})

# 2. Essays: 10-fold CV r over all labelled essays, biserial-corrected, per trait and median over traits
cv = load("essays_cv10")
W = {t: wide(cv[cv.construct == t], "pred") for t in TRAITS}
pids = sorted(set.intersection(*[set(W[t].index.get_level_values(0)) for t in TRAITS]))
A = {t: W[t].droplevel(1).loc[pids] for t in TRAITS}
Y = np.column_stack([A[t]["y"].to_numpy() for t in TRAITS])
PP = {m: np.column_stack([A[t][m].to_numpy() for t in TRAITS]) for m in METHODS}


def trait_r(k):
    out = {}
    for m in METHODS:
        out[m] = [biserial(float(np.corrcoef(PP[m][k, j], Y[k, j])[0, 1]), float(Y[k, j].mean())) for j in range(5)]
    return out


def med(k):
    tr = trait_r(k)
    return {m: float(np.median(tr[m])) for m in METHODS}


out += rows_for(med, len(pids), "CV10 biserial r, median of 5 traits", {"construct": "essays_big5_median", "n": len(pids)})
for j, t in enumerate(TRAITS):
    def one(k, j=j):
        tr = trait_r(k)
        return {m: tr[m][j] for m in METHODS}
    out += rows_for(one, len(pids), "CV10 biserial r", {"construct": f"essays_{t}", "n": len(pids)})

# 3. Essays: mean accuracy over 5 traits x the 123 test essays
tt = test[test.construct.isin(TRAITS)]
Wc = {t: wide(tt[tt.construct == t], "correct").droplevel(1) for t in TRAITS}
ids = sorted(set.intersection(*[set(Wc[t].index) for t in TRAITS]))
CC = {m: np.column_stack([Wc[t].loc[ids, m].to_numpy() for t in TRAITS]) for m in METHODS}


def acc(k):
    return {m: float(CC[m][k].mean()) for m in METHODS}


out += rows_for(acc, len(ids), "test accuracy, mean of 5 traits", {"construct": "essays_accuracy", "n": len(ids)})

df = pd.DataFrame(out)
df.to_csv(RESULTS / "paired_bootstrap.csv", index=False, lineterminator="\n")
write_json(RESULTS / "paired_bootstrap.json", {"B": B, "seed": SEED, "rows": out})

# 4. Comparisons with Chiron's and GPT-6 Sol's published figures (no per-person outputs: unpaired)
def zou_ci(r12, r13, r23, n, z=1.959964):
    """CI for r12 - r13 with overlapping variable y (Zou, 2007): r12 = r(y, reader), r13 = r(y, Chiron),
    r23 = assumed correlation between the two sets of predictions. r23 = 0 gives the independent-samples
    form used as the unpaired default."""
    def fci(r):
        zz, se = math.atanh(r), 1 / math.sqrt(n - 3)
        return math.tanh(zz - z * se), math.tanh(zz + z * se)
    l1, u1 = fci(r12)
    l2, u2 = fci(r13)
    if r23 is None:
        c = 0.0
    else:
        c = ((r23 - 0.5 * r12 * r13) * (1 - r12 ** 2 - r13 ** 2 - r23 ** 2) + r23 ** 3) / ((1 - r12 ** 2) * (1 - r13 ** 2))
    lo = r12 - r13 - math.sqrt((r12 - l1) ** 2 + (u2 - r13) ** 2 - 2 * c * (r12 - l1) * (u2 - r13))
    hi = r12 - r13 + math.sqrt((u1 - r12) ** 2 + (r13 - l2) ** 2 - 2 * c * (u1 - r12) * (r13 - l2))
    return [round(lo, 3), round(hi, 3)]


# observed correlations between the readers' own predictions: a guide to plausible values for Chiron
guide = {}
for c in ["anger", "anxiety", "empathic_concern"]:
    w = wide(test[test.construct == c], "pred")
    cm = w[METHODS].corr()
    guide[c] = {f"{a}~{b}": round(float(cm.loc[a, b]), 3) for a, b in itertools.combinations(["e5l", "oai3l", "sol_hybrid"], 2)}

unp = []
ASSUMED = [None, 0.5, 0.7, 0.9]
for c, dom in [("anger", "covid19_real_world_worry_rw3d"), ("anxiety", "covid19_real_world_worry_rw3d"),
               ("empathic_concern", "empathic_reactions_buechel2018")]:
    ch_r, _, g_r, _ = CHIRON[(dom, c)]
    n = int(df[(df.construct == c)].n.iloc[0])
    for m in METHODS:
        r = float(df[(df.construct == c) & (df.comparison == m)].estimate.iloc[0])
        for ref, rr in (("chiron", ch_r), ("gpt6sol_published", g_r)):
            row = {"construct": c, "method": m, "versus": ref, "r": r, "r_ref": rr, "diff_r": round(r - rr, 3), "n": n}
            for a in ASSUMED:
                key = "independent" if a is None else f"pred_corr_{a}"
                row[f"ci95_{key}"] = zou_ci(r, rr, a, n)
                row[f"ci90_{key}"] = zou_ci(r, rr, a, n, z=1.644854)
            unp.append(row)
for m in METHODS:
    sel = df[(df.construct == "essays_accuracy") & (df.comparison == m)]
    a = float(sel.estimate.iloc[0])
    lo, hi = sel.ci95.iloc[0]
    se_m = (hi - lo) / (2 * 1.96)
    for ref, v, s_ in (("chiron", CHIRON_ESSAYS_ACC, CHIRON_ESSAYS_SEM), ("gpt6sol_published", GPT_ESSAYS_ACC, 0.0208)):
        se = math.sqrt(se_m ** 2 + s_ ** 2)
        d = a - v
        unp.append({"construct": "essays_accuracy", "method": m, "versus": ref, "acc": a, "acc_ref": v,
                    "diff": round(d, 4), "ci95_independent": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)],
                    "min_detectable_diff_80pct_power": round(2.8 * se, 3)})
write_json(RESULTS / "unpaired_vs_chiron.json", {
    "note": ("Unpaired: the published figures have no per-person outputs. Differences on the r scale; intervals by "
             "Zou (2007) for overlapping correlations, under an assumed correlation between the two readers' "
             "predictions ('independent' = 0). GPT-6 Sol published figures exclude refused requests."),
    "observed_correlations_between_reader_predictions": guide, "rows": unp})
print(df[df.comparison.str.contains(" - ")].to_string())
