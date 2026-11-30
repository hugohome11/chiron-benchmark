# -*- coding: utf-8 -*-
"""Embedding readout: ridge per construct on mean-pooled chunk embeddings, alpha tuned by CV inside the training split.

Usage: python fit.py KEY   (e5l | oai3l | tfidf)
Reads $BENCH_WORK/data/persons.jsonl and $BENCH_WORK/cache/<KEY>_chunks.npy (not needed for tfidf).
Writes results/<KEY>_metrics.csv and .json, and per-person predictions to $BENCH_WORK/predictions/<KEY>_*.csv.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_predict

from common import (CACHE, CHIRON, CHIRON_ESSAYS_ACC, GPT_ESSAYS_ACC, PRED, RESULTS, SEED, TRAITS, biserial,
                    fisher_ci, model, persons as load_persons, write_json)

KEY = sys.argv[1]
rng = np.random.default_rng(SEED)
B_SE = 200

persons = load_persons()
offs = np.cumsum([0] + [len(p["chunks"]) for p in persons])

if KEY == "tfidf":
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    chunks = [c for p in persons for c in p["chunks"]]
    train_chunks = [c for p in persons if p["split"] == "train" for c in p["chunks"]]
    # vocabulary, IDF weights and the SVD basis are fitted on training texts only
    tv = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True).fit(train_chunks)
    svd = TruncatedSVD(300, random_state=SEED).fit(tv.transform(train_chunks))
    E = svd.transform(tv.transform(chunks)).astype(np.float32)
else:
    E = np.load(CACHE / f"{KEY}_chunks.npy").astype(np.float32)
assert len(E) == offs[-1], "chunk cache does not match persons.jsonl"
E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9

X_all = np.stack([E[offs[i]:offs[i + 1]].mean(0) for i in range(len(persons))])


def reliability(m, idx, construct, halves_out):
    """Odd vs even chunks (split-half, Spearman-Brown) and a bootstrap per-person SE, for persons with 2+ chunks."""
    # the readout is linear in the pooled embedding, so score(mean of chunks) = b + mean(chunk scores)
    sc, rg = m[0], m[-1]
    w = rg.coef_ / sc.scale_
    b0 = rg.intercept_ - float(np.sum(rg.coef_ * sc.mean_ / sc.scale_))
    halves, ses, scores = [], [], []
    for i in idx:
        k = offs[i + 1] - offs[i]
        if k < 2:
            continue
        cs = E[offs[i]:offs[i + 1]] @ w
        halves.append((b0 + cs[0::2].mean(), b0 + cs[1::2].mean()))
        halves_out.append({"pid": persons[i]["pid"], "construct": construct, "odd": halves[-1][0], "even": halves[-1][1]})
        boot = b0 + cs[rng.integers(0, k, (B_SE, k))].mean(1)
        ses.append(np.std(boot, ddof=1))
        scores.append(b0 + cs.mean())
    h = np.array(halves)
    r = np.corrcoef(h.T)[0, 1]
    ses, scores = np.array(ses), np.array(scores)
    return {"n_2plus_chunks": len(h), "split_half_r": round(float(r), 3), "spearman_brown": round(float(2 * r / (1 + r)), 3),
            "median_person_se_over_score_sd": round(float(np.median(ses) / scores.std(ddof=1)), 3),
            "rel_from_se": round(float(1 - np.mean(ses ** 2) / scores.var(ddof=1)), 3)}


rows, CORRECT = [], {}
test_pred, cv_pred, halves_out = [], [], []
for dom in ["essays_big5", "covid19_real_world_worry_rw3d", "empathic_reactions_buechel2018"]:
    idx = [i for i, p in enumerate(persons) if p["domain"] == dom]
    tr = [i for i in idx if persons[i]["split"] == "train"]
    te = [i for i in idx if persons[i]["split"] == "test"]
    targets = TRAITS if dom == "essays_big5" else sorted(persons[te[0]]["targets"])
    for t in targets:
        tr_t = [i for i in tr if t in persons[i]["targets"]]
        te_t = [i for i in te if t in persons[i]["targets"]]
        ytr = np.array([persons[i]["targets"][t] for i in tr_t], float)
        yte = np.array([persons[i]["targets"][t] for i in te_t], float)
        m = model().fit(X_all[tr_t], ytr)
        pte = m.predict(X_all[te_t])
        r = float(np.corrcoef(pte, yte)[0, 1])
        slope, intercept = np.polyfit(pte, yte, 1)
        row = {"emb": KEY, "domain": dom, "construct": t, "n_train": len(tr_t), "n_test": len(te_t),
               "alpha": float(m[-1].alpha_), "r": round(r, 3), "r_ci95": fisher_ci(r, len(te_t)),
               "calib_slope": round(float(slope), 3), "calib_intercept": round(float(intercept), 3)}
        correct = None
        if dom == "essays_big5":
            p_hi = ytr.mean()
            oof = cross_val_predict(model(), X_all[tr_t], ytr, cv=KFold(5, shuffle=True, random_state=SEED))
            thr = float(np.quantile(oof, 1 - p_hi))  # threshold from training (out-of-fold) predictions only
            correct = ((pte > thr).astype(int) == yte).astype(float)
            CORRECT[t] = correct
            row.update({"r_biserial_corrected": round(biserial(r, yte.mean()), 3),
                        "accuracy": round(float(correct.mean()), 3), "threshold_from_train": round(thr, 4)})
            # precise r: 10-fold CV over all 2,344 labelled essays (one essay per author, so author-disjoint)
            allx = tr_t + te_t
            ally = np.concatenate([ytr, yte])
            cvp = cross_val_predict(model(), X_all[allx], ally, cv=KFold(10, shuffle=True, random_state=SEED))
            rcv = float(np.corrcoef(cvp, ally)[0, 1])
            row.update({"cv10_all_r": round(rcv, 3), "cv10_all_r_ci95": fisher_ci(rcv, len(ally)),
                        "cv10_all_r_biserial": round(biserial(rcv, ally.mean()), 3)})
            cv_pred += [{"pid": persons[i]["pid"], "construct": t, "y": float(y), "pred": float(v)}
                        for i, y, v in zip(allx, ally, cvp)]
        else:
            row.update({"mae": round(float(np.mean(np.abs(pte - yte))), 3),
                        "sd_ratio": round(float(pte.std(ddof=1) / yte.std(ddof=1)), 3)})
            ch = CHIRON.get((dom, t))
            if ch:
                row.update({"chiron_r": ch[0], "chiron_mae": ch[1], "gpt6sol_r": ch[2], "gpt6sol_mae": ch[3]})
        test_pred += [{"pid": persons[i]["pid"], "construct": t, "y": float(y), "pred": float(v),
                       "correct": (None if correct is None else float(c))}
                      for k, (i, y, v) in enumerate(zip(te_t, yte, pte))
                      for c in [None if correct is None else correct[k]]]
        row.update(reliability(m, te_t, t, halves_out))
        rows.append(row)
        print(json.dumps(row), flush=True)

df = pd.DataFrame(rows)
summary = {"emb": KEY}
ess = df[df.domain == "essays_big5"]
te = [i for i, p in enumerate(persons) if p["domain"] == "essays_big5" and p["split"] == "test"]
summary["essays_mean_accuracy"] = round(float(ess.accuracy.mean()), 4)
C = np.column_stack([CORRECT[t] for t in TRAITS])
nb = len(C)
boots = [C[rng.integers(0, nb, nb)].mean() for _ in range(5000)]
summary["essays_mean_accuracy_ci95"] = [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
summary["essays_chiron_accuracy"] = CHIRON_ESSAYS_ACC
summary["essays_gpt6sol_accuracy"] = GPT_ESSAYS_ACC
summary["essays_median_r_biserial_test"] = round(float(ess.r_biserial_corrected.median()), 3)
summary["essays_median_r_biserial_cv10"] = round(float(ess.cv10_all_r_biserial.median()), 3)
summary["essays_median_spearman_brown"] = round(float(ess.spearman_brown.median()), 3)
summary["median_spearman_brown_all"] = round(float(df.spearman_brown.median()), 3)
df.to_csv(RESULTS / f"{KEY}_metrics.csv", index=False, lineterminator="\n")
write_json(RESULTS / f"{KEY}_metrics.json", {"summary": summary, "rows": rows})
pd.DataFrame(test_pred).to_csv(PRED / f"{KEY}_test.csv", index=False, lineterminator="\n")
pd.DataFrame(cv_pred).to_csv(PRED / f"{KEY}_essays_cv10.csv", index=False, lineterminator="\n")
pd.DataFrame(halves_out).to_csv(PRED / f"{KEY}_halves.csv", index=False, lineterminator="\n")
print(json.dumps(summary, indent=1))
