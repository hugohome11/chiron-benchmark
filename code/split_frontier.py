# -*- coding: utf-8 -*-
"""Split-text reliability of the frontier route.

Each sampled test text is cut into its odd and even chunks (the same chunks the embedding readout uses), and each half
is rated separately by gpt-6.2-sol with exactly the request body used for full texts (frontier.body). Sample: all
Essays test essays with 2+ chunks, and a seeded random sample of 300 test texts with 2+ chunks from each of COVID-19
RW3D and Buechel empathy. Embedding split-half figures are recomputed on the same persons for a like-for-like table.

Usage:
  python split_frontier.py sample     # writes results/split_sample.json (no API call)
  python split_frontier.py estimate   # projected cost from the full-text run's per-request usage (no API call)
  python split_frontier.py submit     # needs OPENAI_API_KEY; refuses if the projection exceeds CAP
  python split_frontier.py analyse    # results/split_reliability.csv / .json
"""
import json
import sys

import numpy as np
import pandas as pd

from common import CACHE, PRED, RESULTS, SEED, model, persons, write_json
from frontier import DOMAINS, FEATURES, PRICE, body, features, load_ratings, run_batches

N_SAMPLE = {"covid19_real_world_worry_rw3d": 300, "empathic_reactions_buechel2018": 300}
CAP = 6.0
TAG = "solsplit"


def halves(p):
    ch = p["chunks"]
    return " ".join(ch[0::2]), " ".join(ch[1::2])


def sample():
    ps = persons()
    rng = np.random.default_rng(SEED)
    out = {}
    for dom in DOMAINS:
        idx = [i for i, p in enumerate(ps) if p["domain"] == dom and p["split"] == "test" and len(p["chunks"]) >= 2]
        k = N_SAMPLE.get(dom)
        chosen = sorted(idx) if k is None else sorted(rng.choice(idx, size=k, replace=False).tolist())
        out[dom] = {"eligible_test_persons_2plus_chunks": len(idx), "sampled": len(chosen),
                    "person_index": chosen, "pid": [ps[i]["pid"] for i in chosen]}
    write_json(RESULTS / "split_sample.json", {"seed": SEED, "domains": out})
    print({d: (v["eligible_test_persons_2plus_chunks"], v["sampled"]) for d, v in out.items()})


def requests():
    ps = persons()
    s = json.load(open(RESULTS / "split_sample.json"))["domains"]
    reqs = []
    for dom, v in s.items():
        for i in v["person_index"]:
            odd, even = halves(ps[i])
            reqs += [(f"h{i:05d}o", body(dom, odd)), (f"h{i:05d}e", body(dom, even))]
    return reqs


def estimate():
    """Per request: full-text input tokens minus half the text's tokens (text tokens scaled from character counts,
    calibrated on the full run), output tokens as in the full run for that person."""
    ps = persons()
    use = {}
    for l in (l for f in sorted(CACHE.glob("sol_out_*.jsonl")) for l in open(f, encoding="utf-8")):
        d = json.loads(l)
        u = ((d.get("response") or {}).get("body") or {}).get("usage") or {}
        use[int(d["custom_id"][1:])] = (u.get("input_tokens", 0), u.get("output_tokens", 0))
    # tokens per character of text, from a least-squares fit of input tokens on text length across all persons
    n = np.array([len(p["text"]) for p in ps], float)
    tin = np.array([use[i][0] for i in range(len(ps))], float)
    slope, icpt = np.polyfit(n, tin, 1)
    s = json.load(open(RESULTS / "split_sample.json"))["domains"]
    tot, by = 0.0, {}
    for dom, v in s.items():
        c = 0.0
        for i in v["person_index"]:
            p = ps[i]
            for half in halves(p):
                tin_h = icpt + slope * len(half)
                c += (tin_h * PRICE[0] + use[i][1] * PRICE[2]) / 1e6
        by[dom] = round(c, 2)
        tot += c
    est = {"requests": 2 * sum(v["sampled"] for v in s.values()), "tokens_per_char": round(slope, 4),
           "fixed_input_tokens": round(icpt), "usd_by_domain": by, "usd_total": round(tot, 2), "cap_usd": CAP}
    print(json.dumps(est))
    return est


def submit():
    est = estimate()
    if est["usd_total"] > CAP:
        sys.exit(f"projected USD {est['usd_total']} exceeds the cap of USD {CAP}; nothing submitted")
    run_batches(requests(), TAG, CAP, chunk=2000)


def sb(r):
    return 2 * r / (1 + r)


def boot_ci(a, b, rng, B=2000):
    n = len(a)
    vals = []
    for _ in range(B):
        k = rng.integers(0, n, n)
        vals.append(sb(np.corrcoef(a[k], b[k])[0, 1]))
    return [round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]


def analyse():
    rng = np.random.default_rng(SEED)
    ps = persons()
    s = json.load(open(RESULTS / "split_sample.json"))["domains"]
    half = load_ratings(CACHE / f"{TAG}_results.jsonl")
    full = {int(k[1:]): v for k, v in load_ratings(CACHE / "sol_results.jsonl").items()}
    emb = {k: pd.read_csv(PRED / f"{k}_halves.csv") for k in ("e5l", "oai3l")}
    rows = []
    for dom, (_, cons, lo, hi) in DOMAINS.items():
        sel = [i for i in s[dom]["person_index"] if f"h{i:05d}o" in half and f"h{i:05d}e" in half]
        tr = [i for i, p in enumerate(ps) if p["domain"] == dom and p["split"] == "train" and i in full]
        Xtr = np.array([features(full[i], cons, lo, hi) for i in tr])
        Xo = np.array([features(half[f"h{i:05d}o"], cons, lo, hi) for i in sel])
        Xe = np.array([features(half[f"h{i:05d}e"], cons, lo, hi) for i in sel])
        Xf = np.array([features(full[i], cons, lo, hi) for i in sel])
        pids = {ps[i]["pid"] for i in sel}
        for j, c in enumerate(cons):
            ytr = np.array([ps[i]["targets"][c] for i in tr], float)
            y = np.array([ps[i]["targets"][c] for i in sel], float)
            m = model().fit(Xtr, ytr)  # the same hybrid readout as frontier.fit, trained on full training texts
            col = len(FEATURES) + j
            out = {"domain": dom, "construct": c, "n_persons": len(sel)}
            for kind, a, b, f in (("sol_direct", Xo[:, col], Xe[:, col], Xf[:, col]),
                                  ("sol_hybrid", m.predict(Xo), m.predict(Xe), m.predict(Xf))):
                r = float(np.corrcoef(a, b)[0, 1])
                out[f"{kind}_split_half_r"] = round(r, 3)
                out[f"{kind}_spearman_brown"] = round(sb(r), 3)
                out[f"{kind}_spearman_brown_ci95"] = boot_ci(a, b, rng)
                out[f"{kind}_r_half_with_full"] = round(float((np.corrcoef(a, f)[0, 1] + np.corrcoef(b, f)[0, 1]) / 2), 3)
                out[f"{kind}_r_full_with_target"] = round(float(np.corrcoef(f, y)[0, 1]), 3)
                out[f"{kind}_r_half_with_target"] = round(float((np.corrcoef(a, y)[0, 1] + np.corrcoef(b, y)[0, 1]) / 2), 3)
            for k, h in emb.items():
                hh = h[(h.construct == c) & h.pid.isin(pids)]
                r = float(np.corrcoef(hh.odd, hh.even)[0, 1])
                out[f"{k}_n"] = len(hh)
                out[f"{k}_spearman_brown"] = round(sb(r), 3)
                out[f"{k}_spearman_brown_ci95"] = boot_ci(hh.odd.to_numpy(), hh.even.to_numpy(), rng)
            rows.append(out)
            print(json.dumps(out), flush=True)
    df = pd.DataFrame(rows)
    summ = {k: round(float(df[k].median()), 3) for k in df.columns if k.endswith("spearman_brown")}
    df.to_csv(RESULTS / "split_reliability.csv", index=False, lineterminator="\n")
    write_json(RESULTS / "split_reliability.json", {"median_over_constructs": summ, "rows": rows})
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"sample": sample, "estimate": estimate, "submit": submit, "analyse": analyse}[sys.argv[1]]()
