"""Claude (Opus 5.5) half-text split reliability: validate ratings, then direct split-half per construct.
Reads $BENCH_WORK/claudesplit/ratings/*.jsonl; writes $BENCH_WORK/claudesplit/claudesplit_reliability.{json,csv}.
Separate from the gpt-6.2-sol frontier route; no hybrid readout (that would need Claude full-text training ratings)."""
import json, sys, glob, collections
import numpy as np, pandas as pd
from common import persons, RESULTS, WORK, PRED, SEED
from frontier import DOMAINS
from split_frontier import sb, boot_ci
D = WORK / "claudesplit"; man = json.load(open(D / "manifest.json"))
rat, dup, bad = {}, [], []
for f in sorted(glob.glob(str(D / "ratings" / "*.jsonl"))):
    for n, l in enumerate(open(f, encoding="utf-8")):
        if not l.strip(): continue
        try: d = json.loads(l)
        except Exception: bad.append((f, n, "json")); continue
        if d.get("id") in rat: dup.append(d["id"])
        rat[d.get("id")] = d
missing = {}
for m in man:
    miss = []
    for cid in m["ids"]:
        d = rat.get(cid)
        ok = d is not None and all(isinstance(d.get(k), int) and (1 <= d[k] <= 7 if k[0] == "f" else m["lo"] <= d[k] <= m["hi"]) for k in m["keys"])
        if not ok: miss.append(cid)
    if miss: missing[m["packet"]] = miss
print("ratings", len(rat), "dups", len(dup), "badlines", len(bad), "invalid/missing", {k: len(v) for k, v in missing.items()})
if "--check" in sys.argv: json.dump(missing, open(D / "missing.json", "w"), indent=1); sys.exit(0)
rng = np.random.default_rng(SEED); ps = persons(); s = json.load(open(RESULTS / "split_sample.json"))["domains"]
emb = {k: pd.read_csv(PRED / f"{k}_halves.csv") for k in ("e5l", "oai3l")}
bad_ids = {c for v in missing.values() for c in v}
rows = []
for dom, (_, cons, lo, hi) in DOMAINS.items():
    sel = [i for i in s[dom]["person_index"] if f"h{i:05d}o" not in bad_ids and f"h{i:05d}e" not in bad_ids]
    pids = {ps[i]["pid"] for i in sel}
    for c in cons:
        a = np.array([rat[f"h{i:05d}o"][f"c_{c}"] for i in sel], float); b = np.array([rat[f"h{i:05d}e"][f"c_{c}"] for i in sel], float)
        y = np.array([ps[i]["targets"][c] for i in sel], float)
        r = float(np.corrcoef(a, b)[0, 1])
        out = {"domain": dom, "construct": c, "n_persons": len(sel), "claude_direct_sd_half": round(float((a.std() + b.std()) / 2), 3),
               "claude_direct_split_half_r": round(r, 3), "claude_direct_spearman_brown": round(sb(r), 3),
               "claude_direct_spearman_brown_ci95": boot_ci(a, b, rng),
               "claude_direct_r_half_with_target": round(float((np.corrcoef(a, y)[0, 1] + np.corrcoef(b, y)[0, 1]) / 2), 3)}
        for k, h in emb.items():
            hh = h[(h.construct == c) & h.pid.isin(pids)]
            rr = float(np.corrcoef(hh.odd, hh.even)[0, 1])
            out[f"{k}_n"] = len(hh); out[f"{k}_spearman_brown"] = round(sb(rr), 3)
            out[f"{k}_spearman_brown_ci95"] = boot_ci(hh.odd.to_numpy(), hh.even.to_numpy(), rng)
        rows.append(out); print(json.dumps(out))
df = pd.DataFrame(rows)
summ = {k: round(float(df[k].median()), 3) for k in df.columns if k.endswith("spearman_brown")}
df.to_csv(D / "claudesplit_reliability.csv", index=False, lineterminator="\n")
json.dump({"reader": "Claude Opus 5.5 subagents (12 packets, odd and even halves rated by disjoint agents, frontier prompt wording); NOT gpt-6.2-sol",
           "limitation": "texts rated in batches of 61-150 within one context, not as independent requests",
           "median_over_constructs": summ, "rows": rows}, open(D / "claudesplit_reliability.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
