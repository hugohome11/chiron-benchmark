# -*- coding: utf-8 -*-
"""Frontier-model route: OpenAI gpt-6.2-sol reads each text once and returns (a) a direct rating of the domain's
constructs and (b) ratings of 30 behaviour features. "Direct" is the model's own rating with nothing fitted.
"Hybrid" is the 30 features plus the direct ratings, through the same ridge readout as fit.py, trained on the
training split only.

Usage:
  python frontier.py submit      # needs OPENAI_API_KEY; Batch API, resumable; writes $BENCH_WORK/cache/sol_results.jsonl
  python frontier.py fit         # results/sol_metrics.csv / .json and $BENCH_WORK/predictions/sol_*.csv
  python frontier.py check-bodies PATH...   # compare request bodies with saved batch input files
"""
import json
import math
import sys
import time

import numpy as np

from common import CACHE, CHIRON, PRED, RESULTS, SEED, biserial, fisher_ci, model, persons, write_json

OAI_MODEL, OAI_CHUNK = "gpt-6.2-sol", 1000
# Batch prices in USD per 1M tokens (OpenAI pricing page, read 2026-11-30): input, cached input, output
PRICE = (1.00, 0.05, 5.00)
COST_CAP = 25.0  # stop if the projected total after any chunk exceeds this

FEATURES = [
    "sociability, enjoyment of other people", "assertiveness, taking charge", "positive emotion, enthusiasm",
    "energy, activity level", "worry, apprehension", "irritability, hostility", "sadness, low mood",
    "self-consciousness, insecurity", "emotional volatility", "warmth, kindness toward others", "trust in others",
    "cooperativeness, avoiding conflict", "modesty", "organisation, planning", "diligence, achievement striving",
    "self-discipline, following through", "carefulness, deliberation", "intellectual curiosity",
    "aesthetic sensitivity", "imagination, abstract thinking", "openness to unconventional ideas",
    "fear about health or safety", "anger at other people's conduct or at injustice",
    "concern for others' suffering, compassion", "personal distress, feeling upset oneself",
    "taking other people's perspective", "hope, optimism about the future", "focus on oneself rather than others",
    "emotional expressiveness", "analytical, complex reasoning in the writing"]
DOMAINS = {
    "essays_big5": ("a stream-of-consciousness essay written by a university student",
                    ["extraversion", "neuroticism", "agreeableness", "conscientiousness", "openness"], 1, 7),
    "covid19_real_world_worry_rw3d": ("a short text in which a UK resident described their feelings about the COVID-19 "
                                      "situation in April 2020", ["anger", "anxiety"], 1, 9),
    "empathic_reactions_buechel2018": ("a short message a person wrote after reading a news story about someone's "
                                       "misfortune", ["empathic_concern"], 1, 7),
}
SYSTEM = ("You are a psychological assessor. You will read one text written by one person and rate the writer, using "
          "only the evidence in the text.\n\nPart 1, features: rate how strongly the text shows each of these "
          "30 features of the writer, as an integer from 1 to 7 (1 = clearly the opposite or absent, 4 = not "
          "evident either way, 7 = very strongly shown):\n"
          + "\n".join(f"f{i + 1:02d}: {f}" for i, f in enumerate(FEATURES))
          + "\n\nPart 2, constructs: the user message says which constructs to rate and on what scale. Give your best "
          "estimate of the writer's standing as an integer on that scale.\n\nReturn only the JSON object.")
NAMES = {"empathic_concern": "empathic concern (sympathy, compassion and tenderness felt for the person in the story)",
         "anger": "how angry the writer felt", "anxiety": "how anxious the writer felt"}


def schema(constructs):
    props = {f"f{i + 1:02d}": {"type": "integer"} for i in range(len(FEATURES))}
    props.update({f"c_{c}": {"type": "integer"} for c in constructs})
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def body(domain, text):
    """The Responses API request body for one text. The same function serves full texts and half texts."""
    what, cons, lo, hi = DOMAINS[domain]
    lines = "\n".join(f"c_{c}: {NAMES.get(c, c + ' (Big Five trait level)')}" for c in cons)
    user = (f"The text below is {what}.\n\nConstructs to rate, each an integer from {lo} (lowest) to {hi} (highest):\n"
            f"{lines}\n\n<text>\n{text}\n</text>")
    return {"model": OAI_MODEL, "max_output_tokens": 4000, "reasoning": {"effort": "low"},
            "input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "text": {"format": {"type": "json_schema", "name": "ratings", "strict": True, "schema": schema(cons)}}}


def full_requests():
    return [(f"p{i:05d}", body(p["domain"], p["text"])) for i, p in enumerate(persons())]


def cost(usage):
    c = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return ((usage.get("input_tokens", 0) - c) * PRICE[0] + c * PRICE[1] + usage.get("output_tokens", 0) * PRICE[2]) / 1e6


def out_text(b):
    for item in b.get("output", []):
        if item.get("type") == "message":
            for c in item.get("content", []):
                if c.get("type") == "output_text":
                    return c.get("text", "")
    return ""


def probe_scope(client):
    """Side-effect-free check that the key can write Files and Batches, before anything is uploaded.
    Acting on ids that do not exist returns 404 when the scope is live and 401/403 when it is not."""
    import openai
    for what, call in (("Batch (write)", lambda: client.batches.cancel("batch_scope_probe_does_not_exist")),
                       ("Files (write)", lambda: client.files.delete("file-scope-probe-does-not-exist"))):
        try:
            call()
        except openai.NotFoundError:
            print(f"scope probe: {what} live", flush=True)
            continue
        except (openai.PermissionDeniedError, openai.AuthenticationError) as e:
            sys.exit(f"scope probe: the key is invalid or lacks {what} permission ({type(e).__name__}); nothing uploaded")
        except openai.BadRequestError:
            print(f"scope probe: {what} live (id rejected as invalid)", flush=True)
            continue
        sys.exit(f"scope probe: unexpected success on {what}; nothing uploaded")


def run_batches(reqs, tag, cap, chunk=OAI_CHUNK):
    """Submit (custom_id, body) pairs through the Batch API in chunks, one at a time; resumable from local state.
    Stops when the projected total passes `cap`. Batch files are deleted from OpenAI storage after download,
    also when a batch fails. Writes $BENCH_WORK/cache/<tag>_results.jsonl and returns token usage.
    Batch ids stay in the local cache only."""
    from openai import OpenAI
    client = OpenAI()
    probe_scope(client)
    state_f = CACHE / f"{tag}_batches.json"
    state = json.load(open(state_f)) if state_f.exists() else {}
    parts = [reqs[i:i + chunk] for i in range(0, len(reqs), chunk)]
    for k, ch in enumerate(parts):
        key = str(k)
        if state.get(key, {}).get("done"):
            continue
        if state.get(key, {}).get("files_deleted"):
            sys.exit(f"chunk {k + 1} failed on an earlier run; inspect {tag}_err_{k}.jsonl, then remove key "
                     f"'{key}' from {state_f} to resubmit it")
        if key not in state:
            f = CACHE / f"{tag}_in_{k}.jsonl"
            with open(f, "w", encoding="utf-8", newline="\n") as fh:
                for cid, b in ch:
                    fh.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": b},
                                        ensure_ascii=False) + "\n")
            fid = client.files.create(file=open(f, "rb"), purpose="batch").id
            bt = client.batches.create(input_file_id=fid, endpoint="/v1/responses", completion_window="24h")
            state[key] = {"batch": bt.id, "input_file": fid}
            write_json(state_f, state)
            print(f"chunk {k + 1}/{len(parts)} submitted", flush=True)
        while True:
            bt = client.batches.retrieve(state[key]["batch"])
            if bt.status in ("completed", "failed", "expired", "cancelled"):
                break
            rc = bt.request_counts
            print(f"{time.strftime('%H:%M:%S')} chunk {k + 1}: {bt.status}, {rc.completed}/{rc.total} done, "
                  f"{rc.failed} failed", flush=True)
            time.sleep(60)
        for fid, name in ((bt.output_file_id, "out"), (bt.error_file_id, "err")):
            if fid:
                (CACHE / f"{tag}_{name}_{k}.jsonl").write_bytes(client.files.content(fid).read())
                client.files.delete(fid)
        client.files.delete(state[key]["input_file"])
        print(f"chunk {k + 1}: batch files deleted from OpenAI storage", flush=True)
        if bt.status != "completed":
            state[key]["files_deleted"] = True
            write_json(state_f, state)
            sys.exit(f"chunk {k + 1} ended as {bt.status}: {bt.errors}")
        state[key]["done"] = True
        write_json(state_f, state)
        spent, ndone = 0.0, 0
        for j in range(k + 1):
            for l in open(CACHE / f"{tag}_out_{j}.jsonl", encoding="utf-8"):
                spent += cost(((json.loads(l).get("response") or {}).get("body") or {}).get("usage") or {})
                ndone += 1
        proj = spent * len(reqs) / max(ndone, 1)
        print(f"spent so far about USD {spent:.2f}; projected total USD {proj:.2f}", flush=True)
        if proj > cap and k + 1 < len(parts):
            sys.exit(f"projected cost USD {proj:.2f} exceeds the cap of USD {cap}; stopped after chunk {k + 1}")
    n, usage, usd = 0, {"input": 0, "cached": 0, "output": 0}, 0.0
    with open(CACHE / f"{tag}_results.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for k in range(len(parts)):
            f = CACHE / f"{tag}_out_{k}.jsonl"
            if not f.exists():
                continue
            for l in open(f, encoding="utf-8"):
                d = json.loads(l)
                resp = d.get("response") or {}
                b = resp.get("body") or {}
                ok = resp.get("status_code") == 200 and b.get("status") == "completed"
                out.write(json.dumps({"custom_id": d["custom_id"], "type": "succeeded" if ok else "errored",
                                      "stop_reason": b.get("status"), "text": out_text(b) if ok else ""}) + "\n")
                u = b.get("usage") or {}
                usage["input"] += u.get("input_tokens", 0)
                usage["output"] += u.get("output_tokens", 0)
                usage["cached"] += (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
                usd += cost(u)
                n += ok
    summary = {"model": OAI_MODEL, "requests": len(reqs), "succeeded": n, "usage_tokens": usage,
               "usd_at_batch_prices": round(usd, 2)}
    write_json(RESULTS / f"{tag}_batch_usage.json", summary)
    print(json.dumps(summary))
    return summary


def load_ratings(path, prefix="p"):
    """custom_id -> parsed JSON ratings, for succeeded and completed requests."""
    got = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if r["type"] == "succeeded" and r.get("stop_reason") in ("end_turn", "completed"):
            try:
                got[r["custom_id"]] = json.loads(r["text"])
            except json.JSONDecodeError:
                pass
    return got


def features(rating, cons, lo, hi):
    """Design row: 30 features (clipped to 1..7) followed by the direct construct ratings (clipped to the scale)."""
    return ([float(np.clip(rating[f"f{k + 1:02d}"], 1, 7)) for k in range(len(FEATURES))]
            + [float(np.clip(rating[f"c_{c}"], lo, hi)) for c in cons])


def fit(tag="sol"):
    import pandas as pd
    from sklearn.model_selection import KFold, cross_val_predict
    rng = np.random.default_rng(SEED)
    ps = persons()
    raw = load_ratings(CACHE / f"{tag}_results.jsonl")
    got = {int(k[1:]): v for k, v in raw.items()}
    rows, correct = [], {"direct": {}, "hybrid": {}}
    missing, test_pred, cv_pred = {}, [], []
    for dom, (_, cons, lo, hi) in DOMAINS.items():
        idx = [i for i, p in enumerate(ps) if p["domain"] == dom]
        missing[dom] = sum(i not in got for i in idx)
        ok = [i for i in idx if i in got]
        tr = [i for i in ok if ps[i]["split"] == "train"]
        te = [i for i in ok if ps[i]["split"] == "test"]
        Xtr = np.array([features(got[i], cons, lo, hi) for i in tr])
        Xte = np.array([features(got[i], cons, lo, hi) for i in te])
        for j, c in enumerate(cons):
            ytr = np.array([ps[i]["targets"][c] for i in tr], float)
            yte = np.array([ps[i]["targets"][c] for i in te], float)
            dtr, dte = Xtr[:, len(FEATURES) + j], Xte[:, len(FEATURES) + j]
            m = model().fit(Xtr, ytr)
            hte = m.predict(Xte)
            arms = [("direct", dte, dtr), ("hybrid", hte, None)]
            if dom != "essays_big5":
                # direct rating with a linear recalibration fitted on the training split: same r as direct,
                # so its MAE and slope isolate calibration from the value of the 30 features
                col = [len(FEATURES) + j]
                arms.append(("recal", model().fit(Xtr[:, col], ytr).predict(Xte[:, col]), None))
            for kind, pte, ptr in arms:
                r = float(np.corrcoef(pte, yte)[0, 1]) if pte.std() > 0 else float("nan")
                row = {"method": kind, "domain": dom, "construct": c, "n_train": len(tr), "n_test": len(te),
                       "r": round(r, 3), "r_ci95": fisher_ci(r, len(te))}
                corr = None
                if dom == "essays_big5":
                    p_hi = ytr.mean()
                    if kind == "hybrid":
                        ptr = cross_val_predict(model(), Xtr, ytr, cv=KFold(5, shuffle=True, random_state=SEED))
                    thr = float(np.quantile(ptr, 1 - p_hi))
                    corr = ((pte > thr).astype(int) == yte).astype(float)
                    correct[kind][c] = corr
                    row.update({"r_biserial_corrected": round(biserial(r, yte.mean()), 3),
                                "accuracy": round(float(corr.mean()), 3)})
                    allx = np.vstack([Xtr, Xte])
                    ally = np.concatenate([ytr, yte])
                    if kind == "hybrid":
                        cvp = cross_val_predict(model(), allx, ally, cv=KFold(10, shuffle=True, random_state=SEED))
                    else:
                        cvp = allx[:, len(FEATURES) + j]  # the raw rating; nothing is fitted
                    rcv = float(np.corrcoef(cvp, ally)[0, 1])
                    row.update({"cv10_all_r": round(rcv, 3), "cv10_all_r_biserial": round(biserial(rcv, ally.mean()), 3)})
                    cv_pred += [{"method": kind, "pid": ps[i]["pid"], "construct": c, "y": float(y), "pred": float(v)}
                                for i, y, v in zip(tr + te, ally, cvp)]
                else:
                    pm = (pte - (lo + hi) / 2) / ((hi - lo) / 2) if kind == "direct" else pte  # direct rating onto [-1, 1]
                    sl, ic = np.polyfit(pm, yte, 1)
                    row.update({"mae": round(float(np.mean(np.abs(pm - yte))), 3),
                                "sd_ratio": round(float(pm.std(ddof=1) / yte.std(ddof=1)), 3),
                                "calib_slope": round(float(sl), 3), "calib_intercept": round(float(ic), 3)})
                    ch = CHIRON.get((dom, c))
                    if ch:
                        row.update({"chiron_r": ch[0], "chiron_mae": ch[1], "gpt6sol_r": ch[2], "gpt6sol_mae": ch[3]})
                test_pred += [{"method": kind, "pid": ps[i]["pid"], "construct": c, "y": float(y), "pred": float(v),
                               "correct": None if corr is None else float(corr[k])}
                              for k, (i, y, v) in enumerate(zip(te, yte, pte))]
                rows.append(row)
                print(json.dumps(row), flush=True)
    df = pd.DataFrame(rows)
    summ = {"missing_or_failed": missing}
    for kind in ("direct", "hybrid"):
        e = df[(df.method == kind) & (df.domain == "essays_big5")]
        C = np.column_stack([correct[kind][t] for t in DOMAINS["essays_big5"][1]])
        boots = [C[rng.integers(0, len(C), len(C))].mean() for _ in range(5000)]
        summ[kind] = {"essays_mean_accuracy": round(float(C.mean()), 4),
                      "essays_mean_accuracy_ci95": [round(float(np.percentile(boots, q)), 4) for q in (2.5, 97.5)],
                      "essays_median_r_biserial_test": round(float(e.r_biserial_corrected.median()), 3),
                      "essays_median_r_biserial_cv10": round(float(e.cv10_all_r_biserial.median()), 3)}
    df.to_csv(RESULTS / f"{tag}_metrics.csv", index=False, lineterminator="\n")
    write_json(RESULTS / f"{tag}_metrics.json", {"summary": summ, "rows": rows})
    pd.DataFrame(test_pred).to_csv(PRED / f"{tag}_test.csv", index=False, lineterminator="\n")
    pd.DataFrame(cv_pred).to_csv(PRED / f"{tag}_essays_cv10.csv", index=False, lineterminator="\n")
    print(json.dumps(summ, indent=1))


def check_bodies(paths):
    """Confirm that body() reproduces, byte for byte after JSON parsing, the bodies of saved batch input files."""
    mine = dict(full_requests())
    n = bad = 0
    for path in paths:
        for l in open(path, encoding="utf-8"):
            d = json.loads(l)
            n += 1
            bad += d["body"] != mine[d["custom_id"]]
    print(f"{n} saved bodies compared, {bad} differ")
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "submit":
        run_batches(full_requests(), "sol", COST_CAP)
    elif cmd == "fit":
        fit(sys.argv[2] if len(sys.argv) > 2 else "sol")
    elif cmd == "check-bodies":
        sys.exit(1 if check_bodies(sys.argv[2:]) else 0)
