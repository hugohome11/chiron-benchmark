"""Build the person-level datasets from a local copy of the Chiron data release.

Usage: python prep.py PATH_TO_CHIRON_DATA_RELEASE
PATH is the folder downloaded with `hf download chiron-group/chiron-data --repo-type dataset --local-dir chiron-data`.
Writes $BENCH_WORK/data/persons.jsonl (one row per person: domain, split, text, chunks, targets) and
results/inventory.json. The source files are read, never modified. Do not redistribute the output.
"""
import json
import re
import sys
from pathlib import Path

from common import DATA, RESULTS

ROOT = Path(sys.argv[1]) / "data"
OUT = DATA

CHUNK_WORDS = 40  # target words per chunk; chunks break at sentence ends
TRAITS = ["Extraversion", "Neuroticism", "Agreeableness", "Conscientiousness", "Openness"]


def records(user_msg: str) -> list[str]:
    body = user_msg.split("<person_records>", 1)[1].split("</person_records>", 1)[0].strip()
    return body


def chunk(text: str) -> list[str]:
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    sents = [s.strip() for s in sents if s.strip()]
    chunks, cur, n = [], [], 0
    for s in sents:
        w = len(s.split())
        # very long run-on sentences are cut by words
        while w > 2 * CHUNK_WORDS:
            words = s.split()
            if cur:
                chunks.append(" ".join(cur)); cur, n = [], 0
            chunks.append(" ".join(words[:CHUNK_WORDS]))
            s = " ".join(words[CHUNK_WORDS:]); w = len(s.split())
        cur.append(s); n += w
        if n >= CHUNK_WORDS:
            chunks.append(" ".join(cur)); cur, n = [], 0
    if cur:
        if chunks and n < CHUNK_WORDS / 3:
            chunks[-1] += " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def essay_text(user_msg: str) -> str:
    body = records(user_msg)
    for marker in ("written by this person:\n\n", "written by this person.\n"):
        if marker in body:
            body = body.split(marker, 1)[1]
    return body.lstrip("- ").strip()


def parse_big5(answer: str) -> dict:
    out = {}
    for t in TRAITS:
        m = re.search(r"(high|low)\s+" + t, answer, re.I)
        out[t.lower()] = 1 if m.group(1).lower() == "high" else 0
    return out


def main():
    persons = []
    # Essays: texts for all 2,467 essays; labels from the train SFT (2,221) and the 123 test items
    texts = {}
    for line in open(ROOT / "eval/measurement_construct_relationships/essays.jsonl", encoding="utf-8"):
        d = json.loads(line)
        texts[d["sample_id"].split(":")[1]] = essay_text(d["messages"][1]["content"])
    # sample_id numbers are per-file row indices, not essay ids: join on normalised text
    def norm(t):
        return re.sub(r"\s+", " ", t.lstrip("- ")).strip()
    by_text = {norm(t): eid for eid, t in texts.items()}
    if len(by_text) != len(texts):
        raise SystemExit("duplicate essay texts in essays.jsonl")
    labels = {}
    def add(split, msg, lab):
        key = norm(essay_text(msg))
        if key not in by_text:
            raise SystemExit(f"{split} essay not found in essays.jsonl: {key[:80]}")
        eid = by_text[key]
        if eid in labels and (labels[eid][0] != split or labels[eid][1] != lab):
            raise SystemExit(f"essay {eid}: conflicting split or labels")
        labels[eid] = (split, lab)
    for line in open(ROOT / "sft/prediction/essays_big5/train.jsonl", encoding="utf-8"):
        d = json.loads(line)
        add("train", d["messages"][1]["content"], parse_big5(d["messages"][2]["content"]))
    for line in open(ROOT / "eval/prediction.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d.get("domain") == "essays_big5":
            user = next(m["content"] for m in d["messages"] if m["role"] == "user")
            add("test", user, parse_big5(d["ground_truths"][0]))
    for eid, (split, lab) in sorted(labels.items(), key=lambda kv: int(kv[0])):
        t = texts[eid]
        persons.append({"pid": f"essays:{eid}", "domain": "essays_big5", "split": split, "text": t,
                        "chunks": chunk(t), "targets": lab})
    # Human-gold domains: Chiron's exact split (SFT train vs eval test), targets already on [-1, 1]
    for dom in ["covid19_real_world_worry_rw3d", "empathic_reactions_buechel2018"]:
        srcs = [("train", ROOT / f"sft/measurement/human_gold/{dom}/train.jsonl"),
                ("test", ROOT / "eval/measurement.jsonl")]
        for split, path in srcs:
            for line in open(path, encoding="utf-8"):
                d = json.loads(line)
                if d["domain"] != dom:
                    continue
                body = records(d["messages"][1]["content"])
                parts = [p.strip() for p in re.split(r"(?m)^- ", body) if p.strip()]
                text = "\n".join(parts)
                tg = {t["construct"].lower().replace(" ", "_"): t["score"] for t in d["measurement"]["targets"]}
                persons.append({"pid": f"{dom}:{split}:{d['sample_id']}", "domain": dom, "split": split,
                                "text": text, "chunks": [c for p in parts for c in chunk(p)], "targets": tg})

    with open(OUT / "persons.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for p in persons:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Inventory and leakage probe: identical texts across train and test within a domain
    inv = {}
    for dom in sorted({p["domain"] for p in persons}):
        ps = [p for p in persons if p["domain"] == dom]
        tr = {p["text"] for p in ps if p["split"] == "train"}
        te = [p for p in ps if p["split"] == "test"]
        nch = sorted(len(p["chunks"]) for p in ps)
        words = sorted(len(p["text"].split()) for p in ps)
        inv[dom] = {
            "n_train": sum(p["split"] == "train" for p in ps), "n_test": len(te),
            "test_texts_identical_to_a_train_text": sum(p["text"] in tr for p in te),
            "median_words": words[len(words) // 2], "median_chunks": nch[len(nch) // 2],
            "share_with_2plus_chunks": round(sum(n >= 2 for n in nch) / len(nch), 3),
            "targets": sorted({k for p in ps for k in p["targets"]}),
        }
    with open(RESULTS / "inventory.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(inv, indent=2) + "\n")
    print(json.dumps(inv, indent=2))


if __name__ == "__main__":
    main()
