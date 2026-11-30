"""Appendix check: build rating packets of the fixed-sample half texts for Claude Opus 5.5 agents
(odd and even halves in different packets). Writes $BENCH_WORK/claudesplit/packets/ and manifest.json.
Agents write one JSONL ratings file per packet to $BENCH_WORK/claudesplit/ratings/."""
import json, sys, random
from common import persons, RESULTS, WORK
from frontier import DOMAINS, SYSTEM, NAMES
from split_frontier import halves
out = WORK / "claudesplit"; (out / "packets").mkdir(parents=True, exist_ok=True); (out / "ratings").mkdir(exist_ok=True)
ps = persons(); s = json.load(open(RESULTS / "split_sample.json"))["domains"]
rng = random.Random(20261130); manifest = []
for dom, v in s.items():
    what, cons, lo, hi = DOMAINS[dom]
    lines = "\n".join(f"c_{c}: {NAMES.get(c, c + ' (Big Five trait level)')}" for c in cons)
    for par, pi in (("o", 0), ("e", 1)):
        items = [(f"h{i:05d}{par}", halves(ps[i])[pi]) for i in v["person_index"]]
        rng.shuffle(items)
        n = len(items); parts = [items[:n // 2], items[n // 2:]]
        for k, part in enumerate(parts):
            name = f"{dom}_{par}{k}"
            keys = [f"f{j:02d}" for j in range(1, 31)] + [f"c_{c}" for c in cons]
            hdr = (f"# Rating packet {name}\n\n## Instructions (identical for every text)\n\nSYSTEM:\n{SYSTEM}\n\n"
                   f"USER (for every text below):\nThe text below is {what}.\n\nConstructs to rate, each an integer from {lo} (lowest) to {hi} (highest):\n{lines}\n\n"
                   f"## Output\nOne JSON object per text, one per line, with \"id\" plus exactly these integer keys: {', '.join(keys)}.\n"
                   f"f01-f30 in 1..7; c_* in {lo}..{hi}.\n\n## Texts ({len(part)})\n\n")
            body = "".join(f"<text id=\"{cid}\">\n{t}\n</text>\n\n" for cid, t in part)
            (out / "packets" / f"{name}.md").write_text(hdr + body, encoding="utf-8", newline="\n")
            manifest.append({"packet": name, "domain": dom, "parity": par, "n": len(part), "ids": [c for c, _ in part], "keys": keys, "lo": lo, "hi": hi, "chars": len(body)})
json.dump(manifest, open(out / "manifest.json", "w"), indent=1)
for m in manifest: print(m["packet"], m["n"], m["chars"])
print(out)
