"""Agent route for the split-text reliability of gpt-6.2-sol (the route used for the reported Table 6).

The half texts of the fixed sample (results/split_sample.json) were rated by gpt-6.2-sol agents in Codex at low
reasoning effort, not through the API: separate agents for odd and even halves, several texts per context, the
same rating instructions as frontier.body() and a compact digit output format.

Usage:
  python split_agents.py prepare   # writes rating packets to $BENCH_WORK/sol_agents_split/packets/
  (agents write one ratings file per packet block to $BENCH_WORK/sol_agents_split/ratings/<packet>/<block>.txt)
  python split_agents.py check     # validates the ratings
  python split_agents.py analyse   # results/split_reliability.json/.csv and results/sol_agents_split_usage.json
The API route for the same design is split_frontier.py.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

import pandas as pd

from common import RESULTS, WORK, persons, write_json

RUN = WORK / "sol_agents_split"
from frontier import DOMAINS, FEATURES, SYSTEM, body, load_ratings
import split_frontier


TAG = "sol_agents_split"
MODEL = "gpt-6.2-sol"
SAMPLE = RESULTS / "split_sample.json"
MANIFEST = RUN / "manifest.json"
GROUPS = {
    "essays_big5": ("essays", 2, 8),
    "covid19_real_world_worry_rw3d": ("worry", 3, 14),
    "empathic_reactions_buechel2018": ("empathy", 3, 18),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new_or_identical(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def ratings_keys(domain):
    constructs = DOMAINS[domain][1]
    return [f"f{i + 1:02d}" for i in range(len(FEATURES))] + [f"c_{c}" for c in constructs]


def prepare():
    sample = json.loads(SAMPLE.read_bytes())
    people = persons()
    rng = random.Random(sample["seed"])
    manifest = {"fixed_sample_sha256": sha256(SAMPLE), "packets": {}}
    counts = Counter()
    for domain, (name, packets_per_half, block_size) in GROUPS.items():
        indices = sample["domains"][domain]["person_index"]
        assert len(set(indices)) == len(indices)
        assert all(
            people[i]["domain"] == domain and people[i]["split"] == "test"
            and len(people[i]["chunks"]) >= 2
            for i in indices
        )
        context = body(domain, "")["input"][1]["content"].split("<text>", 1)[0]
        rubric = SYSTEM.removesuffix("Return only the JSON object.") + context
        for half_index, half_name in enumerate(("o", "e")):
            shuffled = list(indices)
            rng.shuffle(shuffled)
            for index in range(packets_per_half):
                packet_name = f"{name}_{half_index + 1}{index + 1}"
                packet = RUN / "packets" / packet_name
                assigned = shuffled[index::packets_per_half]
                groups = []
                for offset in range(0, len(assigned), block_size):
                    records = []
                    mapping = {}
                    for position, person_index in enumerate(assigned[offset:offset + block_size], offset + 1):
                        label = f"r{position:03d}"
                        text = split_frontier.halves(people[person_index])[half_index]
                        if not text.strip():
                            raise ValueError(f"Empty text in {packet_name}/{label}")
                        records.append({"id": label, "text": text})
                        mapping[label] = f"h{person_index:05d}{half_name}"
                    block = f"{len(groups) + 1:02d}"
                    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
                    save_new_or_identical(packet / f"{block}.jsonl", data.encode("utf-8"))
                    groups.append({"block": block, "labels": mapping})
                keys = ratings_keys(domain)
                instructions = (
                    rubric
                    + "\nOutput one line per entry: its ID, one space, and one digit per rating, with no separators.\n"
                    + "Digit order: " + ", ".join(keys) + ".\n"
                    + f"Use only the evidence within each entry. This packet has {len(groups)} numbered input "
                    + f"files and {len(assigned)} entries.\n"
                )
                save_new_or_identical(packet / "rubric.txt", instructions.encode("utf-8"))
                manifest["packets"][packet_name] = {"domain": domain, "group": half_name, "blocks": groups}
                counts[domain] += len(assigned)
    ids = [
        actual_id
        for packet in manifest["packets"].values()
        for block in packet["blocks"]
        for actual_id in block["labels"].values()
    ]
    if set(ids) != {key for key, _ in split_frontier.requests()} or len(set(ids)) != len(ids):
        raise ValueError("Packet assignments do not match the complete fixed-sample request set.")
    save_new_or_identical(MANIFEST, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({"packets": len(manifest["packets"]), "texts_by_domain": counts, "texts": len(ids)}))


def collect():
    manifest = json.loads(MANIFEST.read_bytes())
    if sha256(SAMPLE) != manifest["fixed_sample_sha256"]:
        raise ValueError("Fixed sample changed since the packets were created.")
    rated = {}
    issues = []
    progress = {}
    for name, packet in manifest["packets"].items():
        keys = ratings_keys(packet["domain"])
        _, _, low, high = DOMAINS[packet["domain"]]
        valid = 0
        expected = 0
        for block in packet["blocks"]:
            expected += len(block["labels"])
            file = RUN / "ratings" / name / f"{block['block']}.txt"
            if not file.exists():
                issues.append(f"{name}/{block['block']}: file missing")
                continue
            labels = {}
            for line in file.read_text(encoding="utf-8-sig").splitlines():
                parts = line.split()
                if len(parts) != 2 or parts[0] not in block["labels"]:
                    issues.append(f"{name}/{block['block']}: invalid line or unassigned label")
                    continue
                label, digits = parts
                if label in labels:
                    issues.append(f"{name}/{block['block']}/{label}: duplicate")
                    continue
                if len(digits) != len(keys) or not digits.isascii() or not digits.isdigit():
                    issues.append(f"{name}/{block['block']}/{label}: wrong rating format")
                    continue
                values = list(map(int, digits))
                if any(not 1 <= v <= 7 for v in values[:len(FEATURES)]) or any(
                    not low <= v <= high for v in values[len(FEATURES):]
                ):
                    issues.append(f"{name}/{block['block']}/{label}: out-of-range rating")
                    continue
                labels[label] = dict(zip(keys, values))
            missing = sorted(block["labels"].keys() - labels.keys())
            if missing:
                issues.append(f"{name}/{block['block']}: missing labels {', '.join(missing)}")
            for label, ratings in labels.items():
                rated[block["labels"][label]] = ratings
            valid += len(labels)
        progress[name] = [valid, expected]
    return manifest, rated, issues, progress


def analyse(manifest, rated):
    requested = {key for key, _ in split_frontier.requests()}
    if rated.keys() != requested:
        raise ValueError("Every requested half must have a valid rating before analysis.")
    full_path = split_frontier.CACHE / "sol_results.jsonl"
    full = load_ratings(full_path)
    if {f"p{key[1:-1]}" for key in rated} - full.keys():
        raise ValueError("Full-text comparison scores are missing on the fixed sample.")

    scratch_results = RUN / "results"
    scratch_results.mkdir(exist_ok=True)
    save_new_or_identical(scratch_results / SAMPLE.name, SAMPLE.read_bytes())
    records = [
        {"custom_id": key, "type": "succeeded", "stop_reason": "end_turn", "text": json.dumps(values)}
        for key, values in sorted(rated.items())
    ]
    cache_file = split_frontier.CACHE / f"{TAG}_results.jsonl"
    save_new_or_identical(cache_file, "".join(json.dumps(r) + "\n" for r in records).encode("utf-8"))
    split_frontier.TAG = TAG
    split_frontier.RESULTS = scratch_results
    split_frontier.analyse()

    results_json = scratch_results / "split_reliability.json"
    results_csv = scratch_results / "split_reliability.csv"
    results = json.loads(results_json.read_bytes())
    frame = pd.read_csv(results_csv)
    sample = json.loads(SAMPLE.read_bytes())["domains"]
    required_rows = {(domain, construct) for domain, values in DOMAINS.items() for construct in values[1]}
    if len(frame) != 8 or len(results["rows"]) != 8 or {
        (row["domain"], row["construct"]) for row in results["rows"]
    } != required_rows:
        raise ValueError("Expected eight distinct domain-construct result rows.")
    if set(zip(frame.domain, frame.construct)) != required_rows:
        raise ValueError("CSV domain-construct rows disagree with JSON.")
    for row in results["rows"]:
        target = sample[row["domain"]]["sampled"]
        if any(row[key] != target for key in ("n_persons", "e5l_n", "oai3l_n")):
            raise ValueError(f"Sample size mismatch for {row['construct']}: {target} expected.")
    for name, value in results["median_over_constructs"].items():
        if not math.isfinite(value) or round(float(frame[name].median()), 3) != value:
            raise ValueError(f"JSON and CSV median disagreement for {name}.")
        if not all(math.isfinite(row[name]) for row in results["rows"]):
            raise ValueError(f"Nonfinite split-half coefficient for {name}.")

    run = {
        "reader": "GPT-6.2 Sol Codex subagents",
        "model": MODEL,
        "reasoning_effort": "low",
        "route": "Codex subagents",
        "api_requests": 0,
        "api_cost_usd": 0,
        "texts_requested": len(requested),
        "texts_rated": len(rated),
        "missing_or_invalid_ratings": 0,
        "rating_packets": len(manifest["packets"]),
        "fixed_sample_sha256": manifest["fixed_sample_sha256"],
        "full_text_ratings_sha256": sha256(full_path),
        "method": (
            "Odd and even text halves rated by disjoint Codex agents. Each agent rated multiple halves "
            "from different people in one context. The hybrid readout uses the existing full-text "
            "API ratings on the training split."
        ),
    }
    results["run"] = run
    out_csv = RESULTS / "split_reliability.csv"
    out_json = RESULTS / "split_reliability.json"
    out_run = RESULTS / "sol_agents_split_usage.json"
    payloads = (
        (out_csv, results_csv.read_bytes()),
        (out_json, (json.dumps(results, indent=2) + "\n").encode("utf-8")),
        (out_run, (json.dumps(run, indent=2) + "\n").encode("utf-8")),
    )
    for path, data in payloads:
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Another run already wrote {path}; outputs remain in {scratch_results}.")
    for path, data in payloads:
        save_new_or_identical(path, data)
        print(f"Verified {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check", "analyse"))
    command = parser.parse_args().command
    if command == "prepare":
        prepare()
        return
    manifest, rated, issues, progress = collect()
    print(json.dumps({"rated": len(rated), "packets": progress, "issues": issues}, indent=2))
    if issues:
        sys.exit(1)
    if command == "analyse":
        analyse(manifest, rated)


if __name__ == "__main__":
    main()
