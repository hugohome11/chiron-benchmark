# -*- coding: utf-8 -*-
"""Embed every chunk with OpenAI text-embedding-3-large (3072-d); writes $BENCH_WORK/cache/oai3l_chunks.npy.

Usage: python embed_openai.py   (needs OPENAI_API_KEY in the environment)
Resumable: finished batches are kept in $BENCH_WORK/cache/oai3l_parts/. Then: python fit.py oai3l
"""
import json
import os
import sys
import time

import numpy as np
from openai import OpenAI

from common import CACHE, DATA

MODEL, BATCH = "text-embedding-3-large", 512
parts = CACHE / "oai3l_parts"
parts.mkdir(parents=True, exist_ok=True)
if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("OPENAI_API_KEY is not set")
client = OpenAI()
chunks = [c for l in open(DATA / "persons.jsonl", encoding="utf-8") for c in json.loads(l)["chunks"]]
nb = (len(chunks) + BATCH - 1) // BATCH
tokens = 0
for b in range(nb):
    f = parts / f"{b:05d}.npy"
    if f.exists():
        continue
    for attempt in range(6):
        try:
            r = client.embeddings.create(model=MODEL, input=chunks[b * BATCH:(b + 1) * BATCH])
            break
        except Exception as e:  # rate limit or transient error
            print(f"batch {b}: {type(e).__name__}, retry {attempt + 1}", flush=True)
            time.sleep(5 * 2 ** attempt)
    else:
        sys.exit(f"batch {b} failed")
    tokens += r.usage.total_tokens
    np.save(f, np.array([d.embedding for d in r.data], dtype=np.float16))
    print(f"batch {b + 1}/{nb}, tokens this run {tokens}", flush=True)
E = np.concatenate([np.load(parts / f"{b:05d}.npy") for b in range(nb)])
assert len(E) == len(chunks)
np.save(CACHE / "oai3l_chunks.npy", E)
print(f"oai3l: {len(E)} chunks, dim {E.shape[1]}, tokens this run {tokens}")
