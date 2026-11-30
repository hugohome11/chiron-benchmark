# -*- coding: utf-8 -*-
"""Embed every chunk once with intfloat/multilingual-e5-large (1024-d), on CPU through fastembed (ONNX).

Usage: python embed.py
Writes $BENCH_WORK/cache/e5l_chunks.npy (float16, one row per chunk, in persons.jsonl order).
"""
import json
import time

import numpy as np
from fastembed import TextEmbedding

from common import CACHE, DATA

NAME, PREFIX = "intfloat/multilingual-e5-large", "query: "
chunks = [c for line in open(DATA / "persons.jsonl", encoding="utf-8") for c in json.loads(line)["chunks"]]
model = TextEmbedding(NAME, cache_dir=str(CACHE / "models"))
t0 = time.time()
emb = np.array(list(model.embed([PREFIX + c for c in chunks], batch_size=32)), dtype=np.float32)
print(f"e5l: {len(chunks)} chunks, dim {emb.shape[1]}, {time.time() - t0:.0f}s", flush=True)
np.save(CACHE / "e5l_chunks.npy", emb.astype(np.float16))
