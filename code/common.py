# -*- coding: utf-8 -*-
"""Shared paths, constants and helpers for the benchmark scripts.

Working files (prepared persons, chunk embeddings, model outputs, per-person predictions) are written under the
folder named by the environment variable BENCH_WORK (default: ./work in this repository). They are derived from
the source datasets and must not be redistributed. Aggregate results go to ./results.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("BENCH_WORK", REPO / "work"))
DATA, CACHE, PRED = WORK / "data", WORK / "cache", WORK / "predictions"
RESULTS = REPO / "results"
for _d in (DATA, CACHE, PRED, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 20261128
ALPHAS = np.logspace(-1, 6, 36)
TRAITS = ["extraversion", "neuroticism", "agreeableness", "conscientiousness", "openness"]
DOMAINS = ["essays_big5", "covid19_real_world_worry_rw3d", "empathic_reactions_buechel2018"]

# Published Chiron figures (Ye et al., 2026, arXiv:2611.24830v1). Table 7, p. 42: Pearson r and MAE on targets scaled
# to [-1, 1], for Chiron and GPT-6 Sol. Table 12, p. 48: Essays Big Five mean accuracy over 123 test essays.
CHIRON = {("covid19_real_world_worry_rw3d", "anger"): (0.4557, 0.4094, 0.3991, 0.4994),
          ("covid19_real_world_worry_rw3d", "anxiety"): (0.6386, 0.3243, 0.6367, 0.3270),
          ("empathic_reactions_buechel2018", "empathic_concern"): (0.4728, 0.4296, 0.3321, 0.5916)}
CHIRON_ESSAYS_ACC, CHIRON_ESSAYS_SEM, GPT_ESSAYS_ACC = 0.6325, 0.0224, 0.5902


def persons():
    return [json.loads(l) for l in open(DATA / "persons.jsonl", encoding="utf-8")]


def model():
    """Standardise, then ridge with alpha chosen by 5-fold CV inside whatever data it is fitted on."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=KFold(5, shuffle=True, random_state=SEED)))


def fisher_ci(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return [round(math.tanh(z - 1.96 * se), 3), round(math.tanh(z + 1.96 * se), 3)]


def biserial(rpb, p):
    """Point-biserial r against a median-split label, corrected to the r with the underlying normal trait."""
    return rpb * math.sqrt(p * (1 - p)) / stats.norm.pdf(stats.norm.ppf(p))


def write_json(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=2) + "\n")
