"""Offline evaluation on saved telemetry (no model needed, runs in seconds).

FACT SURVIVAL: for each document, keep only the top `budget` fraction of
tokens ranked by some score, and count a hidden fact as surviving only if ALL
of its answer tokens were kept (lose one digit of a number and the fact is lost).
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "Qwen2.5-0.5B-Instruct"


def telemetry_dir(model=DEFAULT_MODEL):
    return ROOT / "data" / "telemetry" / model


def load_split(split, model=DEFAULT_MODEL):
    """Returns (arrays dict, feature names) for one telemetry split."""
    d = telemetry_dir(model)
    arrays = dict(np.load(d / f"{split}.npz"))
    names = json.loads((d / f"{split}.json").read_text())["feature_names"]
    return arrays, names


def select_docs(d, docs):
    """Subset of a telemetry dict containing only the given document ids."""
    m = np.isin(d["doc"], docs)
    return {k: v[m] for k, v in d.items()}


def fact_survival(d, score, budget):
    """Share of facts whose answer tokens all land in the top `budget` of their document."""
    survived, total = 0, 0
    for doc in np.unique(d["doc"]):
        m = d["doc"] == doc
        s, ans = score[m], d["answer_of"][m]
        k = max(1, int(budget * m.sum()))
        kept = np.zeros(m.sum(), bool)
        kept[np.argsort(-s, kind="stable")[:k]] = True
        for j in np.unique(ans[ans >= 0]):
            survived += kept[ans == j].all()
            total += 1
    return survived / total
