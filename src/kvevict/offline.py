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


def attention_recall(d, score, budget, skip=4):
    """For documents without planted facts (real text): share of the future attention
    (the label) that lands on the top `budget` of tokens, averaged over documents.
    The first `skip` tokens (attention sinks, which soak up much of the attention and
    which every policy keeps) are left out of both sides."""
    out = []
    for doc in np.unique(d["doc"]):
        m = np.where(d["doc"] == doc)[0]
        s, lab = score[m][skip:], d["label_max"][m][skip:]
        k = max(1, int(budget * len(m)) - skip)
        kept = np.argsort(-s, kind="stable")[:k]
        out.append(lab[kept].sum() / max(lab.sum(), 1e-9))
    return float(np.mean(out))


def pool_by_doc(score, doc, kernel):
    """Max of each token's score and its neighbors' (+-kernel//2), within each document.

    Keeps whole phrases together, e.g. every digit of a number."""
    if kernel <= 1:
        return score
    out = np.empty_like(score)
    for d in np.unique(doc):
        m = np.where(doc == d)[0]
        s = np.pad(score[m], kernel // 2, constant_values=-np.inf)
        out[m] = np.lib.stride_tricks.sliding_window_view(s, kernel).max(axis=1)
    return out
