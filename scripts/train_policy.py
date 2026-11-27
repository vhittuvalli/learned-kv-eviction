"""Train the learned eviction scorer on Stage 4 telemetry.

1. Split the TRAIN documents into fit (80%) / validation (20%).
2. For every combination of target (log / rank / top), model size,
   context (neighbor tokens' features as input) and neighbor pooling, train on fit and measure fact survival on validation.
3. Retrain the best combination on all train documents.
4. Report fact survival on the HELDOUT templates (wording never seen in
   training) next to the oracle and the baseline scores. Heldout is only
   looked at here, never used for choosing.

Saves checkpoints/<model>/scorer.pt and results/learned/<model>/train_report.json.
With --lite, the scorer is trained without attention features (so the policy
needs no attention tracking) and saved as scorer_lite.pt / train_report_lite.json.

--data picks the training documents:
    facts      generated fact documents (default)
    longbench  real LongBench documents outside the test set (collect_longbench_telemetry.py)
    both       both together
Real documents have no planted facts, so on them validation uses attention
recall (offline.attention_recall); with both, the two scores are averaged.
Non-default data adds a suffix: scorer_lite_both.pt etc.

Usage: .venv/bin/python scripts/train_policy.py [--lite] [--data both]
"""
import argparse
import itertools
import json
import time

import numpy as np

from kvevict import learned
from kvevict.features import ATTENTION_FEATURES
from kvevict.offline import (DEFAULT_MODEL, ROOT, attention_recall, fact_survival, load_split, pool_by_doc,
                             select_docs, telemetry_dir)

BUDGETS = [0.1, 0.25]
TARGETS = learned.TARGETS
SIZES = [(64, 0), (64, 2)]          # (hidden, depth): depth 0 = linear model
CONTEXTS = [0, 4]                   # tokens on each side the scorer sees as input
POOLS = [1, 7]
OUT = ROOT / "results" / "learned" / DEFAULT_MODEL


def survival(d, score):
    return {b: fact_survival(d, score, b) for b in BUDGETS}


def has_facts(d):
    return bool((d["answer_of"] >= 0).any())


def validation_score(d, score):
    """Fact survival on fact documents, attention recall on real ones; averaged if both."""
    arrays = {k: v for k, v in d.items() if k != "real_docs"}
    is_real = np.isin(d["doc"], d["real_docs"])
    out = {}
    for b in BUDGETS:
        parts = []
        if (~is_real).any():
            parts.append(fact_survival(select_docs(arrays, np.unique(d["doc"][~is_real])), score[~is_real], b))
        if is_real.any():
            parts.append(attention_recall(select_docs(arrays, d["real_docs"]), score[is_real], b))
        out[b] = float(np.mean(parts))
    return out


def load_training(data):
    """Training arrays for --data; real-document ids are listed in "real_docs"."""
    parts = {"facts": ["train"], "longbench": ["longbench_train"], "both": ["train", "longbench_train"]}[data]
    arrays, names, offset, real = [], None, 0, []
    for split in parts:
        d, names = load_split(split)
        d = dict(d)
        d["doc"] = d["doc"] + offset
        if split == "longbench_train":
            real += list(np.unique(d["doc"]))
        offset = d["doc"].max() + 1
        arrays.append(d)
    keys = ["X", "label_max", "answer_of", "doc"]
    out = {k: np.concatenate([a[k] for a in arrays]) for k in keys}
    out["real_docs"] = np.array(real, dtype=out["doc"].dtype)
    return out, names


def fmt(s):
    return "  ".join(f"{s[b]:>6.0%}" for b in BUDGETS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lite", action="store_true", help="train without attention features")
    p.add_argument("--data", default="facts", choices=["facts", "longbench", "both"])
    args = p.parse_args()
    suffix = ("_lite" if args.lite else "") + ("" if args.data == "facts" else f"_{args.data}")
    ckpt_path = ROOT / "checkpoints" / DEFAULT_MODEL / f"scorer{suffix}.pt"

    train, names = load_training(args.data)
    columns = [i for i, n in enumerate(names) if not (args.lite and n in ATTENTION_FEATURES)]
    print(f"features: {len(columns)} of {len(names)}" + (" (no attention)" if args.lite else ""))
    held, _ = load_split("heldout")
    rng = np.random.default_rng(0)
    docs = rng.permutation(np.unique(train["doc"]))
    n_val = len(docs) // 5
    real = train.pop("real_docs")
    val, fit = select_docs(train, docs[:n_val]), select_docs(train, docs[n_val:])
    val["real_docs"] = np.intersect1d(real, docs[:n_val])
    print(f"fit {len(fit['doc'])} tokens / {len(docs) - n_val} docs, val {len(val['doc'])} tokens / {n_val} docs\n")

    print(f"  {'target':6s} {'hidden':>6s} {'depth':>5s} {'context':>7s} {'pool':>4s}   val@10%  val@25%")
    rows = []
    for target, (hidden, depth), context in itertools.product(TARGETS, SIZES, CONTEXTS):
        t = time.time()
        model = learned.train(fit["X"], fit["label_max"], fit["doc"], target, hidden, depth, columns=columns,
                              context=context)
        raw = learned.predict(model, val["X"], val["doc"])
        for pool in POOLS:
            s = validation_score(val, pool_by_doc(raw, val["doc"], pool))
            rows.append({"target": target, "hidden": hidden, "depth": depth, "context": context, "pool": pool,
                         "val": s, "seconds": time.time() - t})
            print(f"  {target:6s} {hidden:>6d} {depth:>5d} {context:>7d} {pool:>4d}   {fmt(s)}")

    best = max(rows, key=lambda r: np.mean(list(r["val"].values())))
    print(f"\nbest on validation: target={best['target']} depth={best['depth']} context={best['context']} "
          f"pool={best['pool']}")

    model = learned.train(train["X"], train["label_max"], train["doc"], best["target"], best["hidden"], best["depth"],
                          columns=columns, context=best["context"])
    model_name = json.loads((telemetry_dir() / "train.json").read_text())["model"]
    learned.save(model, ckpt_path, pool=best["pool"], feature_names=names, model_name=model_name)

    i = {n: k for k, n in enumerate(names)}
    rand = np.random.default_rng(1).random(len(held["doc"]))
    compare = {
        "oracle (uses the future)": held["label_max"],
        "learned" + suffix: pool_by_doc(learned.predict(model, held["X"], held["doc"]), held["doc"], best["pool"]),
        "best single feature (is_digit)": held["X"][:, i["is_digit"]] + 1e-3 * rand,
        "snapkv votes (pooled)": held["X"][:, i["recent_votes_pooled"]],
        "h2o total attention": held["X"][:, i["log_attn_total"]],
        "random": rand,
    }
    print(f"\nHELDOUT templates: facts that survive compression\n  {'score':32s} keep10%  keep25%")
    report = {}
    for name, score in compare.items():
        report[name] = survival(held, score)
        print(f"  {name:32s} {fmt(report[name])}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"train_report{suffix}.json").write_text(json.dumps(
        {"search": rows, "best": best, "heldout": report}, indent=1))
    print(f"\nsaved {ckpt_path.relative_to(ROOT)} and {(OUT / f'train_report{suffix}.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
