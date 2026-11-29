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
    qfirst     question_first telemetry (collect_qfirst_telemetry.py): fact + real
               documents, features computed after the question was read
    qfirst_more  qfirst + QMSum and NarrativeQA documents (Stage 14: more real data)
Non-default data adds a suffix: scorer_lite_both.pt etc.

--votes keeps the two SnapKV-style vote features (attention from the newest 32
queries; with qfirst data, the question) in a --lite scorer: the policy then
needs only the cheap recent-only tracking. Saved with a "_votes" suffix.
Documents are split into fit/validation by `group` when the data has one
(several questions about one document stay together).

Usage: .venv/bin/python scripts/train_policy.py [--lite] [--votes] [--data both] [--budgets 0.05 0.1]
"""
import argparse
import itertools
import json
import time

import numpy as np

from kvevict import learned
from kvevict.features import ATTENTION_FEATURES, VOTE_FEATURES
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
    parts = {"facts": ["train"], "longbench": ["longbench_train"], "both": ["train", "longbench_train"],
             "qfirst": ["qfirst_facts_train", "qfirst_longbench_train"],
             "qfirst_more": ["qfirst_facts_train", "qfirst_longbench_train", "qfirst_extra_longbench_train"]}[data]
    arrays, names, offset, group_offset, real = [], None, 0, 0, []
    for split in parts:
        d, names = load_split(split)
        d = dict(d)
        d.setdefault("group", d["doc"])
        d["doc"] = d["doc"] + offset
        d["group"] = d["group"] + group_offset
        if split.endswith("longbench_train"):
            real += list(np.unique(d["doc"]))
        offset, group_offset = d["doc"].max() + 1, d["group"].max() + 1
        arrays.append(d)
    keys = ["X", "label_max", "answer_of", "doc", "group"]
    out = {k: np.concatenate([a[k] for a in arrays]) for k in keys}
    out["real_docs"] = np.array(real, dtype=out["doc"].dtype)
    return out, names


HELDOUT = {"qfirst": "qfirst_facts_heldout", "qfirst_more": "qfirst_facts_heldout"}      # default: "heldout"


def fmt(s):
    return "  ".join(f"{s[b]:>6.0%}" for b in BUDGETS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lite", action="store_true", help="train without attention features")
    p.add_argument("--data", default="facts", choices=["facts", "longbench", "both", "qfirst", "qfirst_more"])
    p.add_argument("--votes", action="store_true", help="with --lite: keep the SnapKV-style vote features")
    p.add_argument("--budgets", type=float, nargs="+", default=BUDGETS, help="budgets used for model selection")
    args = p.parse_args()
    BUDGETS[:] = args.budgets
    suffix = (("_lite" if args.lite else "") + ("_votes" if args.lite and args.votes else "")
              + ("" if args.data == "facts" else f"_{args.data}"))
    ckpt_path = ROOT / "checkpoints" / DEFAULT_MODEL / f"scorer{suffix}.pt"

    train, names = load_training(args.data)
    dropped = [n for n in ATTENTION_FEATURES if not (args.votes and n in VOTE_FEATURES)] if args.lite else []
    columns = [i for i, n in enumerate(names) if n not in dropped]
    print(f"features: {len(columns)} of {len(names)}" + (f" (without {', '.join(dropped)})" if dropped else ""))
    held, _ = load_split(HELDOUT.get(args.data, "heldout"))
    rng = np.random.default_rng(0)
    groups = rng.permutation(np.unique(train["group"]))
    val_groups = groups[: len(groups) // 5]
    is_val = np.isin(train["group"], val_groups)
    val_docs, fit_docs = np.unique(train["doc"][is_val]), np.unique(train["doc"][~is_val])
    real = train.pop("real_docs")
    val, fit = select_docs(train, val_docs), select_docs(train, fit_docs)
    val["real_docs"] = np.intersect1d(real, val_docs)
    print(f"fit {len(fit['doc'])} tokens / {len(fit_docs)} docs, val {len(val['doc'])} tokens / {len(val_docs)} docs "
          f"({len(val_groups)} of {len(groups)} document groups)\n")

    print(f"  {'target':6s} {'hidden':>6s} {'depth':>5s} {'context':>7s} {'pool':>4s}   "
          + "  ".join(f"val@{b:.0%}" for b in BUDGETS))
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
    print(f"\nHELDOUT templates: facts that survive compression\n  {'score':32s} "
          + "  ".join(f"keep{b:.0%}" for b in BUDGETS))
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
