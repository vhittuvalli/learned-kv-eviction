"""Train the learned eviction scorer on Stage 4 telemetry.

1. Split the TRAIN documents into fit (80%) / validation (20%).
2. For every combination of target (log / rank / top), model size and
   neighbor pooling, train on fit and measure fact survival on validation.
3. Retrain the best combination on all train documents.
4. Report fact survival on the HELDOUT templates (wording never seen in
   training) next to the oracle and the baseline scores. Heldout is only
   looked at here, never used for choosing.

Saves checkpoints/<model>/scorer.pt and results/learned/<model>/train_report.json.

Usage: .venv/bin/python scripts/train_policy.py
"""
import itertools
import json
import time

import numpy as np

from kvevict import learned
from kvevict.offline import DEFAULT_MODEL, ROOT, fact_survival, load_split, pool_by_doc, select_docs, telemetry_dir

BUDGETS = [0.1, 0.25]
TARGETS = learned.TARGETS
SIZES = [(64, 0), (64, 2)]          # (hidden, depth): depth 0 = linear model
POOLS = [1, 7]
CKPT = ROOT / "checkpoints" / DEFAULT_MODEL / "scorer.pt"
OUT = ROOT / "results" / "learned" / DEFAULT_MODEL


def survival(d, score):
    return {b: fact_survival(d, score, b) for b in BUDGETS}


def fmt(s):
    return "  ".join(f"{s[b]:>6.0%}" for b in BUDGETS)


def main():
    train, names = load_split("train")
    held, _ = load_split("heldout")
    rng = np.random.default_rng(0)
    docs = rng.permutation(np.unique(train["doc"]))
    n_val = len(docs) // 5
    val, fit = select_docs(train, docs[:n_val]), select_docs(train, docs[n_val:])
    print(f"fit {len(fit['doc'])} tokens / {len(docs) - n_val} docs, val {len(val['doc'])} tokens / {n_val} docs\n")

    print(f"  {'target':6s} {'hidden':>6s} {'depth':>5s} {'pool':>4s}   val@10%  val@25%")
    rows = []
    for target, (hidden, depth) in itertools.product(TARGETS, SIZES):
        t = time.time()
        model = learned.train(fit["X"], fit["label_max"], fit["doc"], target, hidden, depth)
        raw = learned.predict(model, val["X"])
        for pool in POOLS:
            s = survival(val, pool_by_doc(raw, val["doc"], pool))
            rows.append({"target": target, "hidden": hidden, "depth": depth, "pool": pool,
                         "val": s, "seconds": time.time() - t})
            print(f"  {target:6s} {hidden:>6d} {depth:>5d} {pool:>4d}   {fmt(s)}")

    best = max(rows, key=lambda r: np.mean(list(r["val"].values())))
    print(f"\nbest on validation: target={best['target']} depth={best['depth']} pool={best['pool']}")

    model = learned.train(train["X"], train["label_max"], train["doc"], best["target"], best["hidden"], best["depth"])
    model_name = json.loads((telemetry_dir() / "train.json").read_text())["model"]
    learned.save(model, CKPT, pool=best["pool"], feature_names=names, model_name=model_name)

    i = {n: k for k, n in enumerate(names)}
    rand = np.random.default_rng(1).random(len(held["doc"]))
    compare = {
        "oracle (uses the future)": held["label_max"],
        "learned": pool_by_doc(learned.predict(model, held["X"]), held["doc"], best["pool"]),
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
    (OUT / "train_report.json").write_text(json.dumps(
        {"search": rows, "best": best, "heldout": report}, indent=1))
    print(f"\nsaved {CKPT.relative_to(ROOT)} and {(OUT / 'train_report.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
