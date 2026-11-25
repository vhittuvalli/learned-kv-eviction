"""End-to-end fact-document benchmark (see kvevict/fact_eval.py).

For each policy and budget: compress the cache after the document, ask each
hidden fact's question, and count correct answers.

Usage:
    .venv/bin/python scripts/eval_facts.py --policies full snapkv learned --budgets 0.25 0.1
Saves results/facts/<model>/<split>/<policy>_b<budget>.json
"""
import argparse
import json
import pathlib
import time
from collections import defaultdict

from kvevict.fact_eval import SEED_OFFSET, evaluate
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.policies import POLICIES, policy_factory
from kvevict.tasks import make_document

ROOT = pathlib.Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--policies", nargs="+", default=["full", "streaming_llm", "h2o", "snapkv", "learned"],
               choices=list(POLICIES))
p.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.1])
p.add_argument("--split", default="heldout", choices=["train", "heldout"])
p.add_argument("--docs", type=int, default=10, help="documents per length")
p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000])
p.add_argument("--model", default=DEFAULT_MODEL)
args = p.parse_args()

lm = load_model(args.model)
haystack = load_haystack()
docs = [make_document(lm.tokenizer, args.split, n, SEED_OFFSET + s, haystack)
        for n in args.lengths for s in range(args.docs)]
n_facts = sum(len(d.facts) for d in docs)
out_dir = ROOT / "results" / "facts" / args.model.split("/")[-1] / args.split
out_dir.mkdir(parents=True, exist_ok=True)
print(f"{len(docs)} {args.split} documents, {n_facts} facts\n")

summary = {}
for name in args.policies:
    for budget in ([1.0] if name == "full" else args.budgets):
        t = time.time()
        make = None if name == "full" else policy_factory(name, budget)
        recs = evaluate(lm, docs, make)
        by_len = defaultdict(list)
        for r in recs:
            by_len[r["context_tokens"]].append(r["correct"])
        acc = sum(r["correct"] for r in recs) / len(recs)
        summary[f"{name}@{budget:g}"] = acc
        per = "  ".join(f"{n}:{sum(v) / len(v):4.0%}" for n, v in sorted(by_len.items()))
        print(f"  {name:14s} keep {budget:4.0%}   {acc:5.0%}   ({per})  {time.time() - t:.0f}s", flush=True)
        (out_dir / f"{name}_b{budget:g}.json").write_text(json.dumps(
            {"policy": name, "budget": budget, "split": args.split, "accuracy": acc, "records": recs}, indent=1))

(out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
