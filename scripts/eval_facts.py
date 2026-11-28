"""End-to-end fact-document benchmark (see kvevict/fact_eval.py).

For each policy and budget: compress the cache after the document, ask each
hidden fact's question, and count correct answers.

Usage:
    .venv/bin/python scripts/eval_facts.py --policies full snapkv learned --budgets 0.25 0.1
Saves results/facts/<model>/<split>/<policy>_b<budget>.json
(results/facts/<model>/<split>/question_first/... with --scenario question_first)
"""
import argparse
import json
import pathlib
import time
from collections import defaultdict

from kvevict.fact_eval import SCENARIOS, SEED_OFFSET, evaluate, wilson
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.policies import POLICIES, policy_factory
from kvevict.tasks import make_document

ROOT = pathlib.Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--policies", nargs="+", default=["full", "streaming_llm", "h2o", "snapkv", "learned", "learned_lite", "learned_lite_unbatched"],
               choices=list(POLICIES))
p.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.1])
p.add_argument("--split", default="heldout", choices=["train", "heldout"])
p.add_argument("--docs", type=int, default=10, help="documents per length")
p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000])
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--scenario", default="question_after", choices=SCENARIOS)
p.add_argument("--resume", action="store_true", help="reuse saved results made with the same documents")
args = p.parse_args()

lm = load_model(args.model)
haystack = load_haystack()
docs = [make_document(lm.tokenizer, args.split, n, SEED_OFFSET + s, haystack)
        for n in args.lengths for s in range(args.docs)]
n_facts = sum(len(d.facts) for d in docs)
out_dir = ROOT / "results" / "facts" / args.model.split("/")[-1] / args.split
if args.scenario != "question_after":
    out_dir = out_dir / args.scenario
out_dir.mkdir(parents=True, exist_ok=True)
print(f"{len(docs)} {args.split} documents, {n_facts} facts\n")

setup = {"split": args.split, "docs_per_length": args.docs, "lengths": args.lengths, "seed_offset": SEED_OFFSET,
         "scenario": args.scenario}


def report(name, budget, recs, seconds):
    k, n = sum(r["correct"] for r in recs), len(recs)
    lo, hi = wilson(k, n)
    groups = {"by_length": "context_tokens", "by_kind": "kind"}
    out = {"policy": name, "budget": budget, **setup, "accuracy": k / n, "ci95": [lo, hi], "n": n}
    for key, field in groups.items():
        g = defaultdict(list)
        for r in recs:
            g[r[field]].append(r["correct"])
        out[key] = {str(v): sum(c) / len(c) for v, c in sorted(g.items())}
    per = "  ".join(f"{n}:{a:4.0%}" for n, a in out["by_length"].items())
    print(f"  {name:14s} keep {budget:4.0%}   {k / n:5.0%} [{lo:4.0%}-{hi:4.0%}]   ({per})  {seconds:.0f}s", flush=True)
    return out


summary = {}
for name in args.policies:
    for budget in ([1.0] if name == "full" else args.budgets):
        path = out_dir / f"{name}_b{budget:g}.json"
        if args.resume and path.exists():
            saved = json.loads(path.read_text())
            if all(saved.get(k) == v for k, v in setup.items()):
                summary[f"{name}@{budget:g}"] = report(name, budget, saved["records"], 0)
                continue
        t = time.time()
        make = None if name == "full" else policy_factory(name, budget)
        recs = evaluate(lm, docs, make, scenario=args.scenario)
        summary[f"{name}@{budget:g}"] = out = report(name, budget, recs, time.time() - t)
        path.write_text(json.dumps({**out, "records": recs}, indent=1))

(out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
