"""Real-text benchmark on LongBench QA (see kvevict/longbench.py).

For each policy and budget: compress the cache after the document, then read
the question and answer it. Reports LongBench QA F1 (0-100) per task and the
average over all examples, with a 95% bootstrap confidence interval.

Usage:
    .venv/bin/python scripts/eval_longbench.py --policies full learned_lite snapkv --budgets 0.25 0.1
Saves results/longbench/<model>/<policy>_b<budget>.json
(results/longbench/<model>/question_first/... with --scenario question_first;
 results/longbench/<model>/fresh_<dev|test>/<scenario>/... with --fresh dev|test)
"""
import argparse
import json
import pathlib
import time

import numpy as np

from kvevict import longbench
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.policies import POLICIES, policy_factory

ROOT = pathlib.Path(__file__).resolve().parent.parent


def bootstrap_ci(values, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values))).mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", nargs="+", default=["full", "learned_lite", "snapkv", "streaming_llm", "h2o"],
                   choices=list(POLICIES))
    p.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.1])
    p.add_argument("--tasks", nargs="+", default=list(longbench.TASKS), choices=longbench.TASKS)
    p.add_argument("--per-task", type=int, default=40, help="examples per task")
    p.add_argument("--max-tokens", type=int, default=8000, help="skip documents longer than this")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--scenario", default="question_after", choices=longbench.SCENARIOS)
    p.add_argument("--fresh", choices=["dev", "test"], help="use the fresh tasks (hotpotqa, musique, <=16k tokens) "
                   "instead of --tasks; dev for tuning, test once at the end")
    args = p.parse_args()

    lm = load_model(args.model)
    out_dir = ROOT / "results" / "longbench" / args.model.split("/")[-1]
    if args.fresh:
        examples = longbench.fresh_split(lm.tokenizer, args.fresh)
        args.tasks = list(longbench.FRESH_TASKS)
        out_dir = out_dir / f"fresh_{args.fresh}"
    else:
        examples = [ex for t in args.tasks for ex in longbench.load_examples(lm.tokenizer, t, args.per_task,
                                                                              args.max_tokens)]
    if args.scenario != "question_after":
        out_dir = out_dir / args.scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(examples)} examples: " + ", ".join(f"{t} {sum(e['task'] == t for e in examples)}"
                                                    for t in args.tasks) + "\n")

    for name in args.policies:
        for budget in [1.0] if name == "full" else args.budgets:
            t = time.time()
            make = None if name == "full" else policy_factory(name, budget)
            recs = longbench.evaluate(lm, examples, make, scenario=args.scenario)
            f1s = np.array([r["f1"] for r in recs]) * 100
            by_task = {task: float(np.mean([100 * r["f1"] for r in recs if r["task"] == task])) for task in args.tasks}
            out = {"policy": name, "budget": budget, "settings": {k: v for k, v in vars(args).items()
                                                                  if k not in ("policies", "budgets")},
                   "f1": float(f1s.mean()), "ci95": bootstrap_ci(f1s), "n": len(recs), "by_task": by_task}
            (out_dir / f"{name}_b{budget:g}.json").write_text(json.dumps({**out, "records": recs}, indent=1))
            tasks = "  ".join(f"{k}: {v:4.1f}" for k, v in by_task.items())
            print(f"  {name:14s} keep {budget:4.0%}   F1 {out['f1']:4.1f} [{out['ci95'][0]:4.1f}-{out['ci95'][1]:4.1f}]"
                  f"   ({tasks})  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
