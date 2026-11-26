"""Run the test bench (needle + perplexity) for one policy at several memory budgets.

Usage:
    .venv/bin/python scripts/run_bench.py --policy full
    .venv/bin/python scripts/run_bench.py --policy full --model Qwen/Qwen2.5-1.5B-Instruct
    .venv/bin/python scripts/run_bench.py --policy full --quick

Results are saved to results/<model>/<policy>_b<budget>.json
(with a _qafter suffix for --scenario question_after; --needle unseen results go
in results/<model>/needle_unseen/)
"""
import argparse
import json
import pathlib
import time

from kvevict import needle, perplexity
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.policies import POLICIES, policy_factory

ROOT = pathlib.Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--policy", default="full", choices=list(POLICIES))
p.add_argument("--budgets", type=float, nargs="+", default=[0.5, 0.25, 0.1],
               help="cache budget as a fraction of the prompt length")
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
p.add_argument("--depths", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--ppl-passages", type=int, default=5)
p.add_argument("--ppl-context", type=int, default=2000)
p.add_argument("--ppl-targets", type=int, default=256)
p.add_argument("--scenario", default="question_first", choices=needle.SCENARIOS,
               help="question_after: compress the cache before the question is read "
                    "(needle only; perplexity has no question, so it is skipped)")
p.add_argument("--needle", default="classic", choices=list(needle.NEEDLES),
               help="unseen: a needle sentence that is in no training template (fair to learned policies)")
p.add_argument("--quick", action="store_true", help="small run for testing the pipeline")
args = p.parse_args()

if args.quick:
    args.lengths, args.depths, args.seeds, args.ppl_passages = [1000], [0.0, 0.5, 1.0], 1, 2
budgets = [1.0] if args.policy == "full" else args.budgets

lm = load_model(args.model)
out_dir = ROOT / "results" / args.model.split("/")[-1]
if args.needle != "classic":
    out_dir = out_dir / f"needle_{args.needle}"
out_dir.mkdir(parents=True, exist_ok=True)

cases = needle.make_cases(lm, args.lengths, args.depths, range(args.seeds), style=args.needle)
passages = perplexity.load_passages(lm, args.ppl_passages, args.ppl_context + args.ppl_targets)

for budget in budgets:
    t0 = time.time()
    make_policy = policy_factory(args.policy, budget)
    print(f"\n=== {args.policy} @ budget {budget:.0%} on {lm.name} ({args.scenario}, {args.needle} needle) ===")

    needle_results = needle.evaluate(lm, cases, make_policy, scenario=args.scenario)
    acc = {}
    for n in args.lengths:
        rs = [r for r in needle_results if r["context_tokens"] == n]
        acc[n] = sum(r["correct"] for r in rs) / len(rs)
        print(f"  needle @ {n:5d} tokens: {acc[n]:.0%} correct")

    ppl = None
    if args.scenario == "question_first":
        ppl = perplexity.evaluate(lm, passages, args.ppl_context, make_policy)
        print(f"  perplexity: {ppl['perplexity']:.2f}")

    record = {
        "model": lm.name, "policy": args.policy, "budget": budget, "scenario": args.scenario, "args": vars(args),
        "needle_accuracy_by_length": acc,
        "needle_accuracy": sum(r["correct"] for r in needle_results) / len(needle_results),
        "needle_cases": needle_results, "perplexity": ppl,
        "seconds": time.time() - t0,
    }
    suffix = "" if args.scenario == "question_first" else "_qafter"
    path = out_dir / f"{args.policy}_b{budget:g}{suffix}.json"
    path.write_text(json.dumps(record, indent=1))
    print(f"  saved {path.relative_to(ROOT)} ({record['seconds']:.0f}s)")
