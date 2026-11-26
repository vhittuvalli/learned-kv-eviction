"""Why does a policy get questions wrong? (error analysis)

Re-runs the fact benchmark (same documents as eval_facts.py) for one policy,
and records which tokens of each fact survived the compression before the
question. Every question then falls into one bucket:

    full cache also wrong   the model fails even with nothing evicted
    answer evicted          some of the answer's own tokens were thrown away
    context lost            the answer survived, but most of the rest of its
                            sentence (what it refers to) was thrown away
    kept, still wrong       answer and most of its sentence survived

Usage: .venv/bin/python scripts/analyze_errors.py --policy learned_lite --budgets 0.25
Saves results/analysis/<model>/errors_<policy>_b<budget>.json
"""
import argparse
import json
import pathlib
from collections import Counter, defaultdict

from kvevict.fact_eval import SEED_OFFSET, free_gpu_memory
from kvevict.generate import generate
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.policies import POLICIES, policy_factory
from kvevict.tasks import is_correct, make_document
from kvevict.telemetry import _split_index, _token_spans

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONTEXT_KEPT_MIN = 0.5      # below this share of the sentence kept, call it "context lost"
BUCKETS = ["full cache also wrong", "answer evicted", "context lost", "kept, still wrong"]


class Snapshot:
    """Wraps a policy and remembers which original positions were kept after
    the compression before the question (step -1)."""

    def __init__(self, policy):
        self.policy, self.kept = policy, None
        self.needs_attention = getattr(policy, "needs_attention", False)

    def __call__(self, cache, step):
        self.policy(cache, step)
        if step == -1:
            self.kept = set(cache.positions.tolist())


def fact_tokens(lm, prompt, fact):
    """Token indices of the answer value and of the rest of its sentence."""
    enc = lm.tokenizer(prompt, return_offsets_mapping=True)
    s = prompt.index(fact.statement)
    v = s + fact.statement.index(fact.answer)
    answer = set(_token_spans(enc, v, v + len(fact.answer)))
    context = set(_token_spans(enc, s, s + len(fact.statement))) - answer
    return answer, context


def bucket(r):
    if not r["full_correct"]:
        return BUCKETS[0]
    if r["answer_kept"] < 1:
        return BUCKETS[1]
    if r["context_kept"] < CONTEXT_KEPT_MIN:
        return BUCKETS[2]
    return BUCKETS[3]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="learned_lite", choices=[n for n in POLICIES if n != "full"])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.25])
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()

    name = args.model.split("/")[-1]
    facts_dir = ROOT / "results" / "facts" / name / "heldout"
    full = json.loads((facts_dir / "full_b1.json").read_text())
    full_correct = {(r["context_tokens"], r["seed"], r["answer"]): r["correct"] for r in full["records"]}

    lm = load_model(args.model)
    haystack = load_haystack()
    docs = [make_document(lm.tokenizer, "heldout", n, SEED_OFFSET + s, haystack)
            for n in full["lengths"] for s in range(full["docs_per_length"])]
    out_dir = ROOT / "results" / "analysis" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    for budget in args.budgets:
        saved = json.loads((facts_dir / f"{args.policy}_b{budget:g}.json").read_text())
        saved_correct = {(r["context_tokens"], r["seed"], r["answer"]): r["correct"] for r in saved["records"]}
        records = []
        for doc in docs:
            for fact in doc.facts:
                prompt = doc.prompt(lm.tokenizer, fact)
                _, split, _ = _split_index(lm.tokenizer, prompt, fact.question)
                snap = Snapshot(policy_factory(args.policy, budget)(split))
                out, cache = generate(lm, prompt, 40, policy=snap, compress_before=split)
                del cache
                free_gpu_memory()
                answer, context = fact_tokens(lm, prompt, fact)
                key = (doc.context_tokens, doc.seed, fact.answer)
                r = {"context_tokens": doc.context_tokens, "seed": doc.seed, "kind": fact.kind,
                     "answer": fact.answer, "output": out, "correct": is_correct(fact, out),
                     "full_correct": full_correct[key], "matches_saved": is_correct(fact, out) == saved_correct[key],
                     "answer_kept": len(answer & snap.kept) / len(answer),
                     "context_kept": len(context & snap.kept) / max(1, len(context))}
                r["bucket"] = "correct" if r["correct"] else bucket(r)
                records.append(r)

        n = len(records)
        counts = Counter(r["bucket"] for r in records)
        by_kind = defaultdict(Counter)
        for r in records:
            by_kind[r["kind"]][r["bucket"]] += 1
        mean = lambda rs, k: sum(r[k] for r in rs) / max(1, len(rs))
        right = [r for r in records if r["correct"]]
        wrong = [r for r in records if not r["correct"] and r["full_correct"]]
        summary = {
            "policy": args.policy, "budget": budget, "n": n, "context_kept_min": CONTEXT_KEPT_MIN,
            "buckets": {b: counts[b] for b in ["correct"] + BUCKETS},
            "by_kind": {k: dict(c) for k, c in sorted(by_kind.items())},
            "share_kept": {"correct": {"answer": mean(right, "answer_kept"), "context": mean(right, "context_kept")},
                           "wrong_but_full_right": {"answer": mean(wrong, "answer_kept"),
                                                    "context": mean(wrong, "context_kept")}},
            "matches_saved_results": sum(r["matches_saved"] for r in records),
        }
        (out_dir / f"errors_{args.policy}_b{budget:g}.json").write_text(
            json.dumps({**summary, "records": records}, indent=1))

        print(f"\n{args.policy}, keep {budget:.0%}: {n} questions "
              f"({summary['matches_saved_results']}/{n} match the saved benchmark)")
        for b in ["correct"] + BUCKETS:
            print(f"  {b:24s} {counts[b]:4d}  ({counts[b] / n:4.0%})")
        s = summary["share_kept"]
        print(f"  share of tokens kept      answer  context")
        print(f"    answered right          {s['correct']['answer']:5.0%}  {s['correct']['context']:6.0%}")
        print(f"    wrong (full cache right){s['wrong_but_full_right']['answer']:5.0%}  "
              f"{s['wrong_but_full_right']['context']:6.0%}")
        print("  by kind: " + "; ".join(f"{k}: " + ", ".join(f"{b} {c}" for b, c in v.items())
                                     for k, v in summary["by_kind"].items()))


if __name__ == "__main__":
    main()
