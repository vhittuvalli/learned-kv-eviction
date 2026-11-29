"""What does each policy COST, and what does it SAVE?

For one held-out fact document at each length, with the cache compressed
before the question (budget 10% of the document by default):

    prefill_ms    reading the document + question (includes attention tracking
                  for policies that need it)
    policy_ms     total time spent inside the policy (scoring + evicting)
    decode_ms     median time per generated token (includes per-step policy calls)
    cache_mb      KV cache size at the end vs. the full cache

Each measurement is repeated (default 3x, after one warm-up) and the median kept.
The GPU must not be busy with anything else while this runs.

With --scenario question_first the question is read before compressing.

Offloading policies (*_offload) also report recall_ms (scoring the offloaded
blocks and copying the best back), the bytes moved each way, and cpu_mb (what
is left in CPU memory). On a CUDA GPU, peak_gpu_mb is the most GPU memory used.
Run this on a machine with a separate GPU for real transfer costs: on Apple
Silicon the CPU and GPU share memory, so "offloading" moves nothing.

Usage: .venv/bin/python scripts/measure_overhead.py
Saves results/overhead/<model>/overhead.json (overhead_question_first.json)
"""
import argparse
import json
import pathlib
import statistics
import time

import torch

from kvevict.cache_utils import cache_bytes
from kvevict.fact_eval import SCENARIOS, SEED_OFFSET, free_gpu_memory
from kvevict.generate import generate
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.offload import offload_stats
from kvevict.policies import POLICIES, policy_factory
from kvevict.tasks import make_document
from kvevict.telemetry import _split_index

ROOT = pathlib.Path(__file__).resolve().parent.parent
QUESTION = "Retell the passage above in detail."     # long answer, so decoding can be timed


def sync(lm):
    if lm.device == "mps":
        torch.mps.synchronize()
    elif lm.device == "cuda":
        torch.cuda.synchronize()


class Timed:
    """Wraps a policy and adds up the time spent inside it."""

    def __init__(self, policy, lm):
        self.policy, self.lm, self.seconds = policy, lm, 0.0
        self.needs_attention = getattr(policy, "needs_attention", False)
        if hasattr(policy, "recall"):            # offloading: let the generation loop find it
            self.recall = policy.recall

    def __call__(self, cache, step):
        sync(self.lm)
        t = time.perf_counter()
        self.policy(cache, step)
        sync(self.lm)
        self.seconds += time.perf_counter() - t


def measure(lm, prompt, split, make, new_tokens, scenario="question_after"):
    policy = Timed(make(split), lm) if make else None
    stamps = []

    def on_step(step, token, cache):
        sync(lm)
        stamps.append(time.perf_counter())

    if lm.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(lm)
    t0 = time.perf_counter()
    _, cache = generate(lm, prompt, new_tokens, policy=policy, on_step=on_step,
                         compress_before=split if scenario == "question_after" else None)
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    size_mb, n_cached = cache_bytes(cache) / 2**20, len(cache)
    off = offload_stats(cache)
    del cache
    free_gpu_memory()
    return {
        "prefill_ms": 1e3 * (stamps[0] - t0),
        "policy_ms": 1e3 * (policy.seconds if policy else 0.0),
        "decode_ms": 1e3 * statistics.median(gaps) if gaps else float("nan"),
        "new_tokens": len(stamps),
        "cache_mb": size_mb,
        "cache_tokens": n_cached,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if lm.device == "cuda" else float("nan"),
        "recall_ms": off.get("recall_ms", 0.0),
        "mb_to_cpu": off.get("bytes_out", 0) / 2**20,
        "mb_from_cpu": off.get("bytes_in", 0) / 2**20,
        "cpu_mb": (off.get("bytes_out", 0) - off.get("bytes_in", 0)) / 2**20,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", nargs="+", default=["full", "streaming_llm", "h2o", "snapkv", "learned", "learned_lite", "learned_lite_unbatched"],
                   choices=list(POLICIES))
    p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
    p.add_argument("--new-tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--scenario", default="question_after", choices=SCENARIOS)
    p.add_argument("--out", help="file name under results/overhead/<model>/ (default: by scenario)")
    args = p.parse_args()

    lm = load_model(args.model)
    haystack = load_haystack()
    results = []
    print(f"budget {args.budget:.0%}, {args.new_tokens} new tokens, median of {args.repeats}\n")
    print(f"  {'policy':22s} {'tokens':>6s} {'prefill ms':>10s} {'policy ms':>9s} {'decode ms/tok':>13s} {'cache MB':>8s}"
          f" {'recall ms':>9s} {'CPU MB':>7s} {'peak GPU MB':>11s}")
    for n in args.lengths:
        doc = make_document(lm.tokenizer, "heldout", n, SEED_OFFSET, haystack)
        msgs = [{"role": "user", "content": f"{doc.document}\n\n{QUESTION}"}]
        prompt = lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        _, split, _ = _split_index(lm.tokenizer, prompt, QUESTION)
        for name in args.policies:
            make = None if name == "full" else policy_factory(name, args.budget)
            measure(lm, prompt, split, make, 4, args.scenario)                                   # warm-up
            runs = [measure(lm, prompt, split, make, args.new_tokens, args.scenario) for _ in range(args.repeats)]
            row = {"policy": name, "context_tokens": n, "doc_tokens": split, "budget": args.budget}
            for k in runs[0]:
                row[k] = statistics.median(r[k] for r in runs)
            results.append(row)
            print(f"  {name:22s} {n:>6d} {row['prefill_ms']:>10.0f} {row['policy_ms']:>9.1f} "
                  f"{row['decode_ms']:>13.1f} {row['cache_mb']:>8.1f} {row['recall_ms']:>9.1f} {row['cpu_mb']:>7.1f}"
                  f" {row['peak_gpu_mb']:>11.0f}", flush=True)

    out = ROOT / "results" / "overhead" / args.model.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    name = args.out or ("overhead.json" if args.scenario == "question_after" else f"overhead_{args.scenario}.json")
    (out / name).write_text(json.dumps({"settings": vars(args), "results": results}, indent=1))
    print(f"\nsaved {(out / name).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
