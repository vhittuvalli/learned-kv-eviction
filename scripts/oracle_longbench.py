"""Oracle eviction on LongBench: the best any policy trained on our label could do.

For each test question, first record the attention every document token gets
from the future (this needs the answer, so a real policy could never do it):

    own   the question + the model's own full-cache answer (our training label)
    ref   the question + the REFERENCE answer, fed in word by word ("teacher
          forcing"): what the model looks at while producing the right answer

Then answer again with the cache compressed (before the question, as in
eval_longbench.py) to the document tokens with the highest label. Question and
answer tokens are never evicted; the budget is a hard cap, as for every policy.

If even the oracle can't beat StreamingLLM, no scorer trained on that label can.

Usage: .venv/bin/python scripts/oracle_longbench.py
Saves results/longbench/<model>/oracle_{own,ref}_b<budget>.json (same format as eval_longbench.py)
"""
import argparse
import copy
import json
import pathlib
import time

import numpy as np
import torch

from kvevict import attention, longbench
from kvevict.cache import EvictableCache
from kvevict.fact_eval import free_gpu_memory
from kvevict.generate import generate
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.telemetry import _answer_from

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Oracle:
    """Keeps the cached tokens with the highest precomputed score (by original position);
    tokens after the document (question, answer) are always kept."""

    needs_attention = False

    def __init__(self, budget, label):
        self.budget, self.label = budget, torch.as_tensor(label, dtype=torch.float32)

    def __call__(self, cache, step):
        if len(cache) <= self.budget:
            return
        pos = cache.positions
        score = torch.full((len(pos),), float("inf"))
        in_doc = pos < len(self.label)
        score[in_doc] = self.label[pos[in_doc]]
        cache.keep(torch.topk(score, self.budget).indices)


@torch.no_grad()
def labels(lm, ex):
    """(own, ref) future-attention labels for every document token."""
    prompt, split = longbench.build_prompt(lm.tokenizer, ex)
    ids = lm.tokenizer(prompt).input_ids
    cache = EvictableCache()
    with attention.track(cache):
        lm.model(torch.tensor([ids[:split]], device=lm.device), cache=cache, use_cache=True)

    own_cache = copy.deepcopy(cache)
    before = own_cache.attention_totals()[:split].clone()
    with attention.track(own_cache):
        _answer_from(lm, own_cache, ids[split:], longbench.MAX_NEW_TOKENS[ex["task"]])
    own = (own_cache.attention_totals()[:split] - before).float().cpu().numpy()
    del own_cache

    ref_ids = ids[split:] + lm.tokenizer(ex["answers"][0], add_special_tokens=False).input_ids
    before = cache.attention_totals()[:split].clone()
    with attention.track(cache):
        rest = torch.tensor([ref_ids], device=lm.device)
        pos = torch.arange(cache.next_position, cache.next_position + len(ref_ids), device=lm.device)
        lm.model(rest, cache=cache, position_ids=pos[None], use_cache=True)
    ref = (cache.attention_totals()[:split] - before).float().cpu().numpy()
    del cache
    free_gpu_memory()
    return own, ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.1])
    p.add_argument("--per-task", type=int, default=40)
    p.add_argument("--max-tokens", type=int, default=8000)
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()

    lm = load_model(args.model)
    examples = [ex for t in longbench.TASKS for ex in longbench.load_examples(lm.tokenizer, t, args.per_task,
                                                                              args.max_tokens)]
    out_dir = ROOT / "results" / "longbench" / args.model.split("/")[-1]
    runs = {(kind, b): [] for kind in ("own", "ref") for b in args.budgets}
    t0 = time.time()
    for i, ex in enumerate(examples):
        label = dict(zip(("own", "ref"), labels(lm, ex)))
        prompt, split = longbench.build_prompt(lm.tokenizer, ex)
        for (kind, budget), recs in runs.items():
            policy = Oracle(max(1, int(budget * split)), label[kind])
            out, cache = generate(lm, prompt, longbench.MAX_NEW_TOKENS[ex["task"]], policy=policy,
                                  compress_before=split)
            recs.append({"task": ex["task"], "id": ex["_id"], "doc_tokens": split, "cache_tokens": len(cache),
                         "answers": ex["answers"], "output": out.strip(), "f1": longbench.score(out, ex["answers"])})
            del cache
            free_gpu_memory()
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(examples)} ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(0)
    for (kind, budget), recs in runs.items():
        f1s = np.array([r["f1"] for r in recs]) * 100
        means = rng.choice(f1s, size=(10_000, len(f1s))).mean(1)
        by_task = {t: float(np.mean([100 * r["f1"] for r in recs if r["task"] == t])) for t in longbench.TASKS}
        out = {"policy": f"oracle_{kind}", "budget": budget,
               "settings": {"per_task": args.per_task, "max_tokens": args.max_tokens, "model": args.model},
               "f1": float(f1s.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
               "n": len(recs), "by_task": by_task}
        (out_dir / f"oracle_{kind}_b{budget:g}.json").write_text(json.dumps({**out, "records": recs}, indent=1))
        tasks = "  ".join(f"{k}: {v:4.1f}" for k, v in by_task.items())
        print(f"  oracle_{kind:4s} keep {budget:4.0%}   F1 {out['f1']:4.1f} [{out['ci95'][0]:4.1f}-{out['ci95'][1]:4.1f}]"
              f"   ({tasks})")


if __name__ == "__main__":
    main()
