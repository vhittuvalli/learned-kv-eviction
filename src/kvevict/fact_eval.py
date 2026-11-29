"""End-to-end test on fact documents: does the model still answer correctly
after its cache was compressed?

Unlike the offline fact-survival numbers (which only check whether the answer
tokens were KEPT), this runs the real model: read the document, compress the
cache to the budget, then ask the question and check the generated answer.

By default the cache is compressed BEFORE the question is read (question_after).
With scenario="question_first" the document AND question are read first, then the
cache is compressed (as in the SnapKV and H2O papers). Either way the budget is a
fraction of the document length, so cache sizes match across scenarios.
"""
import gc

import torch

from kvevict.generate import generate
from kvevict.offload import offload_stats
from kvevict.tasks import is_correct
from kvevict.telemetry import _split_index

SCENARIOS = ("question_after", "question_first")

# fresh seeds, so these documents never appeared in the telemetry
SEED_OFFSET = 10_000


def free_gpu_memory():
    """Return cached GPU memory to the system. Without this, PyTorch's MPS cache
    keeps growing across documents of different lengths (6.6 -> 8.9 GB in six
    documents), until a 16 GB Mac starts swapping and runs crawl."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate(lm, docs, make_policy=None, max_new_tokens=40, progress=None, scenario="question_after"):
    """Returns one record per (document, fact)."""
    assert scenario in SCENARIOS
    records = []
    for doc in docs:
        for fact in doc.facts:
            prompt = doc.prompt(lm.tokenizer, fact)
            _, split, _ = _split_index(lm.tokenizer, prompt, fact.question)
            policy = make_policy(split) if make_policy else None
            out, cache = generate(lm, prompt, max_new_tokens, policy=policy,
                                  compress_before=split if scenario == "question_after" else None)
            records.append({"context_tokens": doc.context_tokens, "seed": doc.seed, "kind": fact.kind,
                            "answer": fact.answer, "output": out, "correct": is_correct(fact, out),
                            "doc_tokens": split, "cache_tokens": len(cache), **offload_stats(cache)})
            del cache
            free_gpu_memory()
        if progress:
            progress(len(records))
    return records


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion k/n (Wilson score interval)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))
