"""Perplexity test: how well does the model predict real text after eviction?

For each passage of real text:
    1. read the first `context_tokens` tokens (prefill), filling the cache
    2. let the eviction policy shrink the cache
    3. feed the next `target_tokens` true tokens one at a time, recording how
       surprised the model is by each one, while the policy keeps evicting

Perplexity = exp(average surprise). Lower is better. A perplexity of 20
roughly means the model is as unsure as if it were picking among 20 equally
likely words. If eviction throws away useful context, perplexity goes up.

Unlike the needle test (right or wrong), this gives a smooth score, so small
differences between policies show up.
"""
import math
import pathlib
import random

import torch
import torch.nn.functional as F

from kvevict.cache import EvictableCache
from kvevict.generate import prefill_surprisal, record_tokens, tracking_for

DATA = pathlib.Path(__file__).resolve().parents[2] / "data"


def load_passages(lm, n_passages, total_tokens, seed=0):
    """Random token windows from the perplexity book."""
    ids = lm.tokenizer((DATA / "perplexity.txt").read_text()).input_ids
    rng = random.Random(seed)
    starts = [rng.randrange(0, len(ids) - total_tokens) for _ in range(n_passages)]
    return [ids[s : s + total_tokens] for s in starts]


@torch.no_grad()
def passage_nll(lm, ids, context_tokens, policy=None):
    """Average negative log-likelihood of the tokens after the context."""
    dev = lm.device
    cache = EvictableCache()
    nlls = []
    with tracking_for(policy, cache):
        # Prefill all but the last context token; the loop below feeds it, so that
        # EVERY scored prediction happens after the policy has had a chance to evict.
        context = torch.tensor([ids[: context_tokens - 1]], device=dev)
        out = lm.model(context, cache=cache, use_cache=True)
        record_tokens(cache, context, prefill_surprisal(out.logits, context))
        logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)   # prediction for the next token fed
        if policy:
            policy(cache, 0)
        for step, t in enumerate(range(context_tokens - 1, len(ids) - 1)):
            pos = torch.tensor([[cache.next_position]], device=dev)
            out = lm.model(torch.tensor([[ids[t]]], device=dev), cache=cache, position_ids=pos, use_cache=True)
            record_tokens(cache, torch.tensor([ids[t]]), -logp[ids[t]].view(1))
            logp = F.log_softmax(out.logits[0, -1].float(), dim=-1)
            nlls.append(-logp[ids[t + 1]].item())
            if policy:
                policy(cache, step + 1)
    return sum(nlls) / len(nlls), len(cache)


def evaluate(lm, passages, context_tokens, make_policy=None, progress=None):
    """Perplexity over several passages. make_policy(context_len) returns a policy or None."""
    nlls = []
    for i, ids in enumerate(passages):
        policy = make_policy(context_tokens) if make_policy else None
        nll, cache_len = passage_nll(lm, ids, context_tokens, policy)
        nlls.append(nll)
        if progress:
            progress(i + 1, len(passages), math.exp(nll))
    mean = sum(nlls) / len(nlls)
    return {"perplexity": math.exp(mean), "per_passage": [math.exp(n) for n in nlls]}
