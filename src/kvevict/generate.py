"""A hand-written generation loop.

We don't use model.generate() because we need to step in between words to
inspect and evict from the KV cache:

    1. prefill: read the whole prompt at once, filling the cache
    2. decode:  one new token at a time, each reading the cache
                <-- between steps, `policy` may evict tokens

Each new token is given its true position explicitly (see cache.py for why).
"""
from contextlib import nullcontext

import torch

from kvevict import attention
from kvevict.cache import EvictableCache


def tracking_for(policy, cache, force=False):
    """Turn on attention tracking if the policy needs it (or if forced).

    needs_attention = "recent" asks for the cheap mode: only the newest queries' attention."""
    need = getattr(policy, "needs_attention", False)
    if force:
        return attention.track(cache)
    if need == "recent":
        return attention.track(cache, recent_only=True)
    if need:
        return attention.track(cache)
    return nullcontext()


def prefill_surprisal(logits, ids, chunk=512):
    """How surprised the model was by each token: -log P(token | everything before it).

    logits: (1, n, vocab) from reading ids (1, n). The first token has no
    prediction, so it gets 0. Computed in chunks: the full log-softmax over a
    150k-word vocabulary for 8k tokens would need several GB.
    """
    n = ids.shape[1]
    out = torch.zeros(n)
    for s in range(0, n - 1, chunk):
        e = min(s + chunk, n - 1)
        logp = torch.log_softmax(logits[0, s:e].float(), dim=-1)
        out[s + 1 : e + 1] = -logp.gather(1, ids[0, s + 1 : e + 1, None]).squeeze(1).cpu()
    return out


def record_tokens(cache, ids, surprisal):
    cache.add_token_data(token_id=ids.flatten(), surprisal=surprisal)


def chat_prompt(lm, user_message):
    msgs = [{"role": "user", "content": user_message}]
    return lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(lm, prompt, max_new_tokens=50, policy=None, on_step=None, return_logits=False,
             track_attention=False, compress_before=None):
    """Greedy generation.

    policy(cache, step):            may call cache.evict(...) after each step
    on_step(step, token_id, cache): called after each step, for logging
    track_attention:                record attention received per token, even
                                    if the policy doesn't need it
    compress_before:                token index. If set, the prompt is read in
                                    two parts: tokens before this index, then
                                    the policy compresses the cache (step=-1),
                                    then the rest. Used to ask the question
                                    AFTER compression, as in a long chat.
                                    A policy with a `recall` method (offloading)
                                    first peeks at the rest, then may bring
                                    offloaded tokens back before reading it.
    Returns (text, cache) or, with return_logits=True, (text, cache, token_ids, logits).
    """
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    cache = EvictableCache()
    token_ids, all_logits = [], []

    with tracking_for(policy, cache, force=track_attention):
        if compress_before is None:
            out = lm.model(ids, cache=cache, use_cache=True)                 # prefill
            record_tokens(cache, ids, prefill_surprisal(out.logits, ids))
        else:
            part1, rest = ids[:, :compress_before], ids[:, compress_before:]
            out1 = lm.model(part1, cache=cache, use_cache=True)              # prefill, part 1
            record_tokens(cache, part1, prefill_surprisal(out1.logits, part1))
            if policy:
                policy(cache, -1)                                            # compress before the rest
            pos = torch.arange(cache.next_position, cache.next_position + rest.shape[1], device=lm.device)
            if hasattr(policy, "recall"):                                    # offloading (offload.py)
                with attention.track(None), attention.capture() as queries:  # peek at the question
                    lm.model(rest, cache=cache, position_ids=pos[None], use_cache=True)
                cache.truncate(rest.shape[1])                                # ...and undo reading it
                policy.recall(cache, queries, n_question=rest.shape[1], max_new=max_new_tokens)
            out = lm.model(rest, cache=cache, position_ids=pos[None], use_cache=True)  # prefill, part 2
            joined = torch.cat([out1.logits[:, -1:], out.logits], dim=1)     # predictions for rest's tokens
            record_tokens(cache, rest, prefill_surprisal(joined, torch.cat([part1[:, -1:], rest], dim=1))[1:])
        for step in range(max_new_tokens):
            logits = out.logits[0, -1]
            next_id = logits.argmax()
            token_ids.append(next_id.item())
            if return_logits:
                all_logits.append(logits.float().cpu())
            if policy:
                policy(cache, step)
            if on_step:
                on_step(step, next_id.item(), cache)
            if next_id.item() == lm.tokenizer.eos_token_id or step == max_new_tokens - 1:
                break
            pos = torch.tensor([[cache.next_position]], device=lm.device)
            out = lm.model(next_id.view(1, 1), cache=cache, position_ids=pos, use_cache=True)  # decode
            record_tokens(cache, next_id.view(1, 1), -torch.log_softmax(logits.float(), -1)[next_id].view(1))

    text = lm.tokenizer.decode(token_ids, skip_special_tokens=True)
    if return_logits:
        return text, cache, token_ids, torch.stack(all_logits)
    return text, cache
