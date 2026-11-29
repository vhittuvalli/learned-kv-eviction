"""Attention tracking: record how much attention each cached token receives.

Policies like H2O need to know which tokens the model "looks at". Models don't
expose that cheaply: the full attention table for an 8,000-token prompt is
8,000 x 8,000 scores per head per layer, far too big to keep.

So we register our own attention function with Hugging Face. It:
    1. computes the normal attention output with the fast built-in kernel
       (so the model's results are unchanged), and
    2. if tracking is on, separately computes the attention percentages in
       chunks of queries and adds up, for every cached token, the total
       attention it received (summed over queries and heads).

Those totals are stored on the cache (cache.add_attention), per layer, so they
stay aligned with the tokens when the cache evicts. The same numbers are also
stored per key/value head (summed over the query heads that share it), for
policies that choose separately for every layer and head, as in the original
SnapKV and H2O papers. That costs no extra attention computation.

RECENT-ONLY mode (track(cache, recent_only=True)): only the newest
RECENT_QUERIES queries' attention is computed. That is all SnapKV needs, and it
is how SnapKV is meant to run: 32 rows instead of all 8,000, so reading an 8k
prompt costs about the same as with no tracking. Totals are then NOT
meaningful (they only count those queries), so H2O must not use this mode.
"""
from contextlib import contextmanager

import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

IMPLEMENTATION = "kvevict_tracked"
_active_cache = None
_recent_only = False
_captured = None   # layer -> query states, while inside capture()
CHUNK = 512


@contextmanager
def track(cache, recent_only=False):
    """Inside this block, attention received by each token is added to `cache`."""
    global _active_cache, _recent_only
    previous = _active_cache, _recent_only
    _active_cache, _recent_only = cache, recent_only
    try:
        yield
    finally:
        _active_cache, _recent_only = previous


@contextmanager
def capture():
    """Inside this block, every layer's (post-RoPE) queries are saved in the
    yielded dict, layer -> (batch, q_heads, q_len, dim). Used by offloading to
    score offloaded blocks against the question (offload.py)."""
    global _captured
    previous, _captured = _captured, {}
    try:
        yield _captured
    finally:
        _captured = previous


RECENT_QUERIES = 32  # how many of the newest queries' attention rows to keep (used by SnapKV)


def column_attention(query, key, scaling, chunk=CHUNK, n_recent=RECENT_QUERIES, per_head=False):
    """How much attention each key receives.

    query: (batch, q_heads, q_len, dim)   key: (batch, kv_heads, k_len, dim)
    The queries are the newest q_len tokens, so query i sits at key index
    k_len - q_len + i and may only look at keys up to that index (causal).

    Returns:
        total:  (k_len,) attention summed over all queries and heads
        recent: (min(q_len, n_recent), k_len) attention from each of the last
                n_recent queries, summed over heads
    and, with per_head=True, the same per key/value head (summed over its query heads):
        total_h:  (kv_heads, k_len)
        recent_h: (min(q_len, n_recent), kv_heads, k_len)
    """
    kv_heads = key.shape[1]
    groups = query.shape[1] // kv_heads
    key = key.repeat_interleave(groups, dim=1).float()
    q_len, k_len = query.shape[2], key.shape[2]
    offset = k_len - q_len
    total_h = torch.zeros(kv_heads, k_len, device=query.device)
    recent_h = []
    k_idx = torch.arange(k_len, device=query.device)
    for s in range(0, q_len, chunk):
        q = query[:, :, s : s + chunk].float()
        scores = (q @ key.transpose(-1, -2)) * scaling              # (b, h, c, k)
        q_pos = offset + torch.arange(s, s + q.shape[2], device=query.device)
        scores = scores.masked_fill(k_idx[None, :] > q_pos[:, None], float("-inf"))
        probs = scores.softmax(dim=-1)
        probs = probs.view(probs.shape[0], kv_heads, groups, *probs.shape[2:])   # (b, kv, g, c, k)
        total_h += probs.sum(dim=(0, 2, 3))
        first_recent = max(0, q_len - n_recent - s)                 # rows of this chunk in the recent window
        if first_recent < q.shape[2]:
            recent_h.append(probs[:, :, :, first_recent:].sum(dim=(0, 2)).transpose(0, 1))  # (r, kv, k)
    recent_h = torch.cat(recent_h)
    if per_head:
        return total_h.sum(0), recent_h.sum(1), total_h, recent_h
    return total_h.sum(0), recent_h.sum(1)


def tracked_attention_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
    out = sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, **kwargs)
    if _captured is not None:
        _captured[module.layer_idx] = query.detach()
    if _active_cache is not None:
        scale = scaling if scaling is not None else query.shape[-1] ** -0.5
        if _recent_only:
            query = query[:, :, -RECENT_QUERIES:]       # causal offsets still line up: they count from the end
        total, recent, total_h, recent_h = column_attention(query, key, scale, per_head=True)
        _active_cache.add_attention(module.layer_idx, total, recent, total_h, recent_h)
    return out


AttentionInterface.register(IMPLEMENTATION, tracked_attention_forward)
# Masks must be built exactly as for the built-in fast attention; without this,
# Hugging Face doesn't recognize our implementation and silently drops masks.
AttentionMaskInterface.register(IMPLEMENTATION, sdpa_mask)
