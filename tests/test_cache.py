"""Correctness checks for EvictableCache and the generation loop.

Run: .venv/bin/python -m pytest tests -v

Uses float32 so that even tiny numerical differences would show up.
"""
import pytest
import torch

from kvevict.cache import EvictableCache
from transformers import DynamicCache

from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model

N_TOKENS = 30
PROMPT = "My locker code is 4817. Remember it. Now write a short sentence about the weather."


@pytest.fixture(scope="module")
def lm():
    return load_model(dtype=torch.float32)


@pytest.fixture(scope="module")
def prompt(lm):
    return chat_prompt(lm, PROMPT)


def test_no_eviction_matches_huggingface_generate(lm, prompt):
    """With no eviction, our loop must produce exactly what HF's generate() does."""
    _, _, ours, _ = generate(lm, prompt, max_new_tokens=N_TOKENS, return_logits=True)
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    # Qwen's default config adds sampling and a repetition penalty; turn them off for plain greedy decoding
    ref = lm.model.generate(ids, max_new_tokens=N_TOKENS, do_sample=False, top_p=None, top_k=None,
                            temperature=None, repetition_penalty=1.0)
    ref = ref[0, ids.shape[1]:].tolist()
    assert ours == ref


def test_keeping_everything_is_identical(lm, prompt):
    """Running the eviction machinery but keeping all tokens must change nothing."""
    _, _, base_ids, base_logits = generate(lm, prompt, max_new_tokens=N_TOKENS, return_logits=True)

    def keep_all(cache, step):
        cache.keep(range(len(cache)))

    _, cache, ids, logits = generate(lm, prompt, max_new_tokens=N_TOKENS, policy=keep_all, return_logits=True)
    assert ids == base_ids
    assert torch.equal(logits, base_logits)
    assert cache.n_evicted == 0


@torch.no_grad()
def _generate_with_mask(lm, prompt, hidden_positions, n_tokens):
    """Reference: keep the FULL cache, but tell attention to ignore some positions.
    This is what eviction should be equivalent to."""
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    cache = DynamicCache()
    out = lm.model(ids, cache=cache, use_cache=True)  # prefill sees everything, as with eviction
    total = ids.shape[1]
    token_ids, all_logits = [], []
    for step in range(n_tokens):
        logits = out.logits[0, -1]
        token_ids.append(logits.argmax().item())
        all_logits.append(logits.float().cpu())
        if step == n_tokens - 1 or token_ids[-1] == lm.tokenizer.eos_token_id:
            break
        total += 1
        mask = torch.ones(1, total, dtype=torch.long, device=lm.device)
        mask[0, hidden_positions] = 0
        out = lm.model(logits.argmax().view(1, 1), cache=cache, attention_mask=mask, use_cache=True)
    return token_ids, torch.stack(all_logits)


def test_eviction_equals_masking(lm, prompt):
    """Evicting tokens must give the same result as masking them out of attention.
    If positions were handled wrongly after eviction, this would fail."""
    hidden = [12, 13, 14, 15, 20, 21]  # some prompt tokens

    def evict_after_prefill(cache, step):
        if step == 0:
            cache.evict_positions(hidden)

    _, cache, ids, logits = generate(lm, prompt, max_new_tokens=N_TOKENS,
                                     policy=evict_after_prefill, return_logits=True)
    ref_ids, ref_logits = _generate_with_mask(lm, prompt, hidden, N_TOKENS)

    assert cache.n_evicted == len(hidden)
    assert ids == ref_ids
    assert (logits - ref_logits).abs().max() < 1e-3


def test_split_prefill_without_eviction_is_identical(lm, prompt):
    """Reading the prompt in two parts must give the same result as reading it at once."""
    _, _, ids, logits = generate(lm, prompt, max_new_tokens=N_TOKENS, return_logits=True)
    _, _, ids2, logits2 = generate(lm, prompt, max_new_tokens=N_TOKENS, return_logits=True, compress_before=15)
    assert ids2 == ids
    assert (logits2 - logits).abs().max() < 1e-3


def test_eviction_before_rest_of_prompt_equals_masking(lm, prompt):
    """Evicting after part 1 of the prompt = masking those tokens for everything after part 1."""
    split, hidden = 25, [12, 13, 14, 15, 20, 21]

    def evict_at_split(cache, step):
        if step == -1:
            cache.evict_positions(hidden)

    _, _, ids, logits = generate(lm, prompt, max_new_tokens=N_TOKENS, policy=evict_at_split,
                                 return_logits=True, compress_before=split)

    # reference: full cache, hidden tokens masked for every query after the split
    with torch.no_grad():
        all_ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
        cache = DynamicCache()
        lm.model(all_ids[:, :split], cache=cache, use_cache=True)
        total = all_ids.shape[1]
        mask = torch.ones(1, total, dtype=torch.long, device=lm.device)
        mask[0, hidden] = 0
        out = lm.model(all_ids[:, split:], cache=cache, attention_mask=mask, use_cache=True)
        ref_ids, ref_logits = [], []
        for step in range(N_TOKENS):
            l = out.logits[0, -1]
            ref_ids.append(l.argmax().item())
            ref_logits.append(l.float().cpu())
            if step == N_TOKENS - 1 or ref_ids[-1] == lm.tokenizer.eos_token_id:
                break
            total += 1
            mask = torch.cat([mask, torch.ones(1, 1, dtype=torch.long, device=lm.device)], dim=1)
            out = lm.model(l.argmax().view(1, 1), cache=cache, attention_mask=mask, use_cache=True)
    assert ids == ref_ids
    assert (logits - torch.stack(ref_logits)).abs().max() < 1e-3


def test_positions_are_tracked(lm, prompt):
    """After eviction, the cache must remember the original positions of what's left."""
    def evict_some(cache, step):
        if step == 0:
            cache.evict([0, 1, 2])

    _, cache = generate(lm, prompt, max_new_tokens=5, policy=evict_some)
    n_prompt = len(lm.tokenizer(prompt).input_ids)
    assert cache.positions[:3].tolist() == [3, 4, 5]
    assert cache.next_position == n_prompt + 4   # prompt + 4 decoded tokens fed back in
    assert len(cache) == cache.next_position - 3


def test_keep_per_head_gathers_each_heads_own_columns():
    cache = EvictableCache()
    for layer in range(2):
        k = torch.arange(2 * 6, dtype=torch.float).view(1, 2, 6, 1).expand(1, 2, 6, 3).clone() + 100 * layer
        cache.update(k, k.clone(), layer)
        cache.add_attention(layer, torch.zeros(6), received_heads=torch.arange(12.0).view(2, 6))
    idx = torch.tensor([[[5, 0, 2], [1, 3, 4]], [[0, 1, 2], [3, 4, 5]]])   # (layers, heads, k), unsorted ok
    cache.keep_per_head(idx)
    assert len(cache) == 3 and cache.n_evicted == 3
    assert cache.layers[0].keys[0, 0, :, 0].tolist() == [0, 2, 5]           # head 0 of layer 0
    assert cache.layers[0].keys[0, 1, :, 0].tolist() == [7, 9, 10]          # head 1: columns 1, 3, 4
    assert cache.layers[1].keys[0, 1, :, 0].tolist() == [109, 110, 111]
    assert cache.head_positions[0].tolist() == [[0, 2, 5], [1, 3, 4]]
    assert cache.attn_heads[0].tolist() == [[0, 2, 5], [7, 9, 10]]
    cache.update(torch.zeros(1, 2, 1, 3), torch.zeros(1, 2, 1, 3), 0)       # a new token reaches every head
    assert cache.head_positions[1].tolist() == [[0, 1, 2, 6], [3, 4, 5, 6]]


def test_keep_per_head_with_the_same_choice_everywhere_equals_keep(lm, prompt):
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    keep = torch.tensor([0, 1, 2, 3] + list(range(ids.shape[1] // 2, ids.shape[1] - 1)))
    outs = []
    for per_head in (False, True):
        cache = EvictableCache()
        lm.model(ids[:, :-1], cache=cache, use_cache=True)
        if per_head:
            cache.keep_per_head(keep.expand(len(cache.layers), cache.layers[0].keys.shape[1], -1))
        else:
            cache.keep(keep)
        pos = torch.tensor([[cache.next_position]], device=lm.device)
        outs.append(lm.model(ids[:, -1:], cache=cache, position_ids=pos, use_cache=True).logits.float())
    assert torch.allclose(outs[0], outs[1], atol=1e-4)
