"""Checks for attention tracking (attention.py)."""
import pytest
import torch

from kvevict.cache import EvictableCache
from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model

PROMPT = "My locker code is 4817. Remember it. Now write a short sentence about the weather."


@pytest.fixture(scope="module")
def lm():
    return load_model(dtype=torch.float32)


@pytest.fixture(scope="module")
def prompt(lm):
    return chat_prompt(lm, PROMPT)


def test_tracking_does_not_change_outputs(lm, prompt):
    _, _, ids_a, logits_a = generate(lm, prompt, max_new_tokens=20, return_logits=True)
    _, cache, ids_b, logits_b = generate(lm, prompt, max_new_tokens=20, return_logits=True, track_attention=True)
    assert ids_a == ids_b
    assert torch.equal(logits_a, logits_b)
    assert len(cache.attn) == lm.n_layers


def test_totals_match_full_attention_table(lm, prompt):
    """Our chunked totals must equal summing the model's real attention table."""
    from kvevict import attention
    _, cache = generate(lm, prompt, max_new_tokens=1, track_attention=True)  # prefill only

    eager = load_model(dtype=torch.float32, attn_implementation="eager")
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    with torch.no_grad():
        out = eager.model(ids, output_attentions=True)
    for layer in [0, lm.n_layers // 2, lm.n_layers - 1]:
        expected = out.attentions[layer][0].sum(dim=(0, 1))       # sum over heads and queries
        assert torch.allclose(cache.attn[layer], expected, atol=1e-3), f"layer {layer}"

    # also check chunking: tiny chunks must give the same answer
    old = attention.CHUNK
    try:
        attention.CHUNK = 7
        _, cache_small = generate(lm, prompt, max_new_tokens=1, track_attention=True)
    finally:
        attention.CHUNK = old
    for layer in cache.attn:
        assert torch.allclose(cache.attn[layer], cache_small.attn[layer], atol=1e-4)


def test_attention_stays_aligned_after_eviction():
    cache = EvictableCache()
    k = torch.randn(1, 2, 6, 4)
    cache.update(k, k.clone(), 0)
    cache.add_attention(0, torch.tensor([0.0, 1, 2, 3, 4, 5]))
    cache.evict([1, 3])
    assert cache.attn[0].tolist() == [0, 2, 4, 5]
    assert cache.positions.tolist() == [0, 2, 4, 5]
