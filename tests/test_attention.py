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
        expected_recent = out.attentions[layer][0].sum(dim=0)[-32:]   # rows of the last 32 queries
        assert torch.allclose(cache.recent_attn[layer], expected_recent, atol=1e-4), f"recent, layer {layer}"

    # also check chunking: tiny chunks must give the same answer
    old = attention.CHUNK
    try:
        attention.CHUNK = 7
        _, cache_small = generate(lm, prompt, max_new_tokens=1, track_attention=True)
    finally:
        attention.CHUNK = old
    for layer in cache.attn:
        assert torch.allclose(cache.attn[layer], cache_small.attn[layer], atol=1e-4)
        assert torch.allclose(cache.recent_attn[layer], cache_small.recent_attn[layer], atol=1e-5)


def test_attention_stays_aligned_after_eviction():
    cache = EvictableCache()
    k = torch.randn(1, 2, 6, 4)
    cache.update(k, k.clone(), 0)
    received = torch.tensor([0.0, 1, 2, 3, 4, 5])
    cache.add_attention(0, received, recent_rows=received[None].repeat(2, 1))
    cache.evict([1, 3])
    assert cache.attn[0].tolist() == [0, 2, 4, 5]
    assert cache.recent_attn[0].tolist() == [[0, 2, 4, 5]] * 2
    assert cache.positions.tolist() == [0, 2, 4, 5]


def test_recent_rows_keep_only_newest_queries():
    cache = EvictableCache()
    k = torch.randn(1, 2, 3, 4)
    cache.update(k, k.clone(), 0)
    cache.add_attention(0, torch.ones(3), recent_rows=torch.ones(30, 3), max_recent=32)
    cache.update(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4), 0)   # one new token
    cache.add_attention(0, torch.ones(4), recent_rows=torch.full((5, 4), 2.0), max_recent=32)
    rows = cache.recent_attn[0]
    assert rows.shape == (32, 4)          # oldest 3 rows dropped
    assert rows[:27, 3].sum() == 0        # older queries never saw the new token
    assert (rows[27:] == 2).all()


def test_recent_only_tracking_gives_the_same_snapkv_votes(lm, prompt):
    """SnapKV only needs the newest queries' attention; the cheap mode must give the same votes."""
    from kvevict import attention
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    votes = []
    for recent_only in (False, True):
        cache = EvictableCache()
        with attention.track(cache, recent_only=recent_only):
            out = lm.model(ids, cache=cache, use_cache=True)
            for _ in range(3):                                    # a few decode steps too
                nxt = out.logits[0, -1].argmax().view(1, 1)
                pos = torch.tensor([[cache.next_position]], device=lm.device)
                out = lm.model(nxt, cache=cache, position_ids=pos, use_cache=True)
        votes.append(cache.recent_attention())
    assert torch.allclose(votes[0], votes[1], atol=1e-5)


def test_per_head_attention_adds_up_to_the_shared_totals(lm, prompt):
    from kvevict import attention
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    cache = EvictableCache()
    with attention.track(cache):
        lm.model(ids, cache=cache, use_cache=True)
    for layer in cache.attn:
        assert cache.attn_heads[layer].shape[0] == cache.layers[layer].keys.shape[1]
        assert torch.allclose(cache.attn_heads[layer].sum(0), cache.attn[layer], atol=1e-3)
        assert torch.allclose(cache.recent_heads[layer].sum(1), cache.recent_attn[layer], atol=1e-4)
