"""Offloading (offload.py): evicted tokens go to CPU memory and can come back."""
import pytest
import torch

from kvevict import policies
from kvevict.cache import EvictableCache
from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model
from kvevict.offload import Offload, OffloadStore

LAYERS, HEADS, DIM = 2, 2, 8


def fake_cache(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    cache = EvictableCache()
    for layer in range(LAYERS):
        k = torch.randn(1, HEADS, n, DIM, generator=g)
        cache.update(k, k + 100, layer)        # values = keys + 100, to tell them apart
    cache.add_token_data(token_id=torch.arange(n))
    return cache


def test_offloaded_tokens_come_back_exactly_and_in_order():
    cache = fake_cache(40)
    original = [layer.keys.clone() for layer in cache.layers]
    cache.offload = OffloadStore(block=8)
    cache.keep(list(range(5)) + list(range(30, 40)))
    assert len(cache) == 15 and len(cache.offload) == 25
    queries = {layer: torch.randn(1, HEADS, 3, DIM) for layer in range(LAYERS)}
    assert cache.offload.recall(cache, queries, room=1000) == 25
    assert cache.positions.tolist() == list(range(40))
    assert cache.token_data["token_id"].tolist() == list(range(40))
    for layer, ref in zip(cache.layers, original):
        assert torch.equal(layer.keys, ref)
        assert torch.equal(layer.values, ref + 100)


def test_recall_picks_the_block_the_query_points_at():
    cache = fake_cache(64)
    target = torch.zeros(DIM)
    target[0] = 1.0
    for layer in cache.layers:                       # tokens 40-47 have a key pointing along dim 0
        layer.keys[0, :, 40:48] = 20 * target
    cache.offload = OffloadStore(block=8)
    cache.keep(list(range(8)))                       # offload tokens 8-63 (7 blocks)
    queries = {layer: target.expand(1, HEADS, 2, DIM).clone() for layer in range(LAYERS)}
    assert cache.offload.recall(cache, queries, room=8) == 8
    assert cache.positions.tolist() == list(range(8)) + list(range(40, 48))


def test_recall_respects_room_and_never_returns_a_block_twice():
    cache = fake_cache(64)
    cache.offload = OffloadStore(block=16)
    cache.keep(list(range(8)))                       # 56 offloaded: blocks of 16, 16, 16, 8
    queries = {layer: torch.randn(1, HEADS, 2, DIM) for layer in range(LAYERS)}
    got = cache.offload.recall(cache, queries, room=20)
    assert got <= 20 and len(cache) == 8 + got
    again = cache.offload.recall(cache, queries, room=1000)
    assert got + again == 56
    assert cache.positions.tolist() == list(range(64))


def test_truncate_undoes_reading_tokens():
    cache = fake_cache(20)
    k = torch.randn(1, HEADS, 5, DIM)
    for layer in range(LAYERS):
        cache.update(k, k, layer)
    cache.truncate(5)
    assert len(cache) == 20 and cache.next_position == 20
    assert all(layer.keys.shape[-2] == 20 for layer in cache.layers)


@pytest.fixture(scope="module")
def lm():
    return load_model(dtype=torch.float32)


def test_recalling_everything_matches_the_full_cache(lm):
    """Offload most of the document, then recall all of it: the answer must be the
    same as with nothing evicted."""
    text = "The vault code is 7351. " + "The weather was calm and the sea was quiet. " * 20
    prompt = chat_prompt(lm, text + "What is the vault code?")
    split = len(lm.tokenizer(chat_prompt(lm, text)).input_ids) - 8
    _, _, ref, _ = generate(lm, prompt, max_new_tokens=12, return_logits=True)
    policy = Offload(policies.StreamingLLM, budget_tokens=10_000, share=1 - 32 / 10_000)  # keeps 32, recalls the rest
    _, cache, ours, _ = generate(lm, prompt, max_new_tokens=12, policy=policy, return_logits=True,
                                 compress_before=split)
    assert cache.offload.stats["offloaded"] > 100
    assert cache.offload.stats["recalled"] == cache.offload.stats["offloaded"]
    assert ours == ref


@pytest.mark.parametrize("name", [f"{n}_offload" for n in ("streaming_llm", "learned_lite", "snapkv")])
def test_offload_policies_stay_within_budget(lm, name):
    text = "The vault code is 7351. " + "The weather was calm and the sea was quiet. " * 40
    prompt = chat_prompt(lm, text + "What is the vault code?")
    split = len(lm.tokenizer(chat_prompt(lm, text)).input_ids) - 8
    budget = split // 4
    policy = policies.POLICIES[name](budget)
    seen = []
    _, cache = generate(lm, prompt, max_new_tokens=20, policy=policy, compress_before=split,
                        on_step=lambda step, tok, c: seen.append(len(c)))
    assert max(seen) <= budget
    assert cache.offload.stats["recalled"] > 0
