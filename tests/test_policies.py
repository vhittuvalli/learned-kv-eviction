"""Unit tests for eviction policies, using a small fake cache (no model needed)."""
import torch

from kvevict.cache import EvictableCache
from kvevict.policies import SlidingWindow, StreamingLLM


def fake_cache(n_tokens, n_layers=2):
    cache = EvictableCache()
    for layer in range(n_layers):
        k = torch.randn(1, 2, n_tokens, 4)
        cache.update(k, k.clone(), layer)
    return cache


def test_sliding_window_keeps_newest():
    cache = fake_cache(20)
    SlidingWindow(8)(cache, 0)
    assert cache.positions.tolist() == list(range(12, 20))
    assert all(layer.keys.shape[2] == 8 for layer in cache.layers)


def test_streaming_llm_keeps_sink_and_newest():
    cache = fake_cache(20)
    StreamingLLM(8, n_sink=4)(cache, 0)
    assert cache.positions.tolist() == [0, 1, 2, 3, 16, 17, 18, 19]


def test_under_budget_does_nothing():
    cache = fake_cache(5)
    SlidingWindow(8)(cache, 0)
    StreamingLLM(8)(cache, 0)
    assert cache.positions.tolist() == list(range(5))
    assert cache.n_evicted == 0
