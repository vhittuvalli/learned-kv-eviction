"""Unit tests for eviction policies, using a small fake cache (no model needed)."""
import torch

from kvevict.cache import EvictableCache
from kvevict.policies import H2O, SlidingWindow, SnapKV, StreamingLLM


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


def test_h2o_keeps_heavy_hitters_and_recent():
    cache = fake_cache(20)
    received = torch.zeros(20)
    received[[0, 5, 9]] = torch.tensor([10.0, 8.0, 6.0])   # the heavy hitters
    received[7] = 1.0
    for layer in range(2):
        cache.add_attention(layer, received)
    H2O(8, recent_fraction=0.5)(cache, 0)                  # 4 heavy + 4 recent
    assert cache.positions.tolist() == [0, 5, 7, 9, 16, 17, 18, 19]


def test_snapkv_keeps_what_the_window_looks_at_plus_neighbors():
    cache = fake_cache(40)
    recent = torch.zeros(4, 40)
    recent[:, 10] = 5.0                      # the newest queries all look at token 10
    for layer in range(2):
        cache.add_attention(layer, torch.zeros(40), recent_rows=recent)
    SnapKV(16, window=8, kernel=7)(cache, 0)   # 8 chosen + 8 window
    kept = cache.positions.tolist()
    assert kept[-8:] == list(range(32, 40))            # observation window
    assert {7, 8, 9, 10, 11, 12, 13} <= set(kept[:8])  # token 10 and its neighbors (pool width 7)
