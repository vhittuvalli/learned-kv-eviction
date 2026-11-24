"""Helpers for inspecting a KV cache.

A cache has one entry per layer. Each layer stores:
    keys:   tensor of shape (batch, kv_heads, tokens, head_dim)
    values: tensor of the same shape
"""


def layer_kv(cache, i):
    """(keys, values) for layer i, across transformers versions."""
    if hasattr(cache, "layers"):
        return cache.layers[i].keys, cache.layers[i].values
    return cache[i]


def n_layers(cache):
    return len(cache.layers) if hasattr(cache, "layers") else len(cache)


def cache_len(cache):
    """Number of tokens currently stored (same for every layer for now)."""
    return layer_kv(cache, 0)[0].shape[2]


def cache_bytes(cache):
    total = 0
    for i in range(n_layers(cache)):
        k, v = layer_kv(cache, i)
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total
