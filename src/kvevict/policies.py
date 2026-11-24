"""Eviction policies: they decide WHICH tokens to evict (cache.py does the deleting).

A policy is created for one prompt with a token budget, and is then called
as policy(cache, step) after every generation step. It may call
cache.evict(...) to get the cache back under budget.

Each entry in POLICIES maps a name to a constructor: f(budget_tokens) -> policy
(or None, meaning never evict).

Policies that need attention scores set `needs_attention = True`; the
generation loop then records how much attention each cached token receives
(see attention.py) and stores it on the cache.
"""


import torch


def full_cache(budget_tokens):
    """Baseline: never evict anything."""
    return None


class SlidingWindow:
    """Keep only the most recent `budget` tokens (like LRU)."""

    needs_attention = False

    def __init__(self, budget_tokens):
        self.budget = budget_tokens

    def __call__(self, cache, step):
        n = len(cache)
        if n > self.budget:
            cache.keep(range(n - self.budget, n))


class StreamingLLM:
    """Keep the first `n_sink` tokens (the attention sink) plus the most recent ones.

    Xiao et al., "Efficient Streaming Language Models with Attention Sinks" (2023).
    """

    needs_attention = False

    def __init__(self, budget_tokens, n_sink=4):
        self.budget = budget_tokens
        self.n_sink = min(n_sink, budget_tokens)

    def __call__(self, cache, step):
        n = len(cache)
        if n > self.budget:
            n_recent = self.budget - self.n_sink
            cache.keep(list(range(self.n_sink)) + list(range(n - n_recent, n)))


POLICIES = {
    "full": full_cache,
    "sliding_window": SlidingWindow,
    "streaming_llm": StreamingLLM,
}


def policy_factory(name, budget_fraction):
    """Returns make_policy(prompt_len), which builds a policy whose budget is a
    fraction of the prompt length."""
    ctor = POLICIES[name]

    def make_policy(prompt_len):
        return ctor(max(1, int(prompt_len * budget_fraction)))

    return make_policy
