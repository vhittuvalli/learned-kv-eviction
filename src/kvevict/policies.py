"""Eviction policies: they decide WHICH tokens to evict (cache.py does the deleting).

A policy is created for one prompt with a token budget, and is then called
as policy(cache, step) after every generation step. It may call
cache.evict(...) to get the cache back under budget.

Each entry in POLICIES maps a name to a constructor: f(budget_tokens) -> policy
(or None, meaning never evict).
"""


def full_cache(budget_tokens):
    """Baseline: never evict anything."""
    return None


POLICIES = {
    "full": full_cache,
}


def policy_factory(name, budget_fraction):
    """Returns make_policy(prompt_len), which builds a policy whose budget is a
    fraction of the prompt length."""
    ctor = POLICIES[name]

    def make_policy(prompt_len):
        return ctor(max(1, int(prompt_len * budget_fraction)))

    return make_policy
