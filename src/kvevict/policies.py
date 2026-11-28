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


import functools
import pathlib

import torch

from kvevict.model import DEFAULT_MODEL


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


class H2O:
    """Heavy-Hitter Oracle: keep recent tokens plus the tokens that have received
    the most attention so far (like LFU).

    Zhang et al., "H2O: Heavy-Hitter Oracle for Efficient Generative Inference
    of Large Language Models" (2023). Simplification: the original evicts
    separately per layer and head; here one decision applies to every layer,
    using attention summed over layers and heads.
    """

    needs_attention = True

    def __init__(self, budget_tokens, recent_fraction=0.5):
        self.budget = budget_tokens
        self.n_recent = max(1, int(budget_tokens * recent_fraction))

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.n_recent                       # candidates: everything but the recent window
        scores = cache.attention_totals()[:older]
        n_heavy = self.budget - self.n_recent
        heavy = torch.topk(scores, n_heavy).indices.cpu() if n_heavy > 0 else torch.empty(0, dtype=torch.long)
        recent = torch.arange(older, n)
        cache.keep(torch.cat([heavy, recent]))


class SnapKV:
    """Keep the tokens that the newest queries (the "observation window") attend to.

    Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation" (2024).
    After the prompt is read, the last `window` tokens (usually the question)
    vote with their attention for which earlier tokens matter. Votes are
    max-pooled over neighbors so whole phrases are kept (e.g. every digit of a
    number), not single tokens.

    Simplifications: one decision for all layers (votes summed over layers and
    heads); the paper only compresses the prompt, so during generation we
    re-apply the same rule with the newest 32 queries whenever the cache is
    over budget.

    Only the newest queries' attention is computed (needs_attention = "recent"),
    as in the paper, so reading the prompt is about as fast as without tracking.
    `slack` batches evictions exactly as for Learned (see there), for a fair
    speed comparison ("snapkv_batched").
    """

    needs_attention = "recent"

    def __init__(self, budget_tokens, window=32, kernel=7, slack=0):
        self.budget = budget_tokens
        self.window = min(window, budget_tokens // 2)
        self.kernel = kernel
        self.slack = min(slack, budget_tokens // 8)

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.window
        votes = cache.recent_attention()[:older]
        votes = torch.nn.functional.max_pool1d(votes[None, None], self.kernel, stride=1,
                                               padding=self.kernel // 2)[0, 0]
        chosen = torch.topk(votes, self.budget - self.slack - self.window).indices.cpu()
        cache.keep(torch.cat([chosen, torch.arange(older, n)]))


CHECKPOINT_DIR = pathlib.Path(__file__).resolve().parents[2] / "checkpoints" / DEFAULT_MODEL.split("/")[-1]
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "scorer.pt"
LITE_CHECKPOINT = CHECKPOINT_DIR / "scorer_lite.pt"      # trained without attention features
# lite scorers trained on real LongBench documents (train_policy.py --lite --data ...)
# lite + SnapKV-style question votes, trained on question_first telemetry
# (train_policy.py --lite --votes --data qfirst)
QUESTION_CHECKPOINT = CHECKPOINT_DIR / "scorer_lite_votes_qfirst.pt"
LITE_REAL_CHECKPOINTS = {"longbench": CHECKPOINT_DIR / "scorer_lite_longbench.pt",
                         "both": CHECKPOINT_DIR / "scorer_lite_both.pt"}


@functools.lru_cache(maxsize=4)
def _load_scorer(path):
    from transformers import AutoTokenizer

    from kvevict import learned
    model, ckpt = learned.load(path)
    return model, ckpt, AutoTokenizer.from_pretrained(ckpt["model_name"])


class Learned:
    """Keep the tokens a trained scorer predicts will matter most (scripts/train_policy.py).

    Each cached token is described by the features in features.py; the scorer
    (trained on attention telemetry: what the question + answer later looked
    at) turns them into an importance score. Scores are max-pooled over
    neighbors (if the checkpoint says so) to keep whole facts. Like SnapKV,
    the newest tokens are always kept, so text that has only just been read
    (e.g. the question) is never thrown away before it can be judged.

    Attention is only tracked if the scorer uses attention features; a scorer
    trained without them (LITE_CHECKPOINT) runs on the fast attention path.

    BATCHED EVICTION (`slack`): scoring the whole cache to drop a single token
    after every generated token is wasteful. With slack > 0, whenever the cache
    goes over budget the policy evicts down to (budget - slack), so the next
    `slack` tokens fit without calling the scorer again. The budget stays a
    hard cap: the cache never holds more than `budget` tokens. The slack is at
    most 1/8 of the budget, so small budgets keep most of their room.
    """

    def __init__(self, budget_tokens, checkpoint=DEFAULT_CHECKPOINT, window=32, slack=0):
        from kvevict.features import ATTENTION_FEATURES, FEATURE_NAMES, VOTE_FEATURES
        self.budget = budget_tokens
        self.window = min(window, budget_tokens // 4)
        self.slack = min(slack, budget_tokens // 8)
        self.n_evictions = 0
        self.model, ckpt, self.tokenizer = _load_scorer(str(checkpoint))
        self.pool = ckpt.get("pool", 1)
        used = {FEATURE_NAMES[i] for i in self.model.config["columns"]}
        used_attention = used & set(ATTENTION_FEATURES)
        # votes only -> the cheap recent-only tracking; any other attention feature -> full tracking
        self.needs_attention = ("recent" if used_attention and used_attention <= set(VOTE_FEATURES)
                                else bool(used_attention))

    def scores(self, cache):
        from kvevict.features import token_features
        with torch.no_grad():
            s = self.model(token_features(cache, self.tokenizer))
        if self.pool > 1:
            s = torch.nn.functional.max_pool1d(s[None, None], self.pool, stride=1, padding=self.pool // 2)[0, 0]
        return s

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.window
        target = self.budget - self.slack
        chosen = torch.topk(self.scores(cache)[:older], target - self.window).indices
        cache.keep(torch.cat([chosen, torch.arange(older, n)]))
        self.n_evictions += 1


def hybrid_pick(votes, scores, k, k_snap, kernel=7):
    """Indices of k tokens: the k_snap with the highest SnapKV votes (max-pooled
    over `kernel` neighbors, as in SnapKV), then the k - k_snap best of the rest
    by the learned score."""
    votes = torch.nn.functional.max_pool1d(votes[None, None].float(), kernel, stride=1,
                                           padding=kernel // 2)[0, 0]
    snap = torch.topk(votes, k_snap).indices
    rest = scores.clone().float()
    rest[snap] = float("-inf")
    return torch.cat([snap, torch.topk(rest, k - k_snap).indices])


class Hybrid(Learned):
    """learned_q + SnapKV: a share `snap_share` of the evictable budget goes to
    SnapKV's top picks, the rest to the learned scorer's. snap_share = 0 is
    learned_q, 1 is SnapKV (with learned_q's window and slack).

    Both read the same recent-only attention, so this costs the same as learned_q."""

    def __init__(self, budget_tokens, snap_share, checkpoint=None, window=32, slack=32, kernel=7):
        super().__init__(budget_tokens, checkpoint=checkpoint or QUESTION_CHECKPOINT, window=window, slack=slack)
        assert self.needs_attention == "recent", "the hybrid needs a scorer that reads the SnapKV votes"
        self.snap_share, self.kernel = snap_share, kernel

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.window
        k = self.budget - self.slack - self.window
        votes = cache.recent_attention()[:older].cpu()
        chosen = hybrid_pick(votes, self.scores(cache)[:older].cpu(), k, round(self.snap_share * k), self.kernel)
        cache.keep(torch.cat([chosen, torch.arange(older, n)]))
        self.n_evictions += 1


POLICIES = {
    "full": full_cache,
    "sliding_window": SlidingWindow,
    "streaming_llm": StreamingLLM,
    "h2o": H2O,
    "snapkv": SnapKV,
    "snapkv_batched": lambda budget_tokens: SnapKV(budget_tokens, slack=32),
    "learned": Learned,
    "learned_lite": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_CHECKPOINT, slack=32),
    "learned_lite_unbatched": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_CHECKPOINT),
    "learned_lite_longbench": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_REAL_CHECKPOINTS["longbench"],
                                                            slack=32),
    "learned_q": lambda budget_tokens: Learned(budget_tokens, checkpoint=QUESTION_CHECKPOINT, slack=32),
    "learned_lite_both": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_REAL_CHECKPOINTS["both"], slack=32),
    # learned_q + SnapKV, with this share of the budget for SnapKV's picks (Stage 14)
    **{f"hybrid_r{int(100 * r)}": (lambda r: lambda budget_tokens: Hybrid(budget_tokens, snap_share=r))(r)
       for r in (0.25, 0.5, 0.75)},
}


def policy_factory(name, budget_fraction):
    """Returns make_policy(prompt_len), which builds a policy whose budget is a
    fraction of the prompt length."""
    ctor = POLICIES[name]

    def make_policy(prompt_len):
        return ctor(max(1, int(prompt_len * budget_fraction)))

    return make_policy
