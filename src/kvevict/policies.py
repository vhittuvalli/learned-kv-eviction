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
from kvevict.offload import Offload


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
QUESTION_MORE_CHECKPOINT = CHECKPOINT_DIR / "scorer_lite_votes_qfirst_more.pt"   # + QMSum, NarrativeQA (Stage 14)
LITE_REAL_CHECKPOINTS = {"longbench": CHECKPOINT_DIR / "scorer_lite_longbench.pt",
                         "both": CHECKPOINT_DIR / "scorer_lite_both.pt"}


@functools.lru_cache(maxsize=4)
def _load_scorer(path):
    from transformers import AutoTokenizer

    from kvevict import learned
    model, ckpt = learned.load(path)
    return model, ckpt, AutoTokenizer.from_pretrained(ckpt["model_name"])


@functools.lru_cache(maxsize=4)
def sentence_end_table(tokenizer):
    """(vocab_size,) bool: does this token end a sentence (., ?, ! or a line break)?"""
    return torch.tensor([any(c in tokenizer.decode([i]) for c in ".?!\n") for i in range(len(tokenizer))])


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

    Options (Stage 14):
      recent_share  keep this share of the budget for the newest tokens (like
                    StreamingLLM's window); the scorer chooses the rest
      sentences     keep whole sentences: rank sentences by their best token
                    (see sentence_scores)
    """

    def __init__(self, budget_tokens, checkpoint=DEFAULT_CHECKPOINT, window=32, slack=0, recent_share=0.0,
                 sentences=False):
        from kvevict.features import ATTENTION_FEATURES, FEATURE_NAMES, VOTE_FEATURES
        self.budget = budget_tokens
        self.slack = min(slack, budget_tokens // 8)
        self.window = max(min(window, budget_tokens // 4), int(recent_share * budget_tokens))
        self.window = min(self.window, max(0, budget_tokens - self.slack - 1))
        self.sentences = sentences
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
        if self.sentences:
            ends = sentence_end_table(self.tokenizer)[cache.token_data["token_id"].long()]
            s = sentence_scores(s, sentence_ids(ends))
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


def pool_last(x, kernel):
    """Max-pool along the last dimension (any leading shape), keeping the length."""
    shape = x.shape
    y = torch.nn.functional.max_pool1d(x.reshape(-1, 1, shape[-1]).float(), kernel, stride=1, padding=kernel // 2)
    return y.reshape(shape)


def hybrid_pick(votes, scores, k, k_snap, kernel=7):
    """Indices of k tokens along the last dimension: the k_snap with the highest
    SnapKV votes (max-pooled over `kernel` neighbors, as in SnapKV), then the
    k - k_snap best of the rest by the learned score. Leading dimensions (e.g.
    layers x heads) are independent choices."""
    snap = torch.topk(pool_last(votes, kernel), k_snap, dim=-1).indices
    rest = scores.float().expand_as(votes).clone()
    rest.scatter_(-1, snap, float("-inf"))
    return torch.cat([snap, torch.topk(rest, k - k_snap, dim=-1).indices], dim=-1)


def sentence_ids(ends, max_len=64):
    """Id of the sentence each token belongs to. A sentence ends at a token for
    which `ends` is true (., ?, ! or a line break); sentences longer than
    max_len tokens are cut into pieces, so one long block can't take the budget."""
    ends = ends.long()
    sid = torch.cumsum(ends, 0) - ends                     # the ending token belongs to its sentence
    starts = torch.full((int(sid.max()) + 1,), len(sid), dtype=torch.long).scatter_reduce(
        0, sid, torch.arange(len(sid)), reduce="amin")
    within = torch.arange(len(sid)) - starts[sid]
    return torch.cumsum((within % max_len == 0).long(), 0) - 1


def sentence_scores(scores, sid):
    """Re-score tokens so top-k keeps WHOLE sentences: sentences are ranked by
    their best token; inside the sentence that is cut off, tokens keep their order."""
    scores = scores.float()
    n_s = int(sid.max()) + 1
    best = torch.full((n_s,), float("-inf")).scatter_reduce(0, sid, scores, reduce="amax")
    rank = torch.empty(n_s)
    rank[torch.argsort(best)] = torch.arange(n_s, dtype=torch.float)
    span = (scores.max() - scores.min()).clamp_min(1e-9)
    return rank[sid] + 0.999 * (scores - scores.min()) / span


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


class SnapKVHeads(SnapKV):
    """SnapKV as in the paper: every layer and key/value head keeps its OWN
    tokens, chosen by that head's votes (summed over its query heads)."""

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.window
        votes = torch.stack([cache.recent_heads[l].sum(0)[:, :older] for l in sorted(cache.recent_heads)]).cpu()
        chosen = torch.topk(pool_last(votes, self.kernel), self.budget - self.slack - self.window, dim=-1).indices
        window = torch.arange(older, n).expand(*chosen.shape[:2], -1)
        cache.keep_per_head(torch.cat([chosen, window], dim=-1))


class H2OHeads(H2O):
    """H2O as in the paper: every layer and key/value head keeps its own heavy hitters."""

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        older = n - self.n_recent
        scores = torch.stack([cache.attn_heads[l][:, :older] for l in sorted(cache.attn_heads)]).cpu()
        n_heavy = self.budget - self.n_recent
        recent = torch.arange(older, n).expand(*scores.shape[:2], -1)
        if n_heavy <= 0:
            cache.keep_per_head(recent)
            return
        cache.keep_per_head(torch.cat([torch.topk(scores, n_heavy, dim=-1).indices, recent], dim=-1))


class HybridHeads(Hybrid):
    """Hybrid with SnapKV's share chosen per layer and head (as SnapKVHeads); the
    learned share uses learned_q's per-token scores, computed when the cache is
    first compressed (all heads still hold the same tokens) and looked up by
    original position afterwards. Tokens added after that (question, answer)
    have no score and are kept by the learned share."""

    def __call__(self, cache, step):
        n = len(cache)
        if n <= self.budget:
            return
        if cache.head_positions is None:
            self.by_pos = torch.full((cache.next_position,), float("inf"))
            self.by_pos[cache.positions] = self.scores(cache).cpu().float()
            head_pos = cache.positions.expand(len(cache.layers), cache.layers[0].keys.shape[1], -1)
        else:
            new = cache.next_position - len(self.by_pos)
            self.by_pos = torch.cat([self.by_pos, torch.full((new,), float("inf"))])
            head_pos = cache.head_positions
        older = n - self.window
        k = self.budget - self.slack - self.window
        votes = torch.stack([cache.recent_heads[l].sum(0)[:, :older] for l in sorted(cache.recent_heads)]).cpu()
        chosen = hybrid_pick(votes, self.by_pos[head_pos[..., :older]], k, round(self.snap_share * k), self.kernel)
        window = torch.arange(older, n).expand(*chosen.shape[:2], -1)
        cache.keep_per_head(torch.cat([chosen, window], dim=-1))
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
    # Stage 14: per-layer, per-head baselines (as in the papers) and options for the learned policies
    "snapkv_heads": SnapKVHeads,
    "h2o_heads": H2OHeads,
    **{f"hybrid_heads_r{int(100 * r)}": (lambda r: lambda budget_tokens: HybridHeads(budget_tokens, snap_share=r))(r)
       for r in (0.25, 0.5, 0.75)},
    "learned_q_more": lambda budget_tokens: Learned(budget_tokens, checkpoint=QUESTION_MORE_CHECKPOINT, slack=32),
    "learned_q_sent": lambda budget_tokens: Learned(budget_tokens, checkpoint=QUESTION_CHECKPOINT, slack=32,
                                                    sentences=True),
    "learned_lite_sent": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_CHECKPOINT, slack=32,
                                                       sentences=True),
    "learned_lite_recent25": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_CHECKPOINT, slack=32,
                                                           recent_share=0.25),
    "learned_lite_recent50": lambda budget_tokens: Learned(budget_tokens, checkpoint=LITE_CHECKPOINT, slack=32,
                                                           recent_share=0.5),
}


# Stage 15: the same policies with offloading -- evicted tokens go to CPU memory and
# the best blocks come back when the question arrives (offload.py). Half the budget
# is kept by the policy, half is filled by recall.
OFFLOAD_BASES = ("streaming_llm", "h2o", "snapkv", "learned_lite", "learned_lite_recent50", "learned_q")
POLICIES.update({f"{n}_offload": (lambda n: lambda budget_tokens: Offload(POLICIES[n], budget_tokens))(n)
                 for n in OFFLOAD_BASES})
# recall gets only a quarter of the budget; the policy keeps the other 75%
POLICIES.update({f"{n}_offload25": (lambda n: lambda budget_tokens: Offload(POLICIES[n], budget_tokens, share=0.25))(n)
                 for n in ("streaming_llm", "learned_lite")})


def policy_factory(name, budget_fraction):
    """Returns make_policy(prompt_len), which builds a policy whose budget is a
    fraction of the prompt length."""
    ctor = POLICIES[name]

    def make_policy(prompt_len):
        return ctor(max(1, int(prompt_len * budget_fraction)))

    return make_policy
