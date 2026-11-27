"""Features describing each cached token, using only what is known right now.

The learned policy scores tokens from these features. The same function is
used to build training data (telemetry.py) and inside the policy, so training
and real use always see identical inputs.

Requires token data recorded (cache.token_data, done by the generation loop).
The attention features need attention tracking (cache.attn / cache.recent_attn);
without it they are 0, which is fine for a scorer trained without them.
"""
import functools
import string

import torch
import torch.nn.functional as F

FEATURE_NAMES = [
    # where the token is
    "rel_position",        # 0 = start of everything seen so far, 1 = newest
    "log_age",             # log(1 + tokens since it was read)
    "is_sink",             # one of the first 4 tokens (attention sink)
    # attention it has received
    "log_attn_total",      # H2O-style total, all layers
    "attn_per_query",      # total / number of later tokens that could look at it
    "attn_early",          # per-query attention from the first third of layers
    "attn_middle",
    "attn_late",
    "log_recent_votes",    # SnapKV-style: attention from the newest 32 queries
    "recent_votes_pooled", # ... max over +-3 neighbors
    # how unexpected it was
    "surprisal",           # -log P(token | everything before it)
    "surprisal_pooled",    # max surprisal over +-3 neighbors (catches whole phrases)
    # size of its stored notes
    "key_norm",
    "value_norm",
    # what kind of token it is
    "is_digit",
    "is_punct",
    "is_capitalized",
    "starts_word",
    "is_special",          # chat-template formatting token
    "n_chars",
]
N_FEATURES = len(FEATURE_NAMES)
ATTENTION_FEATURES = ["log_attn_total", "attn_per_query", "attn_early", "attn_middle", "attn_late",
                      "log_recent_votes", "recent_votes_pooled"]
# the SnapKV-style votes need only the newest queries' attention (cheap "recent-only" tracking)
VOTE_FEATURES = ["log_recent_votes", "recent_votes_pooled"]
POOL = 7


@functools.lru_cache(maxsize=4)
def vocab_table(tokenizer):
    """Per-vocabulary-entry features: (vocab_size, 6) tensor."""
    special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder.keys())
    rows = []
    for i in range(len(tokenizer)):
        text = tokenizer.decode([i])
        core = text.strip()
        rows.append([
            float(bool(core) and core.isdigit()),
            float(bool(core) and all(c in string.punctuation for c in core)),
            float(bool(core) and core[0].isupper()),
            float(text[:1].isspace()),
            float(i in special),
            float(len(core)),
        ])
    return torch.tensor(rows)


def _pool(x):
    return F.max_pool1d(x[None, None], POOL, stride=1, padding=POOL // 2)[0, 0]


def token_features(cache, tokenizer):
    """(n_cached, N_FEATURES) float tensor on the CPU."""
    pos = cache.positions.float()
    now = float(cache.next_position)
    n_seen = (now - pos).clamp(min=1)                       # later tokens that could attend to it

    layers = range(len(cache.layers))
    if cache.attn:
        per_layer = torch.stack([cache.attn[l].float().cpu() for l in sorted(cache.attn)])  # (L, n)
        recent = cache.recent_attention().float().cpu()
    else:                                                    # attention not tracked
        per_layer = torch.zeros(3, len(pos))
        recent = torch.zeros(len(pos))
    thirds = torch.tensor_split(per_layer, 3)
    total = per_layer.sum(0)

    keys = torch.stack([cache.layers[l].keys[0].float().norm(dim=-1).mean(0).cpu() for l in layers])
    values = torch.stack([cache.layers[l].values[0].float().norm(dim=-1).mean(0).cpu() for l in layers])

    surprisal = cache.token_data["surprisal"].float()
    vocab = vocab_table(tokenizer)[cache.token_data["token_id"].long()]

    cols = [
        pos / now,
        torch.log1p(now - pos),
        (pos < 4).float(),
        torch.log1p(total),
        total / n_seen,
        thirds[0].sum(0) / n_seen,
        thirds[1].sum(0) / n_seen,
        thirds[2].sum(0) / n_seen,
        torch.log1p(recent),
        _pool(torch.log1p(recent)),
        surprisal,
        _pool(surprisal),
        keys.mean(0),
        values.mean(0),
    ]
    out = torch.cat([torch.stack(cols, dim=1), vocab], dim=1)
    assert out.shape[1] == N_FEATURES
    return out
