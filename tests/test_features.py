"""Checks for token features."""
import pytest
import torch

from kvevict.features import FEATURE_NAMES, N_FEATURES, token_features
from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model


@pytest.fixture(scope="module")
def lm():
    return load_model()


def test_features_shape_and_values(lm):
    prompt = chat_prompt(lm, "The vault code is 7731. Remember it, Alice.")
    _, cache = generate(lm, prompt, max_new_tokens=5, track_attention=True)
    X = token_features(cache, lm.tokenizer)
    f = {name: X[:, i] for i, name in enumerate(FEATURE_NAMES)}

    assert X.shape == (len(cache), N_FEATURES)
    assert torch.isfinite(X).all()
    assert f["is_sink"][:4].tolist() == [1, 1, 1, 1] and f["is_sink"][4:].sum() == 0
    assert (f["rel_position"][1:] > f["rel_position"][:-1]).all()   # increases along the text

    words = [lm.tokenizer.decode([t]) for t in cache.token_data["token_id"].tolist()]
    digits = [i for i, w in enumerate(words) if w.strip().isdigit()]
    assert digits and (f["is_digit"][digits] == 1).all()
    i_alice = next(i for i, w in enumerate(words) if w.strip() == "Alice")
    assert f["is_capitalized"][i_alice] == 1 and f["starts_word"][i_alice] == 1
    i_dot = words.index(".")
    assert f["is_punct"][i_dot] == 1
    assert f["is_special"][words.index("<|im_start|>")] == 1


def test_features_follow_evictions(lm):
    prompt = chat_prompt(lm, "The vault code is 7731. Remember it.")

    def evict_some(cache, step):
        if step == 0:
            cache.evict([5, 6, 7])

    _, cache = generate(lm, prompt, max_new_tokens=3, policy=evict_some, track_attention=True)
    X = token_features(cache, lm.tokenizer)
    assert X.shape[0] == len(cache)
    assert torch.isfinite(X).all()


def test_features_without_attention_tracking_zero_only_the_attention_columns(lm):
    from kvevict.features import ATTENTION_FEATURES, FEATURE_NAMES, token_features
    from kvevict.generate import chat_prompt, generate
    prompt = chat_prompt(lm, "The access code is BA47-2391. Remember it.")
    _, tracked = generate(lm, prompt, max_new_tokens=1, track_attention=True)
    _, plain = generate(lm, prompt, max_new_tokens=1)
    a, b = token_features(tracked, lm.tokenizer), token_features(plain, lm.tokenizer)
    att = [FEATURE_NAMES.index(n) for n in ATTENTION_FEATURES]
    rest = [i for i in range(len(FEATURE_NAMES)) if i not in att]
    assert (b[:, att] == 0).all() and a[:, att].abs().sum() > 0
    assert torch.allclose(a[:, rest], b[:, rest], atol=1e-2)
