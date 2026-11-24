"""Checks for per-token data stored on the cache (token ids, surprisal)."""
import pytest
import torch

from kvevict.cache import EvictableCache
from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model

PROMPT = "The vault code is 7731. Write one sentence about the ocean."


@pytest.fixture(scope="module")
def lm():
    return load_model(dtype=torch.float32)


@pytest.fixture(scope="module")
def prompt(lm):
    return chat_prompt(lm, PROMPT)


def reference(lm, prompt, generated):
    """Token ids and surprisal computed directly from one forward pass over everything."""
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids[0].tolist() + generated
    t = torch.tensor([ids], device=lm.device)
    with torch.no_grad():
        logp = torch.log_softmax(lm.model(t).logits[0].float(), -1).cpu()
    s = torch.zeros(len(ids))
    s[1:] = -logp[:-1].gather(1, torch.tensor(ids[1:])[:, None]).squeeze(1)
    return ids, s


@pytest.mark.parametrize("split", [None, 20])
def test_token_ids_and_surprisal_are_correct(lm, prompt, split):
    _, cache, gen_ids, _ = generate(lm, prompt, max_new_tokens=10, return_logits=True, compress_before=split)
    fed = gen_ids[:-1]                        # the last generated token is never fed back in
    ids, surprisal = reference(lm, prompt, fed)
    assert cache.token_data["token_id"].tolist() == ids
    assert len(cache.token_data["surprisal"]) == len(cache)
    assert torch.allclose(cache.token_data["surprisal"], surprisal, atol=1e-3)


def test_token_data_follows_evictions():
    cache = EvictableCache()
    k = torch.randn(1, 2, 5, 4)
    cache.update(k, k.clone(), 0)
    cache.add_token_data(token_id=[10, 11, 12, 13, 14], surprisal=[0.0, 1, 2, 3, 4])
    cache.evict([0, 2])
    assert cache.token_data["token_id"].tolist() == [11, 13, 14]
    assert cache.token_data["surprisal"].tolist() == [1, 3, 4]
