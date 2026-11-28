"""Checks for the learned scorer and the Learned policy."""
import numpy as np
import pytest
import torch

from kvevict import learned
from kvevict.features import N_FEATURES
from kvevict.generate import chat_prompt, generate
from kvevict.model import load_model
from kvevict.offline import attention_recall, fact_survival, pool_by_doc
from kvevict.policies import Learned


def synthetic(n_docs=20, n=200, seed=0):
    """Fake telemetry where importance depends nonlinearly on two features."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_docs * n, N_FEATURES)).astype(np.float32)
    label = np.exp(2 * X[:, 0]) * (X[:, 1] > 0)
    doc = np.repeat(np.arange(n_docs), n)
    return X, label.astype(np.float32), doc


def test_pool_by_doc_stays_inside_each_document():
    score = np.array([0, 0, 9, 0, 0, 5, 0], np.float32)
    doc = np.array([0, 0, 0, 1, 1, 1, 1])
    assert pool_by_doc(score, doc, 3).tolist() == [0, 9, 9, 0, 5, 5, 5]   # no leak across docs


def test_fact_survival_counts_a_fact_only_if_all_its_tokens_are_kept():
    d = {"doc": np.zeros(10, int), "answer_of": np.array([-1] * 6 + [0, 0, 1, -1])}
    score = np.array([0, 0, 0, 0, 0, 0, 9, 1, 8, 0], np.float32)     # keep top 2: tokens 6 and 8
    assert fact_survival(d, score, 0.2) == 0.5                        # fact 1 kept, fact 0 lost a token


@pytest.mark.parametrize("target", learned.TARGETS)
def test_training_recovers_a_planted_rule(target):
    X, label, doc = synthetic()
    model = learned.train(X, label, doc, target=target, epochs=10, batch=128)
    Xt, lt, _ = synthetic(n_docs=2, seed=1)
    pred = learned.predict(model, Xt)
    top = lt > np.quantile(lt, 0.9)
    assert pred[top].mean() > pred[~top].mean() + 2 * pred.std() / 3


def test_save_and_load_give_identical_scores(tmp_path):
    X, label, doc = synthetic(n_docs=3)
    model = learned.train(X, label, doc, epochs=1)
    learned.save(model, tmp_path / "s.pt", pool=7)
    loaded, ckpt = learned.load(tmp_path / "s.pt")
    assert ckpt["pool"] == 7 and loaded.config == model.config
    assert np.array_equal(learned.predict(model, X), learned.predict(loaded, X))


@pytest.fixture(scope="module")
def lm():
    return load_model()


def test_learned_policy_respects_budget_and_keeps_newest(lm, tmp_path):
    X, label, doc = synthetic(n_docs=3)
    path = tmp_path / "s.pt"
    learned.save(learned.train(X, label, doc, epochs=1), path, pool=7, model_name=lm.name)
    prompt = chat_prompt(lm, "Here is a long story. " * 40 + "Summarize it.")
    split = len(lm.tokenizer(prompt).input_ids) - 10
    policy = Learned(int(split * 0.25), checkpoint=path)
    seen = []

    def check(step, token, cache):
        seen.append(len(cache))
        newest = cache.next_position - 1
        assert cache.positions[-policy.window:].tolist() == list(range(newest - policy.window + 1, newest + 1))

    generate(lm, prompt, max_new_tokens=5, policy=policy, on_step=check, compress_before=split)
    assert seen and max(seen) <= policy.budget
    assert torch.equal(torch.tensor(seen), torch.full((len(seen),), policy.budget))


def test_scorer_on_a_feature_subset_ignores_other_columns():
    X, label, doc = synthetic(n_docs=3)
    model = learned.train(X, label, doc, epochs=1, columns=[0, 1, 5])
    X2 = X.copy()
    X2[:, [2, 3, 4]] = 123.0
    assert np.array_equal(learned.predict(model, X), learned.predict(model, X2))


def test_scorer_without_attention_features_turns_tracking_off(lm, tmp_path):
    from kvevict.features import ATTENTION_FEATURES, FEATURE_NAMES
    X, label, doc = synthetic(n_docs=3)
    cols = [i for i, n in enumerate(FEATURE_NAMES) if n not in ATTENTION_FEATURES]
    path = tmp_path / "lite.pt"
    learned.save(learned.train(X, label, doc, epochs=1, columns=cols), path, pool=7, model_name=lm.name)
    prompt = chat_prompt(lm, "Here is a long story. " * 40 + "Summarize it.")
    split = len(lm.tokenizer(prompt).input_ids) - 10
    policy = Learned(int(split * 0.25), checkpoint=path)
    assert not policy.needs_attention
    _, cache = generate(lm, prompt, max_new_tokens=3, policy=policy, compress_before=split)
    assert not cache.attn and len(cache) == policy.budget


def test_batched_eviction_stays_under_budget_and_scores_rarely(lm, tmp_path):
    X, label, doc = synthetic(n_docs=3)
    path = tmp_path / "s.pt"
    learned.save(learned.train(X, label, doc, epochs=1), path, pool=7, model_name=lm.name)
    prompt = chat_prompt(lm, "Here is a long story. " * 80 + "Summarize it.")
    split = len(lm.tokenizer(prompt).input_ids) - 10
    sizes = {}
    for slack in (0, 32):
        policy = Learned(int(split * 0.5), checkpoint=path, slack=slack)
        seen = []
        generate(lm, prompt, max_new_tokens=40, policy=policy, compress_before=split,
                 on_step=lambda step, token, cache: seen.append(len(cache)))
        assert max(seen) <= policy.budget
        sizes[slack] = (policy.n_evictions, len(seen))
    (every, n0), (batched, n1) = sizes[0], sizes[32]
    assert every >= n0 and batched <= 3, (sizes, "batched should score about once per `slack` tokens")


def test_context_neighbors_never_cross_documents():
    model = learned.Scorer(1, columns=[0], context=1)
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    z = model.inputs(x, doc=np.array([0, 0, 1, 1]))          # columns: self, token before, token after
    assert z.tolist() == [[1, 0, 2], [2, 1, 0], [3, 0, 4], [4, 3, 0]]


def test_context_scorer_learns_a_rule_about_the_previous_token():
    """Importance is set by the PREVIOUS token's feature: impossible without context."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, N_FEATURES)).astype(np.float32)
    doc = np.repeat(np.arange(20), 200)
    label = np.zeros(4000, np.float32)
    label[1:] = (X[:-1, 0] > 1) * 10.0
    label[np.r_[0, np.where(np.diff(doc))[0] + 1]] = 0        # first token of a doc has no predecessor
    survival = {}
    for context in (0, 1):
        model = learned.train(X, label, doc, target="log", context=context, epochs=10, batch=128)
        survival[context] = fact_survival({"doc": doc, "answer_of": np.where(label > 0, 0, -1)},
                                          learned.predict(model, X, doc), 0.2)
    assert survival[1] > 0.9 and survival[0] < 0.5


def test_attention_recall_ignores_sinks_and_measures_kept_label_mass():
    d = {"doc": np.zeros(20, int), "label_max": np.array([100.0] * 4 + [3, 1] + [0] * 14)}
    perfect = np.array([0] * 4 + [9, 8] + [0] * 14, np.float32)
    assert attention_recall(d, perfect, 0.3) == 1.0          # keep 6: 4 sinks' slots + the 2 labeled tokens
    assert attention_recall(d, perfect, 0.25) == 0.75        # room for 1 after sinks: keeps the 3 of 4


def test_scorer_with_only_vote_features_uses_cheap_tracking(lm, tmp_path):
    from kvevict.features import ATTENTION_FEATURES, FEATURE_NAMES, VOTE_FEATURES
    X, label, doc = synthetic(n_docs=3)
    cols = [i for i, n in enumerate(FEATURE_NAMES) if n not in ATTENTION_FEATURES or n in VOTE_FEATURES]
    path = tmp_path / "votes.pt"
    learned.save(learned.train(X, label, doc, epochs=1, columns=cols), path, pool=7, model_name=lm.name)
    prompt = chat_prompt(lm, "Here is a long story. " * 40 + "Summarize it.")
    n = len(lm.tokenizer(prompt).input_ids)
    policy = Learned(int(n * 0.25), checkpoint=path)
    assert policy.needs_attention == "recent"
    _, cache = generate(lm, prompt, max_new_tokens=3, policy=policy)          # question_first: compress after prompt
    assert cache.recent_attn and len(cache) <= policy.budget


@pytest.mark.parametrize("name", ["snapkv_heads", "h2o_heads", "hybrid_heads_r50", "hybrid_r50",
                                  "learned_q_sent", "learned_lite_sent", "learned_lite_recent50"])
def test_stage14_policies_run_and_respect_the_budget(lm, name):
    from kvevict.policies import policy_factory
    prompt = chat_prompt(lm, "Here is a long story. The key is in the red box. " * 30 + "Where is the key?")
    n = len(lm.tokenizer(prompt).input_ids)
    make = policy_factory(name, 0.25)
    policy = make(n)
    sizes = []
    _, cache = generate(lm, prompt, max_new_tokens=8, policy=policy, on_step=lambda s, t, c: sizes.append(len(c)))
    assert max(sizes) <= policy.budget
    if "heads" in name:
        assert cache.head_positions is not None and cache.head_positions.shape[-1] == len(cache)
