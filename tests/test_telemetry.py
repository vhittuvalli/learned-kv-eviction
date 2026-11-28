"""Checks for fact tasks and telemetry collection."""
import numpy as np
import pytest

from kvevict.features import N_FEATURES
from kvevict.model import load_model
from kvevict.tasks import HELDOUT_TEMPLATES, TRAIN_TEMPLATES, make_document
from kvevict.telemetry import collect_document


@pytest.fixture(scope="module")
def lm():
    return load_model()


def test_train_and_heldout_wording_never_overlap():
    train = {s for _, s, _ in TRAIN_TEMPLATES} | {q for _, _, q in TRAIN_TEMPLATES}
    held = {s for _, s, _ in HELDOUT_TEMPLATES} | {q for _, _, q in HELDOUT_TEMPLATES}
    assert not train & held


def test_documents_are_reproducible_and_contain_facts(lm):
    a = make_document(lm.tokenizer, "train", 600, seed=3)
    b = make_document(lm.tokenizer, "train", 600, seed=3)
    assert a.document == b.document
    assert 1 <= len(a.facts) <= 3
    for f in a.facts:
        assert f.statement in a.document and f.answer in f.statement


def test_collect_document(lm):
    doc = make_document(lm.tokenizer, "train", 600, seed=5)
    r = collect_document(lm, doc)
    n = r["meta"]["n_doc_tokens"]
    assert r["X"].shape == (n, N_FEATURES) and np.isfinite(r["X"]).all()
    assert r["label_per_fact"].shape == (n, len(doc.facts))
    assert (r["label_max"] >= 0).all()
    for j in range(len(doc.facts)):
        assert (r["answer_of"] == j).any(), "every fact's answer tokens are located"
        assert set(np.where(r["answer_of"] == j)[0]) <= set(np.where(r["statement_of"] == j)[0])
    # the future (question + answer) should look at the answer tokens far more than at a typical token
    answer_tokens = r["answer_of"] >= 0
    assert np.median(r["label_max"][answer_tokens]) > 5 * np.median(r["label_max"])


def test_train_and_heldout_objects_never_overlap():
    from kvevict.tasks import OBJECTS, TRAIN_OBJECTS
    assert not set(OBJECTS) & set(TRAIN_OBJECTS)


def test_unseen_needle_is_in_no_fact_template(lm):
    from kvevict import needle
    sentence, question = needle.NEEDLES["unseen"]
    templates = {s for _, s, _ in TRAIN_TEMPLATES + HELDOUT_TEMPLATES}
    assert sentence.replace("{value}", "{v}") not in templates
    case = needle.make_case(lm, 300, 0.5, seed=0, style="unseen")
    assert sentence.format(value=case.answer) in case.prompt
    q = needle.question_start(lm, case)
    assert lm.tokenizer.decode(lm.tokenizer(case.prompt).input_ids[q:]).lstrip().startswith("What is the combination")


def test_collect_question_first(lm):
    from kvevict.features import FEATURE_NAMES
    from kvevict.telemetry import collect_question_first
    doc = make_document(lm.tokenizer, "train", 600, seed=5)
    fact = doc.facts[0]
    prompt = doc.prompt(lm.tokenizer, fact)
    s = prompt.index(fact.statement) + fact.statement.index(fact.answer)
    r = collect_question_first(lm, prompt, fact.answer, (s, s + len(fact.answer)))
    n = len(lm.tokenizer(prompt).input_ids)
    assert r["X"].shape == (n, N_FEATURES) and np.isfinite(r["X"]).all()
    assert r["label_max"].shape == (n,) and (r["label_max"] >= 0).all() and r["label_max"].sum() > 0
    assert (r["answer_of"] == 0).any()
    votes = r["X"][:, FEATURE_NAMES.index("log_recent_votes")]
    assert votes.max() > 0, "the question's attention votes are recorded"
    # the answer's tokens get far more of the answer's attention than an average token
    assert r["label_max"][r["answer_of"] == 0].mean() > 3 * r["label_max"][4:].mean()
