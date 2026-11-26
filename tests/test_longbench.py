"""Checks for the LongBench real-text benchmark helpers."""
import pytest
from transformers import AutoTokenizer

from kvevict import longbench
from kvevict.model import DEFAULT_MODEL


def test_f1_matches_longbench_normalization():
    assert longbench.f1("The Eiffel Tower.", "eiffel tower") == 1.0          # case, punctuation, articles
    assert longbench.f1("Paris", "London") == 0.0
    assert longbench.f1("in Paris, France", "Paris") == pytest.approx(2 * (1 / 3) * 1 / (1 / 3 + 1))
    assert longbench.score("Ozalj", ["Zagreb", "Ozalj"]) == 1.0                # best reference counts


@pytest.mark.parametrize("task", longbench.TASKS)
def test_prompt_splits_where_the_question_part_starts(task):
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    ex = {"task": task, "context": "Some document text. It has facts.", "input": "What is in it?"}
    prompt, split = longbench.build_prompt(tok, ex)
    ids = tok(prompt).input_ids
    before, after = tok.decode(ids[:split]), tok.decode(ids[split:])
    assert "It has facts" in before and "What is in it?" not in before   # "." may merge with the "\n\n" after it
    assert "What is in it?" in after and "Some document" not in after
