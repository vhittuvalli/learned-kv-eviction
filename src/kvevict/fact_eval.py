"""End-to-end test on fact documents: does the model still answer correctly
after its cache was compressed?

Unlike the offline fact-survival numbers (which only check whether the answer
tokens were KEPT), this runs the real model: read the document, compress the
cache to the budget, then ask the question and check the generated answer.

The cache is compressed BEFORE the question is read (the question_after
scenario), and the budget is a fraction of the document length.
"""
from kvevict.generate import generate
from kvevict.tasks import is_correct
from kvevict.telemetry import _split_index

# fresh seeds, so these documents never appeared in the telemetry
SEED_OFFSET = 10_000


def evaluate(lm, docs, make_policy=None, max_new_tokens=40, progress=None):
    """Returns one record per (document, fact)."""
    records = []
    for doc in docs:
        for fact in doc.facts:
            prompt = doc.prompt(lm.tokenizer, fact)
            _, split, _ = _split_index(lm.tokenizer, prompt, fact.question)
            policy = make_policy(split) if make_policy else None
            out, cache = generate(lm, prompt, max_new_tokens, policy=policy, compress_before=split)
            records.append({"context_tokens": doc.context_tokens, "seed": doc.seed, "kind": fact.kind,
                            "answer": fact.answer, "output": out, "correct": is_correct(fact, out),
                            "doc_tokens": split, "cache_tokens": len(cache)})
        if progress:
            progress(len(records))
    return records
