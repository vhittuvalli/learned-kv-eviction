"""Needle-in-a-haystack tests: synthetic long-context retrieval tasks.

Each case takes a passage of real text (the haystack), hides one fact in it
(the needle) at a chosen depth, and asks about the fact at the end:

    [ ...book text... The special magic number is 482913. ...book text... ]
    What is the special magic number mentioned in the text above?

The answer is right or wrong, which makes it easy to see when eviction threw
away something important. Every case is generated from a seed, so the same
seed always gives the same case.
"""
import pathlib
import random
from dataclasses import dataclass

DATA = pathlib.Path(__file__).resolve().parents[2] / "data"
NEEDLE = "The special magic number is {value}."
QUESTION = "What is the special magic number mentioned in the text above? Answer with just the number."
# (needle, question) pairs. "classic" is the standard test, but its sentence is also
# one of the learned scorer's TRAINING templates, which flatters the learned policies.
# "unseen" uses wording that appears in no fact template (train or held-out).
NEEDLES = {
    "classic": (NEEDLE, QUESTION),
    "unseen": ("The combination for the attic lock is {value}.",
               "What is the combination for the attic lock mentioned in the text above? "
               "Answer with just the number."),
}


@dataclass
class NeedleCase:
    context_tokens: int  # target haystack length, in tokens
    depth: float         # where the needle sits: 0.0 = start, 1.0 = end
    seed: int
    answer: str
    prompt: str          # full chat-formatted prompt, ready for the model
    question: str = QUESTION


def load_haystack():
    return (DATA / "haystack.txt").read_text()


def _passage(tokenizer, text, n_tokens, rng):
    """A passage of about n_tokens tokens starting at a random sentence."""
    start = text.find(". ", rng.randrange(0, len(text) - n_tokens * 8)) + 2
    ids = tokenizer(text[start : start + n_tokens * 8]).input_ids[:n_tokens]
    return tokenizer.decode(ids)


def _insert_at_depth(passage, needle, depth):
    """Put the needle at the sentence boundary closest to `depth`."""
    target = int(len(passage) * depth)
    if depth >= 1.0:
        return passage.rstrip() + " " + needle
    cut = passage.rfind(". ", 0, max(target, 1))
    cut = 0 if cut < 0 else cut + 2
    return passage[:cut] + needle + " " + passage[cut:]


def make_case(lm, context_tokens, depth, seed, haystack=None, style="classic"):
    rng = random.Random(f"{context_tokens}-{depth}-{seed}")
    haystack = haystack if haystack is not None else load_haystack()
    needle, question = NEEDLES[style]
    answer = str(rng.randint(100000, 999999))
    passage = _passage(lm.tokenizer, haystack, context_tokens, rng)
    document = _insert_at_depth(passage, needle.format(value=answer), depth)
    msgs = [{"role": "user", "content": f"{document}\n\n{question}"}]
    prompt = lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return NeedleCase(context_tokens, depth, seed, answer, prompt, question)


def make_cases(lm, lengths, depths, seeds, style="classic"):
    haystack = load_haystack()
    return [make_case(lm, n, d, s, haystack, style) for n in lengths for d in depths for s in seeds]


def is_correct(case, output):
    """Correct if the exact number appears in the model's reply."""
    return case.answer in "".join(ch for ch in output if ch.isdigit() or ch.isspace())


SCENARIOS = ("question_first", "question_after")


def question_start(lm, case):
    """Token index where the question begins (everything before it is the document)."""
    enc = lm.tokenizer(case.prompt, return_offsets_mapping=True)
    q_char = case.prompt.rindex(case.question)
    return next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > q_char)


def evaluate(lm, cases, make_policy=None, max_new_tokens=12, progress=None, scenario="question_first"):
    """Run every case; make_policy(prompt_len) returns a policy (or None for the full cache).

    scenario:
        question_first  the whole prompt (document + question) is read, then the
                        cache is compressed. The policy can see what is being asked.
        question_after  the cache is compressed after the document, BEFORE the
                        question is read, as in a long chat where the question
                        comes later. The policy must guess what will matter.

    The budget is a fraction of the DOCUMENT length in question_after mode, and
    of the whole prompt in question_first mode (they differ by ~25 tokens).
    Returns one result dict per case.
    """
    from kvevict.fact_eval import free_gpu_memory
    from kvevict.generate import generate

    assert scenario in SCENARIOS
    results = []
    for i, case in enumerate(cases):
        n_prompt = len(lm.tokenizer(case.prompt).input_ids)
        split = question_start(lm, case) if scenario == "question_after" else None
        policy = make_policy(split or n_prompt) if make_policy else None
        output, cache = generate(lm, case.prompt, max_new_tokens=max_new_tokens, policy=policy,
                                 compress_before=split)
        results.append({
            "context_tokens": case.context_tokens, "depth": case.depth, "seed": case.seed, "scenario": scenario,
            "prompt_tokens": n_prompt, "cache_tokens": len(cache),
            "answer": case.answer, "output": output.strip(), "correct": is_correct(case, output),
        })
        del cache
        free_gpu_memory()
        if progress:
            progress(i + 1, len(cases), results[-1])
    return results
