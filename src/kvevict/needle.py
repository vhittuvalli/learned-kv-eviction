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


@dataclass
class NeedleCase:
    context_tokens: int  # target haystack length, in tokens
    depth: float         # where the needle sits: 0.0 = start, 1.0 = end
    seed: int
    answer: str
    prompt: str          # full chat-formatted prompt, ready for the model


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


def make_case(lm, context_tokens, depth, seed, haystack=None):
    rng = random.Random(f"{context_tokens}-{depth}-{seed}")
    haystack = haystack if haystack is not None else load_haystack()
    answer = str(rng.randint(100000, 999999))
    passage = _passage(lm.tokenizer, haystack, context_tokens, rng)
    document = _insert_at_depth(passage, NEEDLE.format(value=answer), depth)
    msgs = [{"role": "user", "content": f"{document}\n\n{QUESTION}"}]
    prompt = lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return NeedleCase(context_tokens, depth, seed, answer, prompt)


def make_cases(lm, lengths, depths, seeds):
    haystack = load_haystack()
    return [make_case(lm, n, d, s, haystack) for n in lengths for d in depths for s in seeds]
