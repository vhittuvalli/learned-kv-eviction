"""Attention telemetry: training data for the learned eviction policy.

For one document with hidden facts:
    1. Read the document (no question yet) with attention tracking on. This is
       the moment a policy would have to compress the cache, so we compute
       every token's features now (features.py).
    2. For each fact, copy the cache, ask that fact's question, and let the
       model answer with the FULL cache. Record how much attention each
       document token receives from the question + answer tokens.
    3. Label = attention received from the future (the question and answer),
       i.e. what a perfect policy would have wanted to keep. This is the
       "Belady" signal: it uses the future, so only training can see it.

Because the policy can't know which question will come, the main label is the
MAX over all of the document's facts: "would this token be needed if any of
these facts were asked about?"
"""
import copy

import numpy as np
import torch

from kvevict import attention
from kvevict.cache import EvictableCache
from kvevict.features import token_features
from kvevict.generate import prefill_surprisal, record_tokens
from kvevict.tasks import is_correct


def _split_index(tokenizer, prompt, question):
    """Token index where the question starts."""
    enc = tokenizer(prompt, return_offsets_mapping=True)
    q_char = prompt.rindex(question)
    return enc["input_ids"], next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > q_char), enc


def _token_spans(enc, char_start, char_end):
    return [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < char_end and b > char_start]


@torch.no_grad()
def _answer_from(lm, cache, rest_ids, max_new_tokens=40):
    """Feed the question tokens into an existing cache, then answer greedily (full cache).

    The limit is generous because the model often answers in a full sentence and
    numbers are one token per digit; a short limit cut answers off mid-number.
    """
    dev = lm.device
    rest = torch.tensor([rest_ids], device=dev)
    pos = torch.arange(cache.next_position, cache.next_position + len(rest_ids), device=dev)
    out = lm.model(rest, cache=cache, position_ids=pos[None], use_cache=True)
    answer = []
    for step in range(max_new_tokens):
        next_id = out.logits[0, -1].argmax()
        answer.append(next_id.item())
        if next_id.item() == lm.tokenizer.eos_token_id or step == max_new_tokens - 1:
            break
        pos = torch.tensor([[cache.next_position]], device=dev)
        out = lm.model(next_id.view(1, 1), cache=cache, position_ids=pos, use_cache=True)
    return lm.tokenizer.decode(answer, skip_special_tokens=True)


@torch.no_grad()
def collect_document(lm, doc):
    """Returns a dict of per-token arrays for one FactDocument."""
    prompts = [doc.prompt(lm.tokenizer, f) for f in doc.facts]
    ids0, split, enc0 = _split_index(lm.tokenizer, prompts[0], doc.facts[0].question)

    # 1. read the document only, with tracking on, and compute features at this moment
    cache = EvictableCache()
    prefix = torch.tensor([ids0[:split]], device=lm.device)
    with attention.track(cache):
        out = lm.model(prefix, cache=cache, use_cache=True)
    record_tokens(cache, prefix, prefill_surprisal(out.logits, prefix))
    X = token_features(cache, lm.tokenizer).numpy()
    n_doc = len(cache)

    # which tokens hold each fact's answer value, and each fact's whole sentence
    answer_of = np.full(n_doc, -1, dtype=np.int8)
    statement_of = np.full(n_doc, -1, dtype=np.int8)
    for j, f in enumerate(doc.facts):
        s = prompts[0].index(f.statement)
        v = s + f.statement.index(f.answer)
        statement_of[_token_spans(enc0, s, s + len(f.statement))] = j
        answer_of[_token_spans(enc0, v, v + len(f.answer))] = j

    # 2. ask each question with the full cache; record attention from the future
    labels = np.zeros((n_doc, len(doc.facts)), dtype=np.float32)
    correct = []
    for j, (f, prompt) in enumerate(zip(doc.facts, prompts)):
        ids, split_j, _ = _split_index(lm.tokenizer, prompt, f.question)
        assert split_j == split and ids[:split] == ids0[:split], "document tokens must match across questions"
        c = copy.deepcopy(cache)
        before = c.attention_totals()[:n_doc].clone()
        with attention.track(c):
            output = _answer_from(lm, c, ids[split:])
        labels[:, j] = (c.attention_totals()[:n_doc] - before).float().cpu().numpy()
        correct.append(is_correct(f, output))

    return {
        "X": X.astype(np.float32),
        "label_max": labels.max(axis=1),
        "label_per_fact": labels,
        "answer_of": answer_of,
        "statement_of": statement_of,
        "token_id": cache.token_data["token_id"].numpy(),
        "correct": np.array(correct),
        "meta": {"split": doc.split, "context_tokens": doc.context_tokens, "seed": doc.seed,
                 "n_doc_tokens": n_doc, "facts": [vars(f) for f in doc.facts]},
    }


@torch.no_grad()
def collect_question_first(lm, prompt, answer, answer_chars=None):
    """Telemetry for the question_first scenario: the policy compresses after reading
    the document AND the question.

    Features: every prompt token, computed after the whole prompt was read, with the
    cheap SnapKV-style tracking (only the newest queries' attention: the question's).
    Label: attention each prompt token gets while the model is fed the REFERENCE
    answer (teacher forcing). The oracle experiment showed the reference answer
    is a better guide than the model's own, often wrong, answer.
    answer_chars: (start, end) character span of the answer inside the prompt, if
    it appears there (fact documents); those tokens are marked in answer_of.
    """
    enc = lm.tokenizer(prompt, return_offsets_mapping=True)
    ids = enc["input_ids"]
    n = len(ids)
    cache = EvictableCache()
    prompt_ids = torch.tensor([ids], device=lm.device)
    with attention.track(cache, recent_only=True):
        out = lm.model(prompt_ids, cache=cache, use_cache=True)
    record_tokens(cache, prompt_ids, prefill_surprisal(out.logits, prompt_ids))
    X = token_features(cache, lm.tokenizer).numpy()

    answer_ids = lm.tokenizer(answer, add_special_tokens=False).input_ids
    cache.attn = {}                                          # count only the answer's attention below
    with attention.track(cache):
        rest = torch.tensor([answer_ids], device=lm.device)
        pos = torch.arange(n, n + len(answer_ids), device=lm.device)
        lm.model(rest, cache=cache, position_ids=pos[None], use_cache=True)
    label = cache.attention_totals()[:n].float().cpu().numpy()

    answer_of = np.full(n, -1, dtype=np.int8)
    if answer_chars is not None:
        answer_of[_token_spans(enc, *answer_chars)] = 0
    token_id = cache.token_data["token_id"].numpy()
    del cache
    return {"X": X.astype(np.float32), "label_max": label, "answer_of": answer_of,
            "statement_of": np.full(n, -1, dtype=np.int8), "token_id": token_id}
