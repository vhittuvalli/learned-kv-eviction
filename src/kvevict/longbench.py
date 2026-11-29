"""Real-text test: question answering from LongBench (Bai et al., 2023).

Our fact documents are generated, with facts in a few fixed styles. LongBench
asks real questions about real documents, so it checks whether the policies
(and the learned scorer, trained only on generated documents) still work.

We use English QA tasks whose documents fit in 8k tokens:
    qasper            questions about NLP research papers
    multifieldqa_en   questions about documents from many fields
    2wikimqa          multi-hop questions over several Wikipedia passages

Prompts are LongBench's own. As in the fact benchmark, the cache is compressed
after the document and BEFORE the closing instruction + question is read
(question_after), and the budget is a fraction of the tokens before that point.

Scoring is LongBench's QA F1: word overlap between the model's answer and the
best-matching reference answer, after lower-casing and removing punctuation
and articles (0 = no overlap, 1 = exact match).
"""
import collections
import json
import pathlib
import re
import string
import zipfile

import numpy as np
import torch

from kvevict.fact_eval import free_gpu_memory
from kvevict.generate import generate
from kvevict.offload import offload_stats

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "longbench"
TASKS = ("qasper", "multifieldqa_en", "2wikimqa")

# LongBench prompts (from its config/dataset2prompt.json), split at the compression
# point: HEAD + context is the document; TAIL holds the closing instruction + question.
_QASPER_RULES = ("as concisely as you can, using a single phrase or sentence if possible. If the question "
                 "cannot be answered based on the information in the article, write \"unanswerable\". If the "
                 "question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". "
                 "Do not provide any explanation.")
PROMPTS = {
    "qasper": (
        f"You are given a scientific article and a question. Answer the question {_QASPER_RULES}\n\nArticle: ",
        f"\n\n Answer the question based on the above article {_QASPER_RULES}\n\nQuestion: {{input}}\n\nAnswer:"),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n",
        "\n\nNow, answer the following question based on the above text, only give me the answer and do not "
        "output any other words.\n\nQuestion: {input}\nAnswer:"),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other "
        "words.\n\nThe following are given passages.\n",
        "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any "
        "other words.\n\nQuestion: {input}\nAnswer:"),
}
MAX_NEW_TOKENS = {"qasper": 128, "multifieldqa_en": 64, "2wikimqa": 32}   # LongBench's settings

# FRESH tasks (Stage 14): never used for training, tuning or testing before. Multi-hop
# Wikipedia QA with LongBench's 2wikimqa-style prompt; documents up to 16k tokens
# (twice the training length). Split once, by position, into dev (tuning) and test.
FRESH_TASKS = ("hotpotqa", "musique")
PROMPTS.update({t: PROMPTS["2wikimqa"] for t in FRESH_TASKS})
MAX_NEW_TOKENS.update({t: 32 for t in FRESH_TASKS})
FRESH_MAX_TOKENS = 16000

# EXTRA TRAINING tasks (Stage 14): real question-based documents used only to train
# learned_q, never to test. Meeting transcripts (QMSum) and stories (NarrativeQA).
EXTRA_TRAIN_TASKS = ("qmsum", "narrativeqa")
PROMPTS.update({
    "qmsum": ("You are given a meeting transcript and a query containing a question or instruction. Answer the "
              "query in one or more sentences.\n\nTranscript:\n",
              "\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\n"
              "Query: {input}\nAnswer:"),
    "narrativeqa": ("You are given a story, which can be either a novel or a movie script, and a question. Answer "
                    "the question as concisely as you can, using a single phrase if possible. Do not provide any "
                    "explanation.\n\nStory: ",
                    "\n\nNow, answer the question based on the story as concisely as you can, using a single "
                    "phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"),
})
MAX_NEW_TOKENS.update({"qmsum": 512, "narrativeqa": 128})


def download():
    """Extract LongBench's English QA files into data/longbench/ (once)."""
    from huggingface_hub import hf_hub_download
    DATA.mkdir(parents=True, exist_ok=True)
    every = TASKS + FRESH_TASKS + EXTRA_TRAIN_TASKS
    if all((DATA / f"{t}.jsonl").exists() for t in every):
        return
    with zipfile.ZipFile(hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")) as z:
        for t in every:
            (DATA / f"{t}.jsonl").write_bytes(z.read(f"data/{t}.jsonl"))


def load_examples(tokenizer, task, n, max_tokens=8000):
    """The first n examples (in file order) whose document fits in max_tokens. These
    are the TEST examples (eval_longbench.py)."""
    return split_examples(tokenizer, task, n, max_tokens)[0]


def split_examples(tokenizer, task, n_test, max_tokens=8000):
    """(test, train): test = the first n_test examples that fit (as load_examples);
    train = every later example that fits and whose document is not in the test set
    (qasper asks several questions about the same paper)."""
    download()
    test, train = [], []
    for line in (DATA / f"{task}.jsonl").open():
        ex = json.loads(line)
        if len(tokenizer(ex["context"]).input_ids) > max_tokens:
            continue
        ex["task"] = task
        (test if len(test) < n_test else train).append(ex)
    test_docs = {ex["context"] for ex in test}
    return test, [ex for ex in train if ex["context"] not in test_docs]


def fresh_split(tokenizer, part, max_tokens=FRESH_MAX_TOKENS):
    """The fresh examples (FRESH_TASKS) whose document fits in max_tokens, in file
    order; every 4th one is "dev" (for tuning), the rest "test" (touched once)."""
    assert part in ("dev", "test")
    download()
    out = []
    for task in FRESH_TASKS:
        fit = []
        for line in (DATA / f"{task}.jsonl").open():
            ex = json.loads(line)
            if len(tokenizer(ex["context"]).input_ids) <= max_tokens:
                fit.append({**ex, "task": task})
        out += [ex for i, ex in enumerate(fit) if (i % 4 == 0) == (part == "dev")]
    return out


def extra_train_examples(tokenizer, max_tokens=FRESH_MAX_TOKENS):
    """Every EXTRA_TRAIN_TASKS example whose document fits in max_tokens (training only)."""
    download()
    out = []
    for task in EXTRA_TRAIN_TASKS:
        for line in (DATA / f"{task}.jsonl").open():
            ex = json.loads(line)
            if len(tokenizer(ex["context"]).input_ids) <= max_tokens:
                out.append({**ex, "task": task})
    return out


def build_prompt(tokenizer, ex):
    """Chat-formatted prompt and the token index where the question part begins."""
    head, tail = PROMPTS[ex["task"]]
    tail = tail.format(input=ex["input"])
    msgs = [{"role": "user", "content": head + ex["context"] + tail}]
    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tail_char = prompt.rindex(tail)
    enc = tokenizer(prompt, return_offsets_mapping=True)
    split = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > tail_char)
    return prompt, split


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(prediction, reference):
    p, r = normalize(prediction).split(), normalize(reference).split()
    common = sum((collections.Counter(p) & collections.Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def score(prediction, answers):
    """LongBench QA F1: best match over the reference answers."""
    return max(f1(prediction, a) for a in answers)


def group_by_document(examples):
    """Lists of examples that share one document (same task and context)."""
    groups = {}
    for ex in examples:
        groups.setdefault((ex["task"], ex["context"]), []).append(ex)
    return list(groups.values())


@torch.no_grad()
def collect(lm, examples):
    """Telemetry for one document and all its questions, in the same format as
    telemetry.collect_document: features at the moment the document has been read,
    label = MAX over the questions of the attention each document token gets from
    that question + the model's full-cache answer."""
    import copy

    from kvevict import attention
    from kvevict.cache import EvictableCache
    from kvevict.features import token_features
    from kvevict.generate import prefill_surprisal, record_tokens
    from kvevict.telemetry import _answer_from

    prompts = [build_prompt(lm.tokenizer, ex) for ex in examples]
    ids0, split = lm.tokenizer(prompts[0][0]).input_ids, prompts[0][1]
    cache = EvictableCache()
    prefix = torch.tensor([ids0[:split]], device=lm.device)
    with attention.track(cache):
        out = lm.model(prefix, cache=cache, use_cache=True)
    record_tokens(cache, prefix, prefill_surprisal(out.logits, prefix))
    X = token_features(cache, lm.tokenizer).numpy()

    labels, f1s, outputs = [], [], []
    for ex, (prompt, split_j) in zip(examples, prompts):
        ids = lm.tokenizer(prompt).input_ids
        assert split_j == split and ids[:split] == ids0[:split], "document tokens must match across questions"
        c = copy.deepcopy(cache)
        before = c.attention_totals()[:split].clone()
        with attention.track(c):
            output = _answer_from(lm, c, ids[split:], MAX_NEW_TOKENS[ex["task"]])
        labels.append((c.attention_totals()[:split] - before).float().cpu().numpy())
        f1s.append(score(output, ex["answers"]))
        outputs.append(output)
        del c
    token_id = cache.token_data["token_id"].numpy()
    del cache
    free_gpu_memory()
    return {
        "X": X.astype(np.float32), "label_max": np.max(labels, axis=0),
        "answer_of": np.full(split, -1, dtype=np.int8), "statement_of": np.full(split, -1, dtype=np.int8),
        "token_id": token_id, "correct": np.array([f > 0 for f in f1s]),
        "meta": {"split": "longbench_train", "task": examples[0]["task"], "ids": [ex["_id"] for ex in examples],
                 "n_doc_tokens": split, "f1": f1s, "outputs": outputs},
    }


SCENARIOS = ("question_after", "question_first")


def evaluate(lm, examples, make_policy=None, progress=None, scenario="question_after"):
    """One record per example.

    question_after: compress after the document, before the question is read.
    question_first: read document AND question, then compress (as in the SnapKV and
                    H2O papers), so the policy can use the question.
    Either way the budget is a fraction of the document tokens, so the cache sizes match."""
    assert scenario in SCENARIOS
    records = []
    for i, ex in enumerate(examples):
        prompt, split = build_prompt(lm.tokenizer, ex)
        policy = make_policy(split) if make_policy else None
        out, cache = generate(lm, prompt, MAX_NEW_TOKENS[ex["task"]], policy=policy,
                              compress_before=split if scenario == "question_after" else None)
        records.append({"task": ex["task"], "id": ex["_id"], "doc_tokens": split, "cache_tokens": len(cache),
                        "answers": ex["answers"], "output": out.strip(), "f1": score(out, ex["answers"]),
                        **offload_stats(cache)})
        del cache
        free_gpu_memory()
        if progress:
            progress(i + 1, len(examples))
    return records
