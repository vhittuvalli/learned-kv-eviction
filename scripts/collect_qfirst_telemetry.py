"""Collect telemetry for the question_first scenario (telemetry.collect_question_first).

One example per (document, question): the features now depend on the question.
Writes three splits to data/telemetry/<model>/:

    qfirst_facts_train      generated fact documents, TRAIN templates
    qfirst_facts_heldout    generated fact documents, HELDOUT templates (offline report only)
    qfirst_longbench_train  real LongBench documents outside the test set
    qfirst_extra_longbench_train  QMSum + NarrativeQA (training only; Stage 14)

--splits picks which to (re)collect.

Each has a `group` array: questions about the same document share a group, so
train_policy.py never puts one document in both its fit and validation parts.

Usage: .venv/bin/python scripts/collect_qfirst_telemetry.py
"""
import argparse
import json
import pathlib
import time

import numpy as np

from kvevict import longbench
from kvevict.fact_eval import free_gpu_memory
from kvevict.features import FEATURE_NAMES
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.tasks import make_document
from kvevict.telemetry import collect_question_first

ROOT = pathlib.Path(__file__).resolve().parent.parent


def fact_examples(lm, split, docs_per_length, lengths, haystack):
    for n in lengths:
        for seed in range(docs_per_length):
            doc = make_document(lm.tokenizer, split, n, seed, haystack)
            for fact in doc.facts:
                prompt = doc.prompt(lm.tokenizer, fact)
                s = prompt.index(fact.statement) + fact.statement.index(fact.answer)
                yield (f"{split}-{n}-{seed}", prompt, fact.answer, (s, s + len(fact.answer)),
                       {"kind": fact.kind, "context_tokens": n, "seed": seed})


def longbench_examples(lm, n_test, max_tokens):
    for task in longbench.TASKS:
        _, train = longbench.split_examples(lm.tokenizer, task, n_test, max_tokens)
        for ex in train:
            prompt, _ = longbench.build_prompt(lm.tokenizer, ex)
            yield (f"{task}-{hash(ex['context'])}", prompt, ex["answers"][0], None, {"task": task, "id": ex["_id"]})


def extra_examples(lm, max_tokens):
    for ex in longbench.extra_train_examples(lm.tokenizer, max_tokens):
        prompt, _ = longbench.build_prompt(lm.tokenizer, ex)
        yield (f"{ex['task']}-{hash(ex['context'])}", prompt, ex["answers"][0], None, {"task": ex["task"], "id": ex["_id"]})


def save(name, examples, lm, out_dir):
    records, metas, groups, t0 = [], [], {}, time.time()
    for i, (group, prompt, answer, chars, meta) in enumerate(examples):
        r = collect_question_first(lm, prompt, answer, chars)
        r["group"] = np.full(len(r["X"]), groups.setdefault(group, len(groups)), dtype=np.int32)
        records.append(r)
        metas.append({**meta, "answer": answer, "n_tokens": len(r["X"])})
        free_gpu_memory()
        if (i + 1) % 50 == 0:
            print(f"  {name}: {i + 1} examples ({time.time() - t0:.0f}s)", flush=True)
    arrays = {k: np.concatenate([r[k] for r in records]) for k in
              ["X", "label_max", "answer_of", "statement_of", "token_id", "group"]}
    arrays["doc"] = np.concatenate([np.full(len(r["X"]), i, dtype=np.int32) for i, r in enumerate(records)])
    np.savez_compressed(out_dir / f"{name}.npz", **arrays)
    (out_dir / f"{name}.json").write_text(json.dumps(
        {"model": lm.name, "split": name, "scenario": "question_first", "feature_names": FEATURE_NAMES,
         "docs": metas}, indent=1))
    print(f"saved {name}: {len(records)} examples, {len(groups)} documents, {len(arrays['X']):,} tokens "
          f"({time.time() - t0:.0f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-docs", type=int, default=40, help="fact documents per length (train)")
    p.add_argument("--heldout-docs", type=int, default=15, help="fact documents per length (heldout)")
    p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000])
    p.add_argument("--n-test", type=int, default=40, help="LongBench test examples per task to EXCLUDE")
    p.add_argument("--max-tokens", type=int, default=8000)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--splits", nargs="+", default=["facts_train", "facts_heldout", "longbench_train"],
                   choices=["facts_train", "facts_heldout", "longbench_train", "extra_longbench_train"])
    p.add_argument("--extra-max-tokens", type=int, default=16000)
    args = p.parse_args()

    lm = load_model(args.model)
    haystack = load_haystack()
    out_dir = ROOT / "data" / "telemetry" / args.model.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    if "facts_train" in args.splits:
        save("qfirst_facts_train", fact_examples(lm, "train", args.train_docs, args.lengths, haystack), lm, out_dir)
    if "facts_heldout" in args.splits:
        save("qfirst_facts_heldout", fact_examples(lm, "heldout", args.heldout_docs, args.lengths, haystack),
             lm, out_dir)
    if "longbench_train" in args.splits:
        save("qfirst_longbench_train", longbench_examples(lm, args.n_test, args.max_tokens), lm, out_dir)
    if "extra_longbench_train" in args.splits:
        save("qfirst_extra_longbench_train", extra_examples(lm, args.extra_max_tokens), lm, out_dir)


if __name__ == "__main__":
    main()
