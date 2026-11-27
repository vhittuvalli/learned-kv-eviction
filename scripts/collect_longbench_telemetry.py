"""Collect telemetry from REAL documents: the LongBench examples that are not in the test set.

Same format as collect_telemetry.py, so offline.load_split("longbench_train")
and train_policy.py can use it. Questions that share a document are grouped,
and the label is the max over them (as for fact documents with several facts).

Usage: .venv/bin/python scripts/collect_longbench_telemetry.py
Saves data/telemetry/<model>/longbench_train.npz and .json
"""
import argparse
import json
import pathlib
import time

import numpy as np

from kvevict import longbench
from kvevict.features import FEATURE_NAMES
from kvevict.model import DEFAULT_MODEL, load_model

ROOT = pathlib.Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--n-test", type=int, default=40, help="test examples per task to EXCLUDE (as eval_longbench.py)")
p.add_argument("--max-tokens", type=int, default=8000)
p.add_argument("--model", default=DEFAULT_MODEL)
args = p.parse_args()

lm = load_model(args.model)
groups = []
for task in longbench.TASKS:
    _, train = longbench.split_examples(lm.tokenizer, task, args.n_test, args.max_tokens)
    groups += longbench.group_by_document(train)
print(f"{len(groups)} training documents, {sum(len(g) for g in groups)} questions")

records, t0 = [], time.time()
for i, g in enumerate(groups):
    records.append(longbench.collect(lm, g))
    if (i + 1) % 20 == 0:
        print(f"  {i + 1}/{len(groups)} docs ({time.time() - t0:.0f}s)", flush=True)

out_dir = ROOT / "data" / "telemetry" / args.model.split("/")[-1]
out_dir.mkdir(parents=True, exist_ok=True)
arrays = {k: np.concatenate([r[k] for r in records]) for k in
          ["X", "label_max", "answer_of", "statement_of", "token_id"]}
arrays["doc"] = np.concatenate([np.full(len(r["X"]), i, dtype=np.int32) for i, r in enumerate(records)])
np.savez_compressed(out_dir / "longbench_train.npz", **arrays)
meta = {"model": args.model, "split": "longbench_train", "feature_names": FEATURE_NAMES,
        "docs": [r["meta"] for r in records]}
(out_dir / "longbench_train.json").write_text(json.dumps(meta, indent=1))
f1 = np.mean([f for r in records for f in r["meta"]["f1"]])
print(f"saved {len(records)} docs, {len(arrays['X']):,} tokens -> {(out_dir / 'longbench_train.npz').relative_to(ROOT)} "
      f"(full-cache F1 {100 * f1:.1f}, {time.time() - t0:.0f}s)")
