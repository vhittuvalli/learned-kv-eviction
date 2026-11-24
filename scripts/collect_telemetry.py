"""Collect attention telemetry into a training dataset.

Usage:
    .venv/bin/python scripts/collect_telemetry.py --split train --docs 40
    .venv/bin/python scripts/collect_telemetry.py --split heldout --docs 15

Saves data/telemetry/<model>/<split>.npz: every document's tokens stacked,
with `doc` giving the document index of each token, plus a .json with metadata.
"""
import argparse
import json
import pathlib
import time

import numpy as np

from kvevict.features import FEATURE_NAMES
from kvevict.model import DEFAULT_MODEL, load_model
from kvevict.needle import load_haystack
from kvevict.tasks import make_document
from kvevict.telemetry import collect_document

ROOT = pathlib.Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--split", choices=["train", "heldout"], required=True)
p.add_argument("--docs", type=int, default=40, help="documents per length")
p.add_argument("--lengths", type=int, nargs="+", default=[1000, 2000, 4000])
p.add_argument("--model", default=DEFAULT_MODEL)
args = p.parse_args()

lm = load_model(args.model)
haystack = load_haystack()
out_dir = ROOT / "data" / "telemetry" / args.model.split("/")[-1]
out_dir.mkdir(parents=True, exist_ok=True)

records, t0 = [], time.time()
for n in args.lengths:
    for seed in range(args.docs):
        doc = make_document(lm.tokenizer, args.split, n, seed, haystack)
        records.append(collect_document(lm, doc))
        if (seed + 1) % 10 == 0:
            print(f"  {n} tokens: {seed + 1}/{args.docs} docs ({time.time() - t0:.0f}s)", flush=True)

arrays = {k: np.concatenate([r[k] for r in records]) for k in
          ["X", "label_max", "answer_of", "statement_of", "token_id"]}
arrays["doc"] = np.concatenate([np.full(len(r["X"]), i, dtype=np.int32) for i, r in enumerate(records)])
np.savez_compressed(out_dir / f"{args.split}.npz", **arrays)

meta = {"model": args.model, "split": args.split, "feature_names": FEATURE_NAMES,
        "docs": [r["meta"] | {"correct": r["correct"].tolist()} for r in records]}
(out_dir / f"{args.split}.json").write_text(json.dumps(meta, indent=1))
n_correct = sum(r["correct"].sum() for r in records)
n_facts = sum(len(r["correct"]) for r in records)
print(f"saved {len(records)} docs, {len(arrays['X']):,} tokens -> {out_dir.relative_to(ROOT)}/{args.split}.npz "
      f"(full-cache accuracy {n_correct}/{n_facts}, {time.time() - t0:.0f}s)")
