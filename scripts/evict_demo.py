"""Evict words from the KV cache by hand and see how the answer changes.

Usage:
    .venv/bin/python scripts/evict_demo.py
    .venv/bin/python scripts/evict_demo.py --evict "Paris"
    .venv/bin/python scripts/evict_demo.py --prompt "..." --evict "some words"

The text after --evict is found in the prompt, and the notes (Keys/Values)
for those tokens are deleted from every layer right after the prompt is read.
"""
import argparse

from kvevict.generate import chat_prompt, generate
from kvevict.model import DEFAULT_MODEL, load_model

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--prompt", default="My locker code is 4817 and my bike lock code is 2290. "
                                   "What is my locker code? Answer with just the number.")
p.add_argument("--evict", default="4817", help="text in the prompt to evict from the cache")
p.add_argument("--max-new-tokens", type=int, default=30)
args = p.parse_args()

lm = load_model(args.model)
prompt = chat_prompt(lm, args.prompt)

# Find which token positions cover the --evict text.
enc = lm.tokenizer(prompt, return_offsets_mapping=True)
start = prompt.find(args.evict)
if start < 0:
    raise SystemExit(f"{args.evict!r} not found in the prompt")
end = start + len(args.evict)
positions = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
pieces = [lm.tokenizer.decode([enc["input_ids"][i]]) for i in positions]
print(f"Evicting {args.evict!r} = tokens {pieces} at positions {positions}\n")


def evict_after_prefill(cache, step):
    if step == 0:
        cache.evict_positions(positions)


full, _ = generate(lm, prompt, max_new_tokens=args.max_new_tokens)
evicted, cache = generate(lm, prompt, max_new_tokens=args.max_new_tokens, policy=evict_after_prefill)

print(f"Question: {args.prompt}\n")
print(f"Full cache:    {full}")
print(f"After eviction ({cache.n_evicted} tokens removed): {evicted}")
