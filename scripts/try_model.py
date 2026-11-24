"""Stage 0 check: load the model, generate a reply, watch the KV cache grow.

Usage:
    .venv/bin/python scripts/try_model.py
    .venv/bin/python scripts/try_model.py --model Qwen/Qwen2.5-1.5B-Instruct --prompt "..."
"""
import argparse
import time

from kvevict.cache_utils import cache_bytes, cache_len
from kvevict.generate import chat_prompt, generate
from kvevict.model import DEFAULT_MODEL, load_model

p = argparse.ArgumentParser()
p.add_argument("--model", default=DEFAULT_MODEL)
p.add_argument("--prompt", default="Explain in two sentences what a cache is.")
p.add_argument("--max-new-tokens", type=int, default=60)
args = p.parse_args()

t0 = time.time()
lm = load_model(args.model)
print(f"Loaded {lm.name} on {lm.device} in {time.time()-t0:.1f}s")
print(f"  {lm.n_layers} layers, {lm.n_kv_heads} KV heads per layer, {lm.head_dim} numbers per Key/Value")

prompt = chat_prompt(lm, args.prompt)
n_prompt = len(lm.tokenizer(prompt).input_ids)
print(f"\nPrompt: {args.prompt!r} ({n_prompt} tokens including chat formatting)\n")


def on_step(step, token_id, cache):
    if step % 10 == 0:
        print(f"  step {step:3d}: cache holds {cache_len(cache):4d} tokens, "
              f"{cache_bytes(cache)/1024:7.0f} KB")


t0 = time.time()
text, cache = generate(lm, prompt, max_new_tokens=args.max_new_tokens, on_step=on_step)
dt = time.time() - t0
print(f"\nReply: {text}")
print(f"\nFinal cache: {cache_len(cache)} tokens, {cache_bytes(cache)/1024:.0f} KB "
      f"({cache_bytes(cache)/cache_len(cache)/1024:.1f} KB per token)")
print(f"Generation took {dt:.1f}s")
