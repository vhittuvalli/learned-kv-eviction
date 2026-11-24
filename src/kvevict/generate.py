"""A hand-written generation loop.

We don't use model.generate() because we need to step in between words to
inspect (and later evict from) the KV cache:

    1. prefill: read the whole prompt at once, filling the cache
    2. decode:  one new token at a time, each reading the cache
                <-- between steps is where eviction will go
"""
import torch
from transformers import DynamicCache


def chat_prompt(lm, user_message):
    msgs = [{"role": "user", "content": user_message}]
    return lm.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(lm, prompt, max_new_tokens=50, on_step=None):
    """Greedy generation. `on_step(step, token_id, cache)` is called after every token."""
    ids = lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device)
    cache = DynamicCache()

    out = lm.model(ids, past_key_values=cache, use_cache=True)       # prefill
    next_id = out.logits[0, -1].argmax()
    generated = [next_id.item()]
    if on_step:
        on_step(0, next_id.item(), cache)

    for step in range(1, max_new_tokens):
        if next_id.item() == lm.tokenizer.eos_token_id:
            break
        out = lm.model(next_id.view(1, 1), past_key_values=cache, use_cache=True)  # decode
        next_id = out.logits[0, -1].argmax()
        generated.append(next_id.item())
        if on_step:
            on_step(step, next_id.item(), cache)

    return lm.tokenizer.decode(generated, skip_special_tokens=True), cache
