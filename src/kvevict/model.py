"""Loading the LLM.

The model is just a setting: any Qwen 2.5 size works with no other changes.
"""
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvevict import attention  # registers the tracked attention implementation

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"   # Apple Silicon GPU
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class LoadedModel:
    model: torch.nn.Module
    tokenizer: object
    device: str
    name: str

    @property
    def n_layers(self):
        return self.model.config.num_hidden_layers

    @property
    def n_kv_heads(self):
        return self.model.config.num_key_value_heads

    @property
    def head_dim(self):
        cfg = self.model.config
        return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def load_model(name=DEFAULT_MODEL, device=None, dtype=torch.bfloat16, attn_implementation=attention.IMPLEMENTATION):
    """Uses our tracked attention by default. It behaves exactly like the built-in
    fast attention unless tracking is switched on (see attention.py)."""
    device = device or pick_device()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn_implementation)
    model = model.to(device).eval()
    return LoadedModel(model=model, tokenizer=tokenizer, device=device, name=name)
