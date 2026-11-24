"""A KV cache that supports deleting (evicting) tokens.

Built on Hugging Face's DynamicCache, which stores, for every layer:
    keys, values: tensors of shape (batch, kv_heads, tokens, head_dim)

Eviction = slicing token columns out of those tensors.

The position problem
--------------------
Models like Qwen encode each token's position (via RoPE) inside its Key.
By default, the model assumes the next token's position equals the number of
tokens currently in the cache. After eviction that count is too small, so new
tokens would get the wrong position and the model would get confused.

So this cache remembers each cached token's ORIGINAL position, plus the
position the next token should get (`next_position`). The generation loop
passes `next_position` to the model explicitly.
"""
import torch
from transformers import DynamicCache


class EvictableCache(DynamicCache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.positions = torch.empty(0, dtype=torch.long)  # original position of each cached token
        self.next_position = 0                              # position the next new token gets
        self.n_evicted = 0
        self.attn = {}         # layer -> total attention received by each cached token (only when tracking)
        self.recent_attn = {}  # layer -> (n_recent_queries, n_cached) attention from the newest queries
        self.token_data = {}   # name -> per-token values (e.g. token ids, surprisal), on the CPU

    # Called by the model once per layer on every forward pass.
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx == 0:
            n_new = key_states.shape[-2]
            new = torch.arange(self.next_position, self.next_position + n_new)
            self.positions = torch.cat([self.positions, new])
            self.next_position += n_new
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def __len__(self):
        return len(self.positions)

    def keep(self, indices):
        """Keep only the cached tokens at these indices (0 = oldest in cache), in every layer."""
        idx = torch.as_tensor(indices, dtype=torch.long).sort().values
        for layer in self.layers:
            dev_idx = idx.to(layer.keys.device)
            layer.keys = layer.keys.index_select(-2, dev_idx)
            layer.values = layer.values.index_select(-2, dev_idx)
        for layer_idx, scores in self.attn.items():
            self.attn[layer_idx] = scores[idx.to(scores.device)]
        for layer_idx, rows in self.recent_attn.items():
            self.recent_attn[layer_idx] = rows[:, idx.to(rows.device)]
        for name, values in self.token_data.items():
            self.token_data[name] = values[idx]
        self.n_evicted += len(self.positions) - len(idx)
        self.positions = self.positions[idx]

    def add_attention(self, layer_idx, received, recent_rows=None, max_recent=32):
        """Record attention from one forward pass (see attention.py).

        received:    (n_cached,) total attention each token got in this pass; accumulated
        recent_rows: (r, n_cached) attention from the newest queries; the last
                     `max_recent` rows across passes are kept
        """
        prev = self.attn.get(layer_idx)
        if prev is None:
            prev = torch.zeros(0, device=received.device)
        if len(prev) < len(received):  # new tokens arrived: they start at zero
            prev = torch.cat([prev, torch.zeros(len(received) - len(prev), device=prev.device)])
        self.attn[layer_idx] = prev + received

        if recent_rows is not None:
            old = self.recent_attn.get(layer_idx)
            if old is not None:
                old = torch.nn.functional.pad(old, (0, recent_rows.shape[1] - old.shape[1]))
                recent_rows = torch.cat([old, recent_rows])
            self.recent_attn[layer_idx] = recent_rows[-max_recent:]

    def add_token_data(self, **values):
        """Append per-token values for newly added tokens, e.g. add_token_data(token_id=..., surprisal=...)."""
        for name, v in values.items():
            v = torch.as_tensor(v).detach().cpu().flatten()
            old = self.token_data.get(name)
            self.token_data[name] = v if old is None else torch.cat([old, v.to(old.dtype)])

    def attention_totals(self):
        """Total attention received per cached token, summed over all layers."""
        return torch.stack(list(self.attn.values())).sum(0)

    def recent_attention(self):
        """Attention each cached token got from the newest queries, summed over queries and layers."""
        return torch.stack([rows.sum(0) for rows in self.recent_attn.values()]).sum(0)

    def evict(self, indices):
        """Delete the cached tokens at these indices, in every layer."""
        drop = torch.zeros(len(self.positions), dtype=torch.bool)
        drop[torch.as_tensor(indices, dtype=torch.long)] = True
        self.keep(torch.nonzero(~drop).flatten())

    def evict_positions(self, positions):
        """Delete tokens by their ORIGINAL position in the text (handy for experiments)."""
        positions = torch.as_tensor(positions, dtype=torch.long)
        self.evict(torch.nonzero(torch.isin(self.positions, positions)).flatten())
