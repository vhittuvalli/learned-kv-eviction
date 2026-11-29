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

Per-head eviction
-----------------
keep() applies one choice to every layer and head. keep_per_head() lets every
layer and key/value head keep its OWN tokens (as in the original SnapKV and
H2O); each keeps the same NUMBER, so the tensors stay rectangular and memory
equals that of keep() with the same count. After it, `head_positions` holds
each head's original positions; the shared per-token records (positions,
token_data, attn, recent_attn) follow layer 0 / head 0 only and should not be
used by per-head policies, which read attn_heads / recent_heads instead.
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
        self.attn_heads = {}    # layer -> (kv_heads, n_cached) total attention, per key/value head
        self.recent_heads = {}  # layer -> (n_recent, kv_heads, n_cached), per key/value head
        self.head_positions = None  # (layers, kv_heads, n_cached) after keep_per_head
        self.offload = None         # an OffloadStore when evicted tokens go to CPU memory (offload.py)

    # Called by the model once per layer on every forward pass.
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if layer_idx == 0:
            n_new = key_states.shape[-2]
            new = torch.arange(self.next_position, self.next_position + n_new)
            self.positions = torch.cat([self.positions, new])
            if self.head_positions is not None:
                L, H, _ = self.head_positions.shape
                self.head_positions = torch.cat([self.head_positions, new.expand(L, H, n_new)], dim=-1)
            self.next_position += n_new
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def __len__(self):
        return len(self.positions)

    def keep(self, indices):
        """Keep only the cached tokens at these indices (0 = oldest in cache), in every layer.
        With offloading on (self.offload, see offload.py) the others go to CPU memory."""
        idx = torch.as_tensor(indices, dtype=torch.long).sort().values
        if self.offload is not None:
            drop = torch.ones(len(self.positions), dtype=torch.bool)
            drop[idx] = False
            self.offload.add(self, torch.nonzero(drop).flatten())
        self.n_evicted += len(self.positions) - len(idx)
        self._select(idx)

    def _select(self, idx):
        """Reorder / subset every per-token record to the cache indices `idx` (any order)."""
        for layer in self.layers:
            dev_idx = idx.to(layer.keys.device)
            layer.keys = layer.keys.index_select(-2, dev_idx)
            layer.values = layer.values.index_select(-2, dev_idx)
        for layer_idx, scores in self.attn.items():
            self.attn[layer_idx] = scores[idx.to(scores.device)]
        for layer_idx, rows in self.recent_attn.items():
            self.recent_attn[layer_idx] = rows[:, idx.to(rows.device)]
        for layer_idx, scores in self.attn_heads.items():
            self.attn_heads[layer_idx] = scores[:, idx.to(scores.device)]
        for layer_idx, rows in self.recent_heads.items():
            self.recent_heads[layer_idx] = rows[..., idx.to(rows.device)]
        for name, values in self.token_data.items():
            self.token_data[name] = values[idx]
        if self.head_positions is not None:
            self.head_positions = self.head_positions[..., idx]
        self.positions = self.positions[idx]

    def truncate(self, n):
        """Forget the newest n tokens (undo reading them); used after peeking at the question."""
        keep = len(self.positions) - n
        idx = torch.arange(keep)
        for layer_idx, scores in self.attn.items():       # records may lag behind (no tracking during the peek)
            self.attn[layer_idx] = scores[:keep]
        for layer_idx, rows in self.recent_attn.items():
            self.recent_attn[layer_idx] = rows[:, :keep]
        for layer_idx, scores in self.attn_heads.items():
            self.attn_heads[layer_idx] = scores[:, :keep]
        for layer_idx, rows in self.recent_heads.items():
            self.recent_heads[layer_idx] = rows[..., :keep]
        for name, values in self.token_data.items():
            self.token_data[name] = values[:keep]
        for layer in self.layers:
            layer.keys = layer.keys[..., :keep, :]
            layer.values = layer.values[..., :keep, :]
        if self.head_positions is not None:
            self.head_positions = self.head_positions[..., :keep]
        self.positions = self.positions[idx]
        self.next_position -= n

    def restore(self, keys, values, positions, token_data, attn, attn_heads):
        """Put offloaded tokens back (keys/values: layer -> (kv_heads, m, dim) on the cache's
        device), then re-sort everything by original position."""
        assert self.head_positions is None, "offloading is not supported with per-head eviction"
        n, m = len(self.positions), len(positions)
        for layer, k, v in zip(self.layers, keys, values):
            layer.keys = torch.cat([layer.keys, k[None].to(layer.keys.dtype)], dim=-2)
            layer.values = torch.cat([layer.values, v[None].to(layer.values.dtype)], dim=-2)
        for layer_idx, scores in self.attn.items():
            scores = torch.nn.functional.pad(scores, (0, n - len(scores)))
            self.attn[layer_idx] = torch.cat([scores, attn[layer_idx].to(scores.device)])
        for layer_idx, scores in self.attn_heads.items():
            scores = torch.nn.functional.pad(scores, (0, n - scores.shape[-1]))
            self.attn_heads[layer_idx] = torch.cat([scores, attn_heads[layer_idx].to(scores.device)], dim=-1)
        for layer_idx, rows in self.recent_attn.items():   # recalled tokens: no recent votes
            self.recent_attn[layer_idx] = torch.nn.functional.pad(rows, (0, n + m - rows.shape[-1]))
        for layer_idx, rows in self.recent_heads.items():
            self.recent_heads[layer_idx] = torch.nn.functional.pad(rows, (0, n + m - rows.shape[-1]))
        for name, values in self.token_data.items():
            self.token_data[name] = torch.cat([values, token_data[name].to(values.dtype)])
        self.positions = torch.cat([self.positions, positions])
        self._select(torch.argsort(self.positions))

    def keep_per_head(self, indices):
        """Every layer and key/value head keeps its own tokens.

        indices: (n_layers, kv_heads, k) column indices into the current cache
        (0 = oldest); each row is sorted here, so the order of kept tokens is preserved."""
        idx = torch.as_tensor(indices, dtype=torch.long).sort(dim=-1).values
        n, k = len(self.positions), idx.shape[-1]
        if self.head_positions is None:
            self.head_positions = self.positions.expand(idx.shape[0], idx.shape[1], n).clone()
        for layer_idx, layer in enumerate(self.layers):
            i = idx[layer_idx].to(layer.keys.device)                       # (H, k)
            g = i[None, :, :, None].expand(layer.keys.shape[0], -1, -1, layer.keys.shape[-1])
            layer.keys = layer.keys.gather(-2, g)
            layer.values = layer.values.gather(-2, g)
        for layer_idx, scores in self.attn_heads.items():
            self.attn_heads[layer_idx] = scores.gather(-1, idx[layer_idx].to(scores.device))
        for layer_idx, rows in self.recent_heads.items():
            i = idx[layer_idx].to(rows.device)
            self.recent_heads[layer_idx] = rows.gather(-1, i[None].expand(rows.shape[0], -1, -1))
        self.head_positions = self.head_positions.gather(-1, idx)
        # shared per-token records: follow layer 0 / head 0 (see the module docstring)
        first = idx[0, 0]
        for layer_idx, scores in self.attn.items():
            self.attn[layer_idx] = scores[first.to(scores.device)]
        for layer_idx, rows in self.recent_attn.items():
            self.recent_attn[layer_idx] = rows[:, first.to(rows.device)]
        for name, values in self.token_data.items():
            self.token_data[name] = values[first]
        self.n_evicted += n - k
        self.positions = self.positions[first]

    def add_attention(self, layer_idx, received, recent_rows=None, received_heads=None, recent_heads=None,
                      max_recent=32):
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

        if received_heads is not None:                  # the same, per key/value head
            prev = self.attn_heads.get(layer_idx)
            n = received_heads.shape[-1]
            prev = (torch.zeros_like(received_heads) if prev is None
                    else torch.nn.functional.pad(prev, (0, n - prev.shape[-1])))
            self.attn_heads[layer_idx] = prev + received_heads
        if recent_heads is not None:
            old = self.recent_heads.get(layer_idx)
            if old is not None:
                old = torch.nn.functional.pad(old, (0, recent_heads.shape[-1] - old.shape[-1]))
                recent_heads = torch.cat([old, recent_heads])
            self.recent_heads[layer_idx] = recent_heads[-max_recent:]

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
