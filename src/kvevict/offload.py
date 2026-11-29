"""Offloading: evicted tokens move to CPU memory instead of being deleted.

Without offloading an eviction mistake is permanent. With it, the cache on the
GPU still has a hard budget, but evicted tokens wait in (bigger, slower) CPU
memory and can be brought back when the question arrives.

How the right tokens are found again (as in Quest, Tang et al. 2024)
--------------------------------------------------------------------
Evicted tokens are grouped into blocks of `block` neighbours. For every block,
layer and key/value head we keep a tiny summary: the smallest and the largest
value of each key dimension. For a query q, the largest possible attention
score of any key in the block is

    sum_d max(q_d * min_d, q_d * max_d)  =  q+ . max  +  q- . min

(q+ = positive parts of q, q- = negative parts), so blocks can be scored
without looking at their keys. When the question arrives:

    1. the model reads the question once ("peek") and we capture its queries,
    2. every offloaded block gets the attention share the question's queries
       would give it at most (softmax over the blocks plus the tokens still on
       the GPU, summed over queries, heads and layers),
    3. the best blocks are copied back to the GPU, as many as the budget allows,
    4. the peek is undone and the question is read for real, now seeing the
       recalled tokens.

The summaries live in CPU memory and are copied to the GPU only for scoring, so
the GPU holds nothing but the budgeted cache. The store counts the bytes moved
each way and the time recall takes (see `stats`).
"""
import time

import torch


class OffloadStore:
    def __init__(self, block=16):
        self.block = block
        self.keys, self.values = [], []        # layer -> (kv_heads, N, dim), CPU
        self.positions = torch.empty(0, dtype=torch.long)
        self.token_data = {}
        self.attn, self.attn_heads = {}, {}    # layer -> (N,), (kv_heads, N): attention so far (for H2O)
        self.block_start = torch.empty(0, dtype=torch.long)
        self.block_len = torch.empty(0, dtype=torch.long)
        self.alive = torch.empty(0, dtype=torch.bool)
        self.kmin, self.kmax = [], []          # layer -> (kv_heads, n_blocks, dim), CPU
        self.stats = {"offloaded": 0, "recalled": 0, "bytes_out": 0, "bytes_in": 0, "summary_bytes": 0,
                      "recall_ms": 0.0}

    def __len__(self):
        return len(self.positions)

    def add(self, cache, drop):
        """Copy the cached tokens at indices `drop` (sorted, 0 = oldest) to CPU memory."""
        if len(drop) == 0:
            return
        pin = torch.cuda.is_available()
        n_old = len(self.positions)
        starts = torch.arange(0, len(drop), self.block)
        lens = torch.clamp(len(drop) - starts, max=self.block)
        for layer_idx, layer in enumerate(cache.layers):
            d = drop.to(layer.keys.device)
            k = layer.keys[0].index_select(-2, d).cpu()                  # (kv, m, dim)
            v = layer.values[0].index_select(-2, d).cpu()
            if pin:
                k, v = k.pin_memory(), v.pin_memory()
            self.stats["bytes_out"] += k.nbytes + v.nbytes
            # block summaries: per-dimension min and max key over each block
            pad = (-len(drop)) % self.block
            kf = torch.nn.functional.pad(k.float(), (0, 0, 0, pad), value=float("nan"))
            kf = kf.view(k.shape[0], -1, self.block, k.shape[-1])
            kmin, kmax = kf.nan_to_num(float("inf")).amin(2), kf.nan_to_num(float("-inf")).amax(2)
            if layer_idx < len(self.keys):
                self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=1)
                self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=1)
                self.kmin[layer_idx] = torch.cat([self.kmin[layer_idx], kmin], dim=1)
                self.kmax[layer_idx] = torch.cat([self.kmax[layer_idx], kmax], dim=1)
            else:
                self.keys.append(k), self.values.append(v), self.kmin.append(kmin), self.kmax.append(kmax)
        for name, values in cache.token_data.items():
            old = self.token_data.get(name)
            new = values[drop]
            self.token_data[name] = new if old is None else torch.cat([old, new])
        for layer_idx, scores in cache.attn.items():
            new = scores[drop.to(scores.device)].cpu()
            self.attn[layer_idx] = torch.cat([self.attn.get(layer_idx, torch.empty(0)), new])
        for layer_idx, scores in cache.attn_heads.items():
            new = scores[:, drop.to(scores.device)].cpu()
            old = self.attn_heads.get(layer_idx, torch.empty(new.shape[0], 0))
            self.attn_heads[layer_idx] = torch.cat([old, new], dim=1)
        self.positions = torch.cat([self.positions, cache.positions[drop]])
        self.block_start = torch.cat([self.block_start, starts + n_old])
        self.block_len = torch.cat([self.block_len, lens])
        self.alive = torch.cat([self.alive, torch.ones(len(starts), dtype=torch.bool)])
        self.stats["offloaded"] += len(drop)

    def block_scores(self, cache, queries):
        """Estimated attention share of every block, from the question's queries.

        queries: layer -> (1, q_heads, q_len, dim), post-RoPE (attention.capture)."""
        total = None
        for layer_idx, q in queries.items():
            dev = q.device
            q = q[0].float()                                             # (H, q, dim)
            groups = q.shape[0] // self.kmin[layer_idx].shape[0]
            kmin = self.kmin[layer_idx].to(dev).float().repeat_interleave(groups, 0)   # (H, nb, dim)
            kmax = self.kmax[layer_idx].to(dev).float().repeat_interleave(groups, 0)
            self.stats["summary_bytes"] += 2 * self.kmin[layer_idx].nbytes
            scale = q.shape[-1] ** -0.5
            upper = (q.clamp(min=0) @ kmax.transpose(1, 2) + q.clamp(max=0) @ kmin.transpose(1, 2)) * scale
            upper = upper.masked_fill(~self.alive.to(dev), float("-inf"))
            kept = cache.layers[layer_idx].keys[0].float().repeat_interleave(groups, 0)  # (H, n, dim)
            exact = (q @ kept.transpose(1, 2)) * scale
            share = torch.cat([upper, exact], dim=-1).softmax(-1)[..., : upper.shape[-1]]
            s = share.sum(dim=(0, 1))
            total = s if total is None else total + s
        return total.cpu()

    def recall(self, cache, queries, room):
        """Bring back the best blocks, at most `room` tokens. Returns how many came back."""
        start = time.perf_counter()
        if room <= 0 or not self.alive.any():
            return 0
        scores = self.block_scores(cache, queries)
        order = torch.argsort(scores, descending=True)
        chosen, used = [], 0
        for b in order.tolist():
            if not self.alive[b]:
                break                                                    # dead blocks score -inf: all after are dead
            n = int(self.block_len[b])
            if used + n <= room:
                chosen.append(b)
                used += n
        if not chosen:
            return 0
        self.alive[chosen] = False
        idx = torch.cat([torch.arange(int(self.block_start[b]), int(self.block_start[b] + self.block_len[b]))
                         for b in chosen])
        dev = cache.layers[0].keys.device
        keys = [k.index_select(1, idx).to(dev, non_blocking=True) for k in self.keys]
        values = [v.index_select(1, idx).to(dev, non_blocking=True) for v in self.values]
        self.stats["bytes_in"] += sum(k.nbytes + v.nbytes for k, v in zip(keys, values))
        cache.restore(keys, values, self.positions[idx],
                      {name: v[idx] for name, v in self.token_data.items()},
                      {layer: a[idx] for layer, a in self.attn.items()},
                      {layer: a[:, idx] for layer, a in self.attn_heads.items()})
        self.stats["recalled"] += len(idx)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elif dev.type == "mps":
            torch.mps.synchronize()
        self.stats["recall_ms"] += 1e3 * (time.perf_counter() - start)
        return len(idx)


class Offload:
    """Any eviction policy, with offloading and recall when the question arrives.

    The base policy compresses the document to (1 - share) of the budget; the
    rest of the budget is filled with recalled blocks once the question is
    known. Room is left for the question and the start of the answer; the
    cache never holds more than `budget` tokens (the same hard cap as without
    offloading).
    Recall only happens when the question comes after compression
    (question_after); with nothing to recall this is just the base policy at a
    smaller budget.
    """

    def __init__(self, base_ctor, budget_tokens, share=0.5, block=16):
        self.budget = budget_tokens
        self.base = base_ctor(max(1, budget_tokens - int(share * budget_tokens)))
        self.needs_attention = getattr(self.base, "needs_attention", False)
        self.block = block
        self.recalled = False

    def __call__(self, cache, step):
        if cache.offload is None:
            cache.offload = OffloadStore(self.block)
        if self.recalled and len(cache) <= self.budget:
            return
        self.base(cache, step)

    def recall(self, cache, queries, n_question, max_new):
        """Called by the generation loop once the question has been peeked at.

        Room is left for the question plus a little of the answer (at most 1/8 of
        the budget); a longer answer makes the base policy evict as usual, so the
        cache still never holds more than `budget` tokens."""
        reserve = n_question + min(max_new, max(1, self.budget // 8))
        if cache.offload is not None:
            cache.offload.recall(cache, queries, self.budget - len(cache) - reserve)
        self.recalled = True
        self.base.budget = self.budget       # from now on the base policy only enforces the full cap


def offload_stats(cache):
    """The store's counters (empty without offloading), for result records."""
    return dict(cache.offload.stats) if getattr(cache, "offload", None) is not None else {}
