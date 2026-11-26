"""The learned scorer: a small network that predicts how important a cached
token will be, from its features (features.py).

Training data is the Stage 4 telemetry: features at compression time, and a
label = attention the token later received from the question + answer.

The raw label is dominated by a few tokens (the first 4 "sink" tokens get about
half of all attention), so we compare several TARGETS, all derived from it:

    log      regression on log(1 + label): squashes the huge sink values
    rank     regression on the token's percentile rank inside its document:
             only the ORDER matters, which is all eviction needs
    top      classification: is the token in its document's top 10% by label?

Features are standardized with the training mean/std, which are saved with
the weights so the policy sees exactly the same inputs. A scorer can use a
subset of the features (`columns`); it always takes the full feature matrix
and picks its own columns.

CONTEXT: features describe one token at a time, so a plain word like
"kettle" looks the same whether it is a hidden answer or part of the story.
With context=k, the scorer also sees the features of the k tokens before and
after each token (within the same document; zeros past the edges), so it can
learn that whatever follows "kept in the" matters.
"""
import pathlib

import numpy as np
import torch
from torch import nn

TARGETS = ("log", "rank", "top")
TOP_FRACTION = 0.1


class Scorer(nn.Module):
    def __init__(self, n_features, hidden=64, depth=2, columns=None, context=0):
        super().__init__()
        columns = list(range(n_features)) if columns is None else list(columns)
        self.context = context
        layers, width = [], len(columns) * (2 * context + 1)
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(len(columns)))
        self.register_buffer("std", torch.ones(len(columns)))
        self.config = {"n_features": n_features, "hidden": hidden, "depth": depth, "columns": columns,
                       "context": context}

    def inputs(self, x, doc=None):
        """Network inputs: standardized features of each token and of its context neighbors.

        x: (n, n_features) raw features of consecutive tokens; doc: (n,) document id of
        each token (None = all one document). Neighbors never cross a document boundary."""
        z = (x[:, self.columns] - self.mean) / self.std
        if not self.context:
            return z
        doc = torch.zeros(len(z), dtype=torch.long) if doc is None else torch.as_tensor(doc).to(z.device)
        parts = [z]
        for o in [*range(1, self.context + 1), *range(-1, -self.context - 1, -1)]:
            shifted = torch.zeros_like(z)            # row i gets token i - o (o > 0: a token before)
            same = torch.zeros(len(z), dtype=torch.bool, device=z.device)
            if o > 0:
                shifted[o:], same[o:] = z[:-o], doc[o:] == doc[:-o]
            else:
                shifted[:o], same[:o] = z[-o:], doc[:o] == doc[-o:]
            parts.append(shifted * same[:, None])
        return torch.cat(parts, 1)

    def forward(self, x, doc=None):
        """x: (n, n_features) raw features -> (n,) importance scores (higher = keep)."""
        return self.net(self.inputs(x, doc)).squeeze(-1)


def doc_rank(label, doc):
    """Percentile rank (0..1) of each token's label within its document."""
    out = np.zeros(len(label), np.float32)
    for d in np.unique(doc):
        m = np.where(doc == d)[0]
        r = np.empty(len(m))
        r[np.argsort(label[m], kind="stable")] = np.arange(len(m))
        out[m] = r / max(1, len(m) - 1)
    return out


def make_target(kind, label, doc):
    if kind == "log":
        return np.log1p(label).astype(np.float32)
    if kind == "rank":
        return doc_rank(label, doc)
    if kind == "top":
        return (doc_rank(label, doc) >= 1 - TOP_FRACTION).astype(np.float32)
    raise ValueError(kind)


def train(X, label, doc, target="rank", hidden=64, depth=2, epochs=8, batch=1024, lr=2e-3, seed=0,
          columns=None, context=0):
    """Fit a Scorer on telemetry arrays. Returns the trained model (CPU, eval mode)."""
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(make_target(target, label, doc))
    model = Scorer(X.shape[1], hidden, depth, columns, context)
    model.mean.copy_(X[:, model.columns].mean(0))
    model.std.copy_(X[:, model.columns].std(0).clamp(min=1e-6))
    Z = model.inputs(X, doc)                       # built once: batches are random tokens from all docs
    model.config["target"] = target
    loss_fn = nn.BCEWithLogitsLoss() if target == "top" else nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(X) + batch - 1) // batch))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(batch):
            loss = loss_fn(model.net(Z[idx]).squeeze(-1), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, X, doc=None):
    return model(torch.as_tensor(X, dtype=torch.float32), doc).numpy()


def save(model, path, **extra):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state": model.state_dict(), **extra}, path)


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if "columns" not in cfg:                       # checkpoints saved before columns existed
        cfg["columns"] = list(range(cfg["n_features"]))
        ckpt["state"]["columns"] = torch.tensor(cfg["columns"])
    model = Scorer(cfg["n_features"], cfg["hidden"], cfg["depth"], cfg["columns"], cfg.get("context", 0))
    model.load_state_dict(ckpt["state"])
    model.config = cfg
    return model.eval(), ckpt
