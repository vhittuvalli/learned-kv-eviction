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
"""
import pathlib

import numpy as np
import torch
from torch import nn

TARGETS = ("log", "rank", "top")
TOP_FRACTION = 0.1


class Scorer(nn.Module):
    def __init__(self, n_features, hidden=64, depth=2, columns=None):
        super().__init__()
        columns = list(range(n_features)) if columns is None else list(columns)
        layers, width = [], len(columns)
        for _ in range(depth):
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("columns", torch.tensor(columns, dtype=torch.long))
        self.register_buffer("mean", torch.zeros(len(columns)))
        self.register_buffer("std", torch.ones(len(columns)))
        self.config = {"n_features": n_features, "hidden": hidden, "depth": depth, "columns": columns}

    def forward(self, x):
        """x: (n, n_features) raw features -> (n,) importance scores (higher = keep)."""
        return self.net((x[:, self.columns] - self.mean) / self.std).squeeze(-1)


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
          columns=None):
    """Fit a Scorer on telemetry arrays. Returns the trained model (CPU, eval mode)."""
    torch.manual_seed(seed)
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(make_target(target, label, doc))
    model = Scorer(X.shape[1], hidden, depth, columns)
    model.mean.copy_(X[:, model.columns].mean(0))
    model.std.copy_(X[:, model.columns].std(0).clamp(min=1e-6))
    model.config["target"] = target
    loss_fn = nn.BCEWithLogitsLoss() if target == "top" else nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((len(X) + batch - 1) // batch))
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(batch):
            loss = loss_fn(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def predict(model, X):
    return model(torch.as_tensor(X, dtype=torch.float32)).numpy()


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
    model = Scorer(cfg["n_features"], cfg["hidden"], cfg["depth"], cfg["columns"])
    model.load_state_dict(ckpt["state"])
    model.config = cfg
    return model.eval(), ckpt
