"""Which features find the important tokens? A first look at the telemetry.

For each document, keep only the top `budget` fraction of tokens ranked by one
score, and measure FACT SURVIVAL: the share of hidden facts whose answer
tokens were ALL kept (if any digit of a number is lost, the fact is lost).

Scores compared:
    oracle   the future-attention label itself (best possible; uses the future)
    random   the floor
    each single feature (its direction, high-is-important or low-is-important,
             is chosen on the TRAIN split, then applied unchanged to heldout)

Also reports each feature's rank correlation with the label.

Usage: .venv/bin/python scripts/explore_telemetry.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kvevict.offline import DEFAULT_MODEL, ROOT, fact_survival, load_split as load

OUT = ROOT / "results" / "telemetry" / DEFAULT_MODEL
BUDGETS = [0.1, 0.25]


def ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def spearman(x, y):
    return np.corrcoef(ranks(x), ranks(y))[0, 1]


def per_doc_spearman(d, x):
    vals = []
    for doc in np.unique(d["doc"]):
        m = d["doc"] == doc
        if np.std(x[m]) > 0:
            vals.append(spearman(x[m], d["label_max"][m]))
    return float(np.mean(vals)) if vals else 0.0


def main():
    train, names = load("train")
    held, _ = load("heldout")
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # direction of each feature, decided on train only
    corr = {n: per_doc_spearman(train, train["X"][:, i]) for i, n in enumerate(names)}
    sign = {n: (1 if c >= 0 else -1) for n, c in corr.items()}

    def scores(d):
        out = {"oracle": d["label_max"], "random": rng.random(len(d["label_max"]))}
        for i, n in enumerate(names):
            out[n] = sign[n] * d["X"][:, i]
        return out

    table = {}
    for split, d in [("train", train), ("heldout", held)]:
        for method, s in scores(d).items():
            table.setdefault(method, {})[split] = {b: fact_survival(d, s, b) for b in BUDGETS}

    order = sorted(table, key=lambda m: -table[m]["heldout"][0.1])
    print(f"Fact survival when keeping the top 10% / 25% of tokens by one score\n")
    print(f"  {'score':22s} {'corr':>6s} {'train@10%':>10s} {'train@25%':>10s} {'held@10%':>10s} {'held@25%':>10s}")
    for m in order:
        c = f"{corr[m]:+.2f}" if m in corr else "  -  "
        t, h = table[m]["train"], table[m]["heldout"]
        print(f"  {m:22s} {c:>6s} {t[0.1]:>10.0%} {t[0.25]:>10.0%} {h[0.1]:>10.0%} {h[0.25]:>10.0%}")

    (OUT / "single_feature_survival.json").write_text(json.dumps(
        {"correlation_with_label": corr, "fact_survival": table}, indent=1))

    fig, ax = plt.subplots(figsize=(8, 0.32 * len(order) + 1.5))
    y = np.arange(len(order))
    for off, b, color in [(-0.2, 0.1, "#4c72b0"), (0.2, 0.25, "#dd8452")]:
        ax.barh(y + off, [100 * table[m]["heldout"][b] for m in order], height=0.4, color=color,
                label=f"keep top {b:.0%}")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel("facts that survive compression (%), held-out templates")
    ax.set_title("How well does each single score keep the hidden facts?")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "single_feature_survival.png", dpi=140)
    print(f"\nsaved {OUT.relative_to(ROOT)}/single_feature_survival.png")


if __name__ == "__main__":
    main()
