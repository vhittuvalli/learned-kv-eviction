"""Which features does the learned scorer depend on?

Retrains the scorer (same settings as the saved checkpoint, including how many
neighboring tokens it sees) with one group of
features REMOVED, or with ONLY that group, and measures fact survival on the
held-out templates. Each setting is trained with 3 seeds; we report mean and
spread, which also shows how much results vary between training runs.

Usage: .venv/bin/python scripts/ablate_features.py
Saves results/learned/<model>/ablation.json and ablation.png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kvevict import learned
from kvevict.offline import DEFAULT_MODEL, ROOT, fact_survival, load_split, pool_by_doc

GROUPS = {
    "position": ["rel_position", "log_age", "is_sink"],
    "attention": ["log_attn_total", "attn_per_query", "attn_early", "attn_middle", "attn_late",
                  "log_recent_votes", "recent_votes_pooled"],
    "surprisal": ["surprisal", "surprisal_pooled"],
    "key/value norms": ["key_norm", "value_norm"],
    "token type": ["is_digit", "is_punct", "is_capitalized", "starts_word", "is_special", "n_chars"],
}
BUDGETS = [0.1, 0.25]
SEEDS = [0, 1, 2]
CKPT = ROOT / "checkpoints" / DEFAULT_MODEL / "scorer.pt"
OUT = ROOT / "results" / "learned" / DEFAULT_MODEL


def main():
    train, names = load_split("train")
    held, _ = load_split("heldout")
    _, ckpt = learned.load(CKPT)
    cfg, pool = ckpt["config"], ckpt["pool"]
    assert sorted(n for g in GROUPS.values() for n in g) == sorted(names)

    settings = {"all features": names}
    for g, cols in GROUPS.items():
        settings[f"without {g}"] = [n for n in names if n not in cols]
    for g, cols in GROUPS.items():
        settings[f"only {g}"] = cols

    results = {}
    print(f"held-out fact survival, mean +- std over {len(SEEDS)} training seeds "
          f"(context {cfg.get('context', 0)}, pool {pool})\n")
    print(f"  {'features':26s} {'keep 10%':>13s} {'keep 25%':>13s}")
    for label, cols in settings.items():
        idx = [names.index(c) for c in cols]
        runs = {b: [] for b in BUDGETS}
        for seed in SEEDS:
            model = learned.train(train["X"][:, idx], train["label_max"], train["doc"], cfg["target"],
                                  cfg["hidden"], cfg["depth"], seed=seed, context=cfg.get("context", 0))
            score = pool_by_doc(learned.predict(model, held["X"][:, idx], held["doc"]), held["doc"], pool)
            for b in BUDGETS:
                runs[b].append(fact_survival(held, score, b))
        results[label] = {str(b): {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": v}
                          for b, v in runs.items()}
        cells = "  ".join(f"{100 * np.mean(runs[b]):5.1f} +- {100 * np.std(runs[b]):4.1f}" for b in BUDGETS)
        print(f"  {label:26s} {cells}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ablation.json").write_text(json.dumps({"groups": GROUPS, "results": results}, indent=1))

    labels = list(results)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(labels) + 1.5))
    y = np.arange(len(labels))
    for off, b, color in [(-0.2, 0.1, "#4c72b0"), (0.2, 0.25, "#dd8452")]:
        m = [100 * results[l][str(b)]["mean"] for l in labels]
        s = [100 * results[l][str(b)]["std"] for l in labels]
        ax.barh(y + off, m, xerr=s, height=0.4, color=color, label=f"keep {b:.0%}", capsize=2)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("facts that survive compression (%), held-out templates")
    ax.set_title("Feature ablation: which signals does the learned policy need?")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=140)
    print(f"\nsaved {(OUT / 'ablation.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
