"""Charts from saved benchmark results.

Usage: .venv/bin/python scripts/plot_results.py [--model Qwen2.5-0.5B-Instruct] [--scenario question_after]

Saves into results/<model>/plots/<scenario>/:
    quality_vs_memory.png   needle accuracy and perplexity vs. cache budget
    needle_by_depth.png     which part of the document each policy forgets
"""
import argparse
import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLORS = {"sliding_window": "#c44e52", "streaming_llm": "#dd8452", "h2o": "#4c72b0", "learned": "#55a868"}

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen2.5-0.5B-Instruct")
p.add_argument("--scenario", default="question_first", choices=["question_first", "question_after"])
args = p.parse_args()

model_dir = ROOT / "results" / args.model
runs = [json.loads(f.read_text()) for f in model_dir.glob("*.json")]
full = next((r for r in runs if r["policy"] == "full"), None)   # same in both scenarios
runs = [r for r in runs if r.get("scenario", "question_first") == args.scenario]
by_policy = collections.defaultdict(list)
for r in runs:
    if r["policy"] != "full":
        by_policy[r["policy"]].append(r)
for rs in by_policy.values():
    rs.sort(key=lambda r: r["budget"])
out = model_dir / "plots" / args.scenario
out.mkdir(parents=True, exist_ok=True)

# 1. quality vs memory
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for name, rs in by_policy.items():
    b = [100 * r["budget"] for r in rs]
    kw = dict(marker="o", label=name, color=COLORS.get(name))
    ax1.plot(b, [100 * r["needle_accuracy"] for r in rs], **kw)
    if all(r.get("perplexity") for r in rs):
        ax2.plot(b, [r["perplexity"]["perplexity"] for r in rs], **kw)
if full:
    ax1.axhline(100 * full["needle_accuracy"], color="k", ls="--", lw=1, label="full cache")
    ax2.axhline(full["perplexity"]["perplexity"], color="k", ls="--", lw=1, label="full cache")
ax1.set(xlabel="cache budget (% of prompt)", ylabel="needle accuracy (%)", title="Needle in a haystack (higher is better)",
        ylim=(-5, 105))
ax2.set(xlabel="cache budget (% of prompt)", ylabel="perplexity (log scale)", title="Perplexity (lower is better)",
        yscale="log")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"{args.model}: answer quality vs. KV cache memory ({args.scenario})")
fig.tight_layout()
fig.savefig(out / "quality_vs_memory.png", dpi=140)

# 2. needle accuracy by depth, per policy and budget
budgets = sorted({r["budget"] for rs in by_policy.values() for r in rs}, reverse=True)
depths = sorted({c["depth"] for rs in by_policy.values() for r in rs for c in r["needle_cases"]})
fig, axes = plt.subplots(1, len(by_policy), figsize=(4 * len(by_policy), 3.4), squeeze=False)
for ax, (name, rs) in zip(axes[0], sorted(by_policy.items())):
    grid = np.full((len(budgets), len(depths)), np.nan)
    for r in rs:
        for j, d in enumerate(depths):
            cs = [c["correct"] for c in r["needle_cases"] if c["depth"] == d]
            grid[budgets.index(r["budget"]), j] = 100 * np.mean(cs)
    im = ax.imshow(grid, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
    for i in range(len(budgets)):
        for j in range(len(depths)):
            ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(depths)), [f"{d:.0%}" for d in depths])
    ax.set_yticks(range(len(budgets)), [f"{b:.0%}" for b in budgets])
    ax.set(xlabel="needle depth (0% = start of document)", ylabel="cache budget", title=name)
fig.suptitle(f"Needle accuracy (%) by where the needle is hidden ({args.scenario})")
fig.tight_layout()
fig.savefig(out / "needle_by_depth.png", dpi=140)
print(f"saved plots to {out.relative_to(ROOT)}/")
