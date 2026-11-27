"""Final charts from the Stage 6 results (for the README).

Reads:
    results/facts/<model>/heldout/<policy>_b<budget>.json   (eval_facts.py)
    results/overhead/<model>/overhead.json                  (measure_overhead.py)
    results/learned/<model>/ablation.json                   (ablate_features.py)
    results/longbench/<model>/<policy>_b<budget>.json       (eval_longbench.py)
Writes PNGs to figures/ (tracked in git, so the README can show them).

Usage: .venv/bin/python scripts/plot_final.py
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen2.5-0.5B-Instruct"
FACTS = ROOT / "results" / "facts" / MODEL / "heldout"
OVERHEAD = ROOT / "results" / "overhead" / MODEL / "overhead.json"
ABLATION = ROOT / "results" / "learned" / MODEL / "ablation.json"
LONGBENCH = ROOT / "results" / "longbench" / MODEL
OUT = ROOT / "figures"

# fixed order: color follows the policy in every chart
STYLE = {
    "learned_lite":  ("learned (lite)", "#2a78d6", "o"),
    "learned":       ("learned", "#eb6834", "s"),
    "snapkv":        ("SnapKV", "#1baf7a", "^"),
    "h2o":           ("H2O", "#eda100", "D"),
    "streaming_llm": ("StreamingLLM", "#e87ba4", "v"),
}
FULL = ("full cache", "#8a8a85")
# only in the overhead chart: learned_lite before batched eviction (same color, dotted)
UNBATCHED = ("learned (lite), evict every token", "#2a78d6", "o")
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_facts():
    runs = {}
    for f in FACTS.glob("*_b*.json"):
        d = json.loads(f.read_text())
        runs.setdefault(d["policy"], {})[d["budget"]] = d
    return runs


def accuracy_vs_budget(runs):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    full = runs["full"][1.0]
    ax.axhline(100 * full["accuracy"], color=FULL[1], linestyle="--", linewidth=1.5)
    ax.text(0.45, 100 * full["accuracy"] - 2, f"{FULL[0]} ({full['accuracy']:.0%})", color=MUTED, fontsize=9,
            ha="center", va="top", transform=ax.get_yaxis_transform())
    for name, (label, color, marker) in STYLE.items():
        if name not in runs:
            continue
        b = sorted(runs[name])
        acc = [100 * runs[name][x]["accuracy"] for x in b]
        lo = [100 * runs[name][x]["ci95"][0] for x in b]
        hi = [100 * runs[name][x]["ci95"][1] for x in b]
        ax.fill_between(b, lo, hi, color=color, alpha=0.12, linewidth=0)
        ax.plot(b, acc, color=color, marker=marker, markersize=7, linewidth=2, label=label)
    budgets = sorted({x for n in STYLE if n in runs for x in runs[n]})
    ax.set_xscale("log")
    ax.set_xticks(budgets, [f"{x:.0%}" for x in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] * 0.85, budgets[-1] * 1.25)
    ax.set_ylim(0, 100)
    ax.set_xlabel("KV cache kept (% of document tokens)", color=INK)
    ax.set_ylabel("questions answered correctly (%)", color=INK)
    n = full["n"]
    ax.set_title(f"Held-out facts, cache compressed before the question\n"
                 f"Qwen2.5-0.5B, {n} questions, 1k-8k tokens; bands = 95% CI", fontsize=11, color=INK, loc="left")
    style_axes(ax)
    ax.legend(fontsize=9, loc="upper left", facecolor="white", edgecolor="none", framealpha=1)
    return fig


def accuracy_by_length(runs, budget=0.1):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    full = runs["full"][1.0]["by_length"]
    lengths = sorted(full, key=int)
    xs = [int(n) for n in lengths]
    ax.plot(xs, [100 * full[n] for n in lengths], color=FULL[1], linestyle="--", linewidth=1.5, marker="x",
            markersize=7, label=FULL[0])
    for name, (label, color, marker) in STYLE.items():
        if budget not in runs.get(name, {}):
            continue
        by = runs[name][budget]["by_length"]
        ys = [100 * by[n] for n in lengths]
        ax.plot(xs, ys, color=color, marker=marker, markersize=7, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{x // 1000}k" for x in xs])
    ax.minorticks_off()
    ax.set_xlim(xs[0] * 0.85, xs[-1] * 1.15)
    ax.set_ylim(0, 100)
    ax.set_xlabel("document length (tokens); the scorer was trained on 1k-4k only", color=INK)
    ax.set_ylabel("questions answered correctly (%)", color=INK)
    ax.set_title(f"Accuracy by document length, keeping {budget:.0%} of the cache", fontsize=11, color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return fig


def accuracy_by_kind(runs, budget=0.1):
    names = ["full"] + [n for n in STYLE if budget in runs.get(n, {})]
    kinds = sorted(runs["full"][1.0]["by_kind"])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        d = runs["full"][1.0] if name == "full" else runs[name][budget]
        label, color = (FULL[0], FULL[1]) if name == "full" else STYLE[name][:2]
        xs = [k + (i - (len(names) - 1) / 2) * width for k in range(len(kinds))]
        ax.bar(xs, [100 * d["by_kind"][k] for k in kinds], width=width - 0.02, color=color, label=label,
               edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylim(0, 105)
    ax.set_ylabel("questions answered correctly (%)", color=INK)
    ax.set_title(f"Accuracy by kind of fact, keeping {budget:.0%} of the cache", fontsize=11, color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


def overhead():
    rows = json.loads(OVERHEAD.read_text())["results"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = [("prefill_ms", "reading the prompt (ms)"), ("decode_ms", "time per generated token (ms)"),
              ("cache_mb", "KV cache size (MB)")]
    for ax, (key, title) in zip(axes, panels):
        for name in ["full"] + list(STYLE) + ["learned_lite_unbatched"]:
            pts = sorted((r["context_tokens"], r[key]) for r in rows if r["policy"] == name)
            if not pts:
                continue
            label, color, marker = ((FULL[0], FULL[1], "x") if name == "full" else
                                    UNBATCHED if name == "learned_lite_unbatched" else STYLE[name])
            dashes = {"full": "--", "learned_lite_unbatched": ":"}.get(name, "-")
            ax.plot(*zip(*pts), color=color, marker=marker, markersize=7, linewidth=2, label=label,
                    linestyle=dashes, markerfacecolor="white" if name == "learned_lite_unbatched" else color)
        xs = sorted({r["context_tokens"] for r in rows})
        ax.set_xscale("log")
        ax.set_xticks(xs, [f"{x // 1000}k" for x in xs])
        ax.minorticks_off()
        ax.set_xlabel("document length (tokens)", color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylim(bottom=0)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=9)
    budget = rows[0]["budget"]
    fig.suptitle(f"Cost of each policy (keeping {budget:.0%} of the cache, Apple M-series GPU)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def ablation():
    d = json.loads(ABLATION.read_text())["results"]
    labels = list(d)
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(labels) + 1.4))
    y = range(len(labels))
    for off, b, color in [(-0.2, "0.1", STYLE["learned_lite"][1]), (0.2, "0.25", STYLE["learned"][1])]:
        ax.barh([i + off for i in y], [100 * d[l][b]["mean"] for l in labels],
                xerr=[100 * d[l][b]["std"] for l in labels], height=0.38, color=color,
                label=f"keep {float(b):.0%}", capsize=2, ecolor=MUTED, edgecolor="white", linewidth=1)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("held-out facts kept (%), mean of 3 training runs", color=INK)
    ax.set_title("Feature ablation: what the learned scorer relies on\n"
                 "(scorer sees each token and 4 neighbors on each side)", fontsize=11, color=INK, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, 0.38))   # beside the short bars
    return fig


def longbench():
    runs = {}
    for f in LONGBENCH.glob("*_b*.json"):
        d = json.loads(f.read_text())
        runs.setdefault(d["policy"], {})[d["budget"]] = d
    full = runs["full"][1.0]
    names = [n for n in STYLE if n in runs]
    budgets = sorted({b for n in names for b in runs[n]}, reverse=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.axhline(full["f1"], color=FULL[1], linestyle="--", linewidth=1.5)
    ax.text(len(budgets) - 0.5, full["f1"] + 0.8, f"{FULL[0]} ({full['f1']:.1f})", color=MUTED, fontsize=9, ha="right")
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        label, color, _ = STYLE[name]
        xs = [k + (i - (len(names) - 1) / 2) * width for k in range(len(budgets))]
        f1 = [runs[name][b]["f1"] for b in budgets]
        err = [[f - runs[name][b]["ci95"][0] for f, b in zip(f1, budgets)],
               [runs[name][b]["ci95"][1] - f for f, b in zip(f1, budgets)]]
        ax.bar(xs, f1, width=width - 0.02, color=color, label=label, yerr=err, capsize=2, ecolor=MUTED,
               edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(budgets)), [f"keep {b:.0%}" for b in budgets])
    ax.set_ylim(0, 40)
    ax.set_ylabel("LongBench QA F1 (0-100)", color=INK)
    ax.set_title(f"Real text (LongBench: qasper, multifieldqa_en, 2wikimqa), {full['n']} questions\n"
                 "cache compressed before the question; scorer NOT trained on this data; bars = 95% CI",
                 fontsize=11, color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    figs = {}
    if FACTS.exists():
        runs = load_facts()
        if "full" in runs:
            figs["accuracy_vs_budget"] = accuracy_vs_budget(runs)
            figs["accuracy_by_length"] = accuracy_by_length(runs)
            figs["accuracy_by_kind"] = accuracy_by_kind(runs)
    if OVERHEAD.exists():
        figs["overhead"] = overhead()
    if ABLATION.exists():
        figs["ablation"] = ablation()
    if (LONGBENCH / "full_b1.json").exists():
        figs["longbench"] = longbench()
    for name, fig in figs.items():
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=150, facecolor="white")
        print(f"saved figures/{name}.png")


if __name__ == "__main__":
    main()
