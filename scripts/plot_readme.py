"""Charts for the README: the final policies against the baselines, and what each
engineering technique changed.

    readme_accuracy.png     accuracy on the three test sets, question visible (Stage 12-13)
    readme_efficiency.png   cost at 8k tokens on the Mac, question visible
    readme_gpu_scaling.png  cost from 2k to 32k tokens on an NVIDIA A40 (Stage 15)
    readme_batched.png      batched eviction (slack=32) vs evicting after every token
    readme_offload.png      CPU offloading with recall (Stage 15)
    readme_neighbors.png    the scorer seeing +-4 neighbouring tokens (Stage 8)

Every number is read from results/ -- nothing is typed in by hand. In the
"technique" charts the pale bar/line is WITHOUT the technique and the solid one
WITH it, in the policy's own color.

Usage: .venv/bin/python scripts/plot_readme.py
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from plot_question_first import FULL, GRID, INK, MUTED, STYLE, load as load_question_first, style_axes  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen2.5-0.5B-Instruct"
RES = ROOT / "results"
FACTS = RES / "facts" / MODEL / "heldout"                 # question_after (Stages 6-8, 15)
FACTS_V1 = RES / "facts" / MODEL / "heldout_v1"           # before Stage 8 (per-token scorer)
DEV = RES / "longbench" / MODEL / "fresh_dev"             # 41 dev questions, question_after
OVERHEAD = RES / "overhead" / MODEL
OUT = ROOT / "figures"

LEARNED = ("learned (full features)", "#eb6834")
NAMES = {**{k: v[0] for k, v in STYLE.items()}, "full": FULL[0], "learned": LEARNED[0],
         "learned_lite": "learned_lite (ours)"}
COLORS = {**{k: v[1] for k, v in STYLE.items()}, "full": FULL[1], "learned": LEARNED[1]}
BUDGETS = [0.25, 0.1, 0.05]
ORDER = ["learned_q", "learned_lite", "snapkv", "h2o", "streaming_llm"]


def tint(color, amount=0.6):
    """The same hue, mixed with white: used for 'without the technique'."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def score(folder, policy, budget):
    """Accuracy (%) or F1 of one saved run."""
    d = json.loads((folder / f"{policy}_b{budget}.json").read_text())
    return 100 * d["accuracy"] if "accuracy" in d else d["f1"]


def kind_score(folder, policy, budget, kind):
    d = json.loads((folder / f"{policy}_b{budget}.json").read_text())
    return 100 * d["by_kind"][kind]


def overhead(name):
    return json.loads((OVERHEAD / name).read_text())["results"]


def finish(ax, ylabel=None, title=None):
    style_axes(ax)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK)
    if title:
        ax.set_title(title, fontsize=11, color=INK, loc="left")


def budget_axis(ax, budgets=BUDGETS):
    ax.set_xticks(range(len(budgets)), [f"keep {b:.0%}" for b in budgets])


def grouped_bars(ax, series, budgets=BUDGETS, label_first=True, fmt="{:.0f}"):
    """series: list of (label, color, values per budget, hatch). Groups = budgets."""
    width = 0.84 / len(series)
    for i, (label, color, values, hatch) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(budgets))]
        bars = ax.bar(xs, values, width=width - 0.03, color=color, label=label, hatch=hatch,
                      edgecolor="white", linewidth=1)
        if label_first and i == 0:
            for bar, v in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1, fmt.format(v), ha="center", va="bottom",
                        fontsize=9, color=INK, fontweight="bold")
    budget_axis(ax, budgets)


# ---------------------------------------------------------------- 1. accuracy

def accuracy():
    data = load_question_first()
    panels = [("facts", "Generated facts", "answered correctly (%)", 100),
              ("needle", "Unseen needle in an essay", "answered correctly (%)", 100),
              ("longbench", "Real text: LongBench QA", "F1 (0-100)", 35)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (key, title, ylabel, ymax) in zip(axes, panels):
        runs = data[key]
        series = [(NAMES[n], COLORS[n], [runs[n][b][0] for b in BUDGETS], None) for n in ORDER if n in runs]
        grouped_bars(ax, series)
        full = runs["full"][1.0][0]
        ax.axhline(full, color=FULL[1], linestyle="--", linewidth=1.5, label="full cache")
        ax.text(2.45, full + 0.8, f"full {full:.0f}", ha="right", va="bottom", fontsize=9, color=MUTED)
        ax.set_ylim(0, ymax * 1.08)
        finish(ax, ylabel, f"{title} ({data['n'][key]} questions)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Accuracy with a compressed KV cache: our policies vs the baselines "
                 "(Qwen2.5-0.5B, question visible; labels = learned_q)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# -------------------------------------------------------------- 2. efficiency

def efficiency(length=8000):
    rows = {r["policy"]: r for r in overhead("overhead_question_first.json") if r["context_tokens"] == length}
    names = ["full", "learned_q", "learned_lite", "snapkv", "h2o", "streaming_llm"]
    panels = [("prefill_ms", "reading the document + compressing (s)", 1e-3, "{:.1f}"),
              ("decode_ms", "time per generated token (ms)", 1, "{:.1f}"),
              ("cache_mb", "KV cache in GPU memory (MB)", 1, "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        vals = [rows[n][key] * scale for n in names]
        ax.barh(range(len(names)), vals, color=[COLORS[n] for n in names], height=0.66,
                edgecolor="white", linewidth=1)
        for i, v in enumerate(vals):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    axes[0].set_yticks(range(len(names)), [NAMES[n] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle(f"Cost at {length // 1000}k tokens, keeping 10% of the cache (question visible, "
                 "Apple M-series, median of 3). SnapKV and H2O evict after every token, as in their papers.",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def gpu_scaling():
    rows = overhead("overhead_offload_cuda.json")
    names = ["full", "learned_lite", "streaming_llm", "h2o"]
    panels = [("prefill_ms", "reading the document + compressing (s)", 1e-3, True, ("learned_lite", "h2o")),
              ("decode_ms", "time per generated token (ms)", 1, False, ("learned_lite", "streaming_llm", "h2o")),
              ("cache_mb", "KV cache in GPU memory (MB)", 1, True, ("full", "learned_lite"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (key, title, scale, log, labelled) in zip(axes, panels):
        for n in names:
            pts = sorted((r["context_tokens"], r[key] * scale) for r in rows if r["policy"] == n)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=COLORS[n], marker=STYLE[n][2] if n in STYLE else "o", markersize=7,
                    linewidth=3 if n == "learned_lite" else 1.8, linestyle="--" if n == "full" else "-",
                    label=NAMES[n], zorder=3 if n == "learned_lite" else 2)
            if n in labelled:
                dy = -7 if (key == "decode_ms" and n == "streaming_llm") else (-9 if n == "learned_lite" else 0)
                ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points",
                            va="center", fontsize=9, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks([2000, 8000, 16000, 32000], ["2k", "8k", "16k", "32k"])
        ax.minorticks_off()
        ax.set_xlim(1700, 46000)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, None)
        ax.set_xlabel("document length (tokens)", color=INK)
        finish(ax, title=title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Scaling to 32k tokens on an NVIDIA A40, keeping 10% of the cache (question not visible, "
                 "median of 3; log scales on the left and right; the compressed policies overlap on the right)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# -------------------------------------------------------------- 3. techniques

def batched():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    pairs = [("learned_lite", "learned_lite_unbatched", "overhead.json"),
             ("snapkv", "snapkv_batched", "overhead_question_first.json")]
    for color_of, (a, b, file) in zip(["learned_lite", "snapkv"], pairs):
        rows = overhead(file)
        on, off = (b, a) if color_of == "snapkv" else (a, b)       # (batched, every token)
        for name, faded in ((off, True), (on, False)):
            pts = sorted((r["context_tokens"], r["decode_ms"]) for r in rows if r["policy"] == name)
            xs, ys = zip(*pts)
            label = f"{NAMES[color_of]}, {'evict every token' if faded else 'batched'}"
            ax.plot(xs, ys, color=tint(COLORS[color_of]) if faded else COLORS[color_of], marker="o",
                    linewidth=1.8 if faded else 3, label=label)
            ax.annotate(f"{ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1000, 2000, 4000, 8000], ["1k", "2k", "4k", "8k"])
    ax.minorticks_off()
    ax.set_xlim(850, 10500)
    ax.set_ylim(0, 40)
    ax.set_xlabel("document length (tokens)", color=INK)
    finish(ax, "time per generated token (ms)", "Speed: 1.4-2x faster generation")
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    ax = axes[1]
    budgets = [0.5, 0.25, 0.1, 0.05]
    c = COLORS["learned_lite"]
    grouped_bars(ax, [("batched", c, [score(FACTS, "learned_lite", b) for b in budgets], None),
                      ("evict every token", tint(c), [score(FACTS, "learned_lite_unbatched", b) for b in budgets],
                       None)], budgets)
    ax.set_ylim(0, 100)
    finish(ax, "answered correctly (%)", "Accuracy: unchanged (learned_lite, generated facts)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Batched eviction: when over budget, evict 32 extra tokens so the scorer runs once per 32 "
                 "tokens instead of every token (Apple M-series, keep 10%)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def offload():
    variants = [("learned_lite", "offload", "learned_lite, recall 50% of budget", None),
                ("learned_lite", "offload25", "learned_lite, recall 25%", "///"),
                ("streaming_llm", "offload", "StreamingLLM, recall 50%", None),
                ("streaming_llm", "offload25", "StreamingLLM, recall 25%", "///")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for ax, (folder, title, unit) in zip(axes, [(FACTS, "Generated facts (126 questions)", "points"),
                                                (DEV, "Real text: LongBench dev (41 questions)", "F1 points")]):
        series = []
        for base, suffix, label, hatch in variants:
            deltas = [score(folder, f"{base}_{suffix}", b) - score(folder, base, b) for b in BUDGETS]
            color = COLORS[base] if hatch is None else tint(COLORS[base], 0.35)
            series.append((label, color, deltas, hatch))
        width = 0.84 / len(series)
        for i, (label, color, values, hatch) in enumerate(series):
            xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(BUDGETS))]
            ax.bar(xs, values, width=width - 0.03, color=color, label=label, hatch=hatch,
                   edgecolor="white", linewidth=1)
            for x, v in zip(xs, values):
                ax.text(x, v + (0.6 if v >= 0 else -0.6), f"{round(v):+d}" if round(v) else "0", ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
        budget_axis(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        lim = max(abs(v) for s in series for v in s[2]) * 1.25
        ax.set_ylim(-lim, lim)
        finish(ax, f"change with offloading ({unit})", title)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=4, loc="lower center",
               bbox_to_anchor=(0.33, -0.02))

    ax = axes[2]
    rows = overhead("overhead_offload_cuda.json")
    for name, label, faded in (("learned_lite_offload", "recall 50% of budget", False),
                               ("learned_lite_offload25", "recall 25%", True)):
        pts = sorted((r["context_tokens"], r["recall_ms"]) for r in rows if r["policy"] == name)
        xs, ys = zip(*pts)
        c = COLORS["learned_lite"]
        ax.plot(xs, ys, color=tint(c, 0.35) if faded else c, marker="o", linewidth=1.8 if faded else 3,
                linestyle="--" if faded else "-", label=label)
        ax.annotate(f"{ys[-1]:.0f} ms", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2000, 8000, 16000, 32000], ["2k", "8k", "16k", "32k"])
    ax.minorticks_off()
    ax.set_xlim(1700, 48000)
    ax.set_ylim(0, 85)
    ax.set_xlabel("document length (tokens)", color=INK)
    finish(ax, "recall time, once per question (ms)", "Cost of recall (A40, learned_lite)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("CPU offloading: evicted tokens wait in CPU memory and the best blocks come back when the "
                 "question arrives (same GPU budget; question not visible)", x=0.01, ha="left", fontsize=11,
                 color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def neighbors():
    budgets = [0.5, 0.25, 0.1, 0.05]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    series = []
    for name in ("learned_lite", "learned"):
        c = COLORS[name]
        series += [(f"{NAMES[name]}, +-4 neighbours", c, [score(FACTS, name, b) for b in budgets], None),
                   (f"{NAMES[name]}, each token alone", tint(c), [score(FACTS_V1, name, b) for b in budgets],
                    None)]
    grouped_bars(axes[0], series, budgets)
    axes[0].axhline(score(FACTS, "full", 1), color=FULL[1], linestyle="--", linewidth=1.5, label="full cache")
    axes[0].set_ylim(0, 100)
    finish(axes[0], "answered correctly (%)", "All generated facts (126 questions)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))

    c = COLORS["learned_lite"]
    grouped_bars(axes[1], [("+-4 neighbours", c, [kind_score(FACTS, "learned_lite", b, "object") for b in budgets],
                            None),
                           ("each token alone", tint(c),
                            [kind_score(FACTS_V1, "learned_lite", b, "object") for b in budgets], None)], budgets)
    axes[1].set_ylim(0, 110)
    finish(axes[1], "answered correctly (%)", "Multi-word object answers (learned_lite)")
    axes[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("Neighbour context: the scorer also sees the 4 tokens on each side, so multi-word answers "
                 "are kept whole (question not visible; also adds object templates, which alone did not help)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    for name, make in [("readme_accuracy", accuracy), ("readme_efficiency", efficiency),
                       ("readme_gpu_scaling", gpu_scaling), ("readme_batched", batched),
                       ("readme_offload", offload), ("readme_neighbors", neighbors)]:
        fig = make()
        fig.savefig(OUT / f"{name}.png", dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        print(f"saved figures/{name}.png")


if __name__ == "__main__":
    main()
