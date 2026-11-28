"""Charts and tables for the question-visible setting (Stage 12-13).

The question is read BEFORE the cache is compressed (as in the SnapKV and H2O
papers). Three separate test sets, never mixed:

    generated facts    126 held-out questions (templates unseen in training)   eval_facts.py
    unseen needle      one fact in a long essay, in a style never trained on    run_bench.py --needle unseen
    real text          120 LongBench QA questions                               eval_longbench.py

plus the cost of each policy (measure_overhead.py --scenario question_first).

Usage: .venv/bin/python scripts/plot_question_first.py
Writes figures/qfirst_benchmarks.png, figures/qfirst_speed.png, figures/qfirst_by_kind.png
and prints the summary tables (Markdown).
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kvevict.fact_eval import wilson

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "Qwen2.5-0.5B-Instruct"
FACTS = ROOT / "results" / "facts" / MODEL / "heldout" / "question_first"
NEEDLE = ROOT / "results" / MODEL / "needle_unseen"
LONGBENCH = ROOT / "results" / "longbench" / MODEL / "question_first"
OVERHEAD = ROOT / "results" / "overhead" / MODEL / "overhead_question_first.json"
OUT = ROOT / "figures"

# fixed order; color follows the policy (same colors as plot_final.py, plus learned_q)
STYLE = {
    "learned_q":     ("learned_q (ours)", "#7b4fd6", "o"),
    "snapkv":        ("SnapKV", "#1baf7a", "^"),
    "h2o":           ("H2O", "#eda100", "D"),
    "streaming_llm": ("StreamingLLM", "#e87ba4", "v"),
    "learned_lite":  ("learned_lite (no question)", "#2a78d6", "s"),
}
FULL = ("full cache", "#8a8a85")
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e6e5e0"
BUDGETS = [0.25, 0.1, 0.05]


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load():
    """{benchmark: {policy: {budget: (score, lo, hi)}}}, scores on a 0-100 scale."""
    out = {"facts": {}, "needle": {}, "longbench": {}, "n": {}}
    for f in FACTS.glob("*_b*.json"):
        d = json.loads(f.read_text())
        out["facts"].setdefault(d["policy"], {})[d["budget"]] = tuple(100 * x for x in [d["accuracy"], *d["ci95"]])
        out["n"]["facts"] = d["n"]
    for f in NEEDLE.glob("*_b*.json"):
        if f.stem.endswith("_qafter"):
            continue
        d = json.loads(f.read_text())
        cases = d["needle_cases"]
        k, n = sum(c["correct"] for c in cases), len(cases)
        out["n"]["needle"] = n
        out["needle"].setdefault(d["policy"], {})[d["budget"]] = (100 * k / n, *(100 * x for x in wilson(k, n)))
    for f in LONGBENCH.glob("*_b*.json"):
        d = json.loads(f.read_text())
        if d["policy"] == "full" or d["policy"] in STYLE:
            out["longbench"].setdefault(d["policy"], {})[d["budget"]] = (d["f1"], *d["ci95"])
            out["n"]["longbench"] = d["n"]
    return out


PANELS = [
    ("facts", "Generated facts ({n} held-out questions)", "answered correctly (%)", 100),
    ("needle", "Unseen needle ({n} cases, 1k-8k tokens)", "answered correctly (%)", 100),
    ("longbench", "Real text: LongBench QA ({n} questions)", "F1 (0-100)", 40),
]


def benchmarks(data):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (key, title, ylabel, ymax) in zip(axes, PANELS):
        runs = data[key]
        if "full" in runs:
            full = runs["full"][1.0][0]
            ax.axhline(full, color=FULL[1], linestyle="--", linewidth=1.5, label=FULL[0])
        for name, (label, color, marker) in STYLE.items():
            if name not in runs:
                continue
            b = [x for x in BUDGETS if x in runs[name]]
            ys = [runs[name][x][0] for x in b]
            ax.fill_between(b, [runs[name][x][1] for x in b], [runs[name][x][2] for x in b],
                            color=color, alpha=0.10, linewidth=0)
            ax.plot(b, ys, color=color, marker=marker, markersize=8 if name == "learned_q" else 7,
                    linewidth=3 if name == "learned_q" else 1.8, label=label, zorder=3 if name == "learned_q" else 2)
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS, [f"{x:.0%}" for x in BUDGETS])
        ax.minorticks_off()
        ax.set_xlim(0.05 * 0.85, 0.25 * 1.2)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("KV cache kept (% of document tokens)", color=INK)
        ax.set_ylabel(ylabel, color=INK)
        ax.set_title(title.format(n=data["n"].get(key, "?")), fontsize=11, color=INK, loc="left")
        style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=10, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Question visible before compression - Qwen2.5-0.5B; bands = 95% CI. "
                 "Three separate test sets; none were used for training.", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def by_kind(budget=0.05):
    runs = {}
    for f in FACTS.glob("*_b*.json"):
        d = json.loads(f.read_text())
        runs.setdefault(d["policy"], {})[d["budget"]] = d
    names = ["full"] + [n for n in STYLE if budget in runs.get(n, {})]
    kinds = sorted(runs["full"][1.0]["by_kind"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.84 / len(names)
    for i, name in enumerate(names):
        d = runs["full"][1.0] if name == "full" else runs[name][budget]
        label, color = (FULL[0], FULL[1]) if name == "full" else STYLE[name][:2]
        xs = [k + (i - (len(names) - 1) / 2) * width for k in range(len(kinds))]
        ax.bar(xs, [100 * d["by_kind"][k] for k in kinds], width=width - 0.02, color=color, label=label,
               edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(kinds)), kinds)
    ax.set_ylim(0, 105)
    ax.set_ylabel("answered correctly (%)", color=INK)
    ax.set_title(f"Generated facts by kind, keeping {budget:.0%} of the cache (question visible)",
                 fontsize=11, color=INK, loc="left")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return fig


SPEED_ORDER = ["full", "learned_q", "snapkv_batched", "snapkv", "h2o", "streaming_llm", "learned_lite"]
SPEED_LABELS = {"full": FULL[0], "snapkv_batched": "SnapKV (batched)", **{k: v[0] for k, v in STYLE.items()}}


def speed_rows(length=8000):
    rows = {r["policy"]: r for r in json.loads(OVERHEAD.read_text())["results"] if r["context_tokens"] == length}
    return [(n, rows[n]) for n in SPEED_ORDER if n in rows]


def speed(length=8000):
    rows = speed_rows(length)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    panels = [("prefill_ms", "reading document + question (s)", 1e-3, "{:.1f}"),
              ("decode_ms", "time per generated token (ms)", 1, "{:.1f}"),
              ("cache_mb", "KV cache size (MB)", 1, "{:.1f}")]
    names = [n for n, _ in rows]
    for ax, (key, title, scale, fmt) in zip(axes, panels):
        vals = [r[key] * scale for _, r in rows]
        colors = [FULL[1] if n == "full" else STYLE.get(n.replace("_batched", ""), FULL)[1] for n in names]
        bars = ax.barh(range(len(names)), vals, color=colors, height=0.66, edgecolor="white", linewidth=1)
        for bar, n in zip(bars, names):
            if n == "snapkv_batched":
                bar.set_hatch("///")
                bar.set_edgecolor("white")
        for i, v in enumerate(vals):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    axes[0].set_yticks(range(len(names)), [SPEED_LABELS[n] for n in names])
    axes[0].invert_yaxis()
    budget = rows[0][1]["budget"]
    fig.suptitle(f"Cost of each policy at {length // 1000}k tokens, keeping {budget:.0%} of the cache "
                 "(question visible, Apple M-series GPU, median of 3)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def tables(data):
    names = ["full"] + list(STYLE)
    label = {"full": FULL[0], **{k: v[0] for k, v in STYLE.items()}}
    for key, title, *_ in PANELS:
        runs = data[key]
        print(f"\n**{title.format(n=data['n'].get(key, '?'))}**\n\n| Policy | keep 25% | keep 10% | keep 5% |\n|---|---|---|---|")
        for n in names:
            if n not in runs:
                continue
            cells = [f"{runs[n][1.0][0]:.1f}"] * 3 if n == "full" else \
                    [f"{runs[n][b][0]:.1f}" if b in runs[n] else "-" for b in BUDGETS]
            print(f"| {label[n]} | " + " | ".join(cells) + " |")
    if OVERHEAD.exists():
        rows = speed_rows()
        print("\n**Cost at 8k tokens, keep 10%**\n\n| Policy | prefill (s) | policy time (ms) | ms / token | cache (MB) |"
              "\n|---|---|---|---|---|")
        for n, r in rows:
            print(f"| {SPEED_LABELS[n]} | {r['prefill_ms'] / 1e3:.2f} | {r['policy_ms']:.0f} | {r['decode_ms']:.1f} "
                  f"| {r['cache_mb']:.1f} |")


def main():
    OUT.mkdir(exist_ok=True)
    data = load()
    figs = {"qfirst_benchmarks": benchmarks(data)}
    if (FACTS / "full_b1.json").exists():
        figs["qfirst_by_kind"] = by_kind()
    if OVERHEAD.exists():
        figs["qfirst_speed"] = speed()
    for name, fig in figs.items():
        fig.savefig(OUT / f"{name}.png", dpi=150, facecolor="white", bbox_inches="tight")
        print(f"saved figures/{name}.png")
    tables(data)


if __name__ == "__main__":
    main()
