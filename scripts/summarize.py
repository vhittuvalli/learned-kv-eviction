"""Print a table of all saved benchmark results.

Usage: .venv/bin/python scripts/summarize.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent

for model_dir in sorted((ROOT / "results").glob("*")):
    rows = [json.loads(p.read_text()) for p in sorted(model_dir.glob("*.json"))]
    if not rows:
        continue
    lengths = sorted({int(k) for r in rows for k in r["needle_accuracy_by_length"]})
    print(f"\n{model_dir.name}")
    header = f"  {'policy':12s} {'budget':>6s} " + "".join(f"{'needle@'+str(n):>12s}" for n in lengths)
    print(header + f"{'perplexity':>12s}")
    for r in sorted(rows, key=lambda r: (r["policy"] != "full", r["policy"], -r["budget"])):
        acc = r["needle_accuracy_by_length"]
        cells = "".join(f"{acc.get(str(n), float('nan')):>12.0%}" for n in lengths)
        print(f"  {r['policy']:12s} {r['budget']:>6.0%} {cells}{r['perplexity']['perplexity']:>12.2f}")
