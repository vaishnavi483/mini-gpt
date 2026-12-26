"""
Compares all trained models: prints a results table and plots their
validation loss curves on one graph.

Usage:
  python compare.py results/bigram_history.json results/attention_history.json results/gpt_small_history.json
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        d = json.load(f)
    # Milestone 1 history files are a plain list (bigram)
    if isinstance(d, list):
        return {"model": "bigram", "params": 4225, "history": d,
                "train_time_sec": None, "name": path}
    d["name"] = path
    return d


def main():
    paths = sys.argv[1:]
    if not paths:
        print(__doc__)
        sys.exit(1)

    runs = [load(p) for p in paths]

    # ---- Table ----
    header = f"{'Run':35s} {'Model':10s} {'Params':>10s} {'Train':>8s} {'Val':>8s} {'Time(s)':>8s}"
    print(header)
    print("-" * len(header))
    lines = ["| Run | Model | Params | Train loss | Val loss | Time (s) |",
             "|---|---|---|---|---|---|"]
    for r in runs:
        last = r["history"][-1]
        t = r.get("train_time_sec")
        t_str = f"{t:.0f}" if t is not None else "-"
        run_name = r["name"].split("/")[-1].replace("_history.json", "")
        print(f"{run_name:35s} {r['model']:10s} {r['params']:>10,} "
              f"{last['train']:>8.4f} {last['val']:>8.4f} {t_str:>8s}")
        lines.append(f"| {run_name} | {r['model']} | {r['params']:,} | "
                     f"{last['train']:.4f} | {last['val']:.4f} | {t_str} |")

    with open("results/comparison_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    # ---- Plot ----
    plt.figure(figsize=(8, 4.5))
    for r in runs:
        run_name = r["name"].split("/")[-1].replace("_history.json", "")
        steps = [h["step"] for h in r["history"]]
        plt.plot(steps, [h["val"] for h in r["history"]], label=f"{run_name} (val)")
    plt.axhline(math.log(65), linestyle="--", color="gray", label="random guess")
    plt.xlabel("step")
    plt.ylabel("validation loss")
    plt.title("Validation loss: all models")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/comparison.png", dpi=150)

    print("\nSaved: results/comparison_table.md, results/comparison.png")


if __name__ == "__main__":
    main()