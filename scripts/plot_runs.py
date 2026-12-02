"""Plot learning curves (vs. steps and wall-clock) from runs/<name>/log.jsonl.

usage: uv run --with matplotlib python scripts/plot_runs.py OUT.png "title" run1 run2 ... [--ylim lo hi]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(name):
    recs = [json.loads(line) for line in open(Path("runs") / name / "log.jsonl")]
    tr = [(r["step"], r["time"], r["train_loss"]) for r in recs if "train_loss" in r]
    va = [(r["step"], r["time"], r["valid_loss"]) for r in recs if "valid_loss" in r]
    return tr, va


def main():
    args = sys.argv[1:]
    ylim = None
    if "--ylim" in args:
        i = args.index("--ylim")
        ylim = (float(args[i + 1]), float(args[i + 2]))
        args = args[:i] + args[i + 3 :]
    out, title, names = args[0], args[1], args[2:]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        tr, va = load(name)
        (line,) = axes[0].plot([s for s, _, _ in tr], [x for _, _, x in tr], alpha=0.35, lw=1)
        c = line.get_color()
        if va:
            axes[0].plot([s for s, _, _ in va], [x for _, _, x in va], "-o", ms=3, color=c, label=name)
            axes[1].plot([t / 60 for _, t, _ in va], [x for _, _, x in va], "-o", ms=3, color=c, label=name)
        else:
            axes[0].plot([], [], color=c, label=name + " (diverged)")
    axes[0].set_xlabel("step")
    axes[1].set_xlabel("wall-clock (min)")
    for ax in axes:
        ax.set_ylabel("loss (faint: train, markers: valid)")
        ax.grid(alpha=0.3)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
