"""Render the primary fixed-gate deadline curves from the benchmark CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


STYLE = {
    "MOMENT2": ("Two curvature moments", "#005EA8", "o", "-"),
    "GK_dir": ("Joint direction rule", "#B63F30", "s", "--"),
    "EXACT_TR": ("Cached TR", "#2D734B", "^", "-."),
    "EXACT_TR_FAST": ("Cached TR, optimized", "#6D4C97", "d", ":"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("budget_csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.budget_csv.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if float(row["gamma"]) == 0.5 and float(row["rho"]) == 0.30]
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelpad": 5})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), sharey=True)
    for ax, mode, title in zip(axes, ("cold", "warm"), ("Cold query", "Cache already built")):
        for method, (label, color, marker, linestyle) in STYLE.items():
            values = sorted((float(row["budget_ms"]), int(row["certified_pools"])) for row in rows
                            if row["mode"] == mode and row["method"] == method)
            if values:
                x, y = zip(*values)
                ax.plot(x, y, label=label, color=color, marker=marker, ls=linestyle,
                        lw=1.4, ms=4, mfc="white")
        ax.set_xscale("log")
        ax.set_xticks((0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticklabels(("0.1", "0.25", "0.5", "1", "2", "4", "8", "16", "32"))
        ax.set_xlim(0.09, 36)
        ax.set_ylim(-3, 104)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("CPU time budget (ms)")
        ax.grid(axis="y", color="#DFE4E9", linewidth=0.65)
    axes[0].set_ylabel("Pools delivering a certificate / 100")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.52, 0.995), columnspacing=1.4)
    fig.subplots_adjust(left=0.10, bottom=0.18, right=0.985, top=0.80, wspace=0.15)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=210, bbox_inches="tight")


if __name__ == "__main__":
    main()
