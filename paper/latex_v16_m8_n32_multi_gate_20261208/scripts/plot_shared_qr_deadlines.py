"""Render two-cohort cold first-return delivery curves across all five rules."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

BUDGETS_MS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)

STYLE = (
    ("CM1", "#2E7049", "^", (0, (3.7, 1.6))),
    ("CM2", "#005EA8", "o", "-"),
    ("TR-Fast", "#6E7681", "s", (0, (1.0, 1.65))),
    ("TR-Shared", "#B44724", "D", (0, (6.4, 1.6, 1.0, 1.6))),
    ("TR-Block", "#7A3E9D", "v", (0, (4.8, 1.8))),
)


def load_counts(csv_path: Path):
    out = {"primary": {}, "confirmation": {}}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cohort = row["cohort"]
            method = row["method"]
            out.setdefault(cohort, {})[method] = tuple(
                int(row[f"ms_{str(b).replace('.', 'p')}"]) for b in BUDGETS_MS
            )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    counts = load_counts(args.csv)
    plt.rcParams.update({
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    panels = (
        ("primary", "Primary cohort"),
        ("confirmation", "Confirmation cohort"),
    )
    for ax, (cohort_key, title) in zip(axes, panels):
        for method, color, marker, linestyle in STYLE:
            y = counts[cohort_key][method]
            ax.plot(
                BUDGETS_MS,
                y,
                label=method,
                color=color,
                marker=marker,
                ls=linestyle,
                lw=1.45,
                ms=4.5,
                mfc="white",
            )
        focus_budget = 0.5
        ax.axvline(focus_budget, color="#9A9EA4", lw=0.75, ls=":", zorder=0.5)
        focus_index = BUDGETS_MS.index(focus_budget)
        cm2 = counts[cohort_key]["CM2"][focus_index]
        shared = counts[cohort_key]["TR-Shared"][focus_index]
        ax.text(0.97, 0.085, f"0.5 ms: CM2 {cm2}, TR-Shared {shared}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="#313940")
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS_MS)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xticklabels(("0.1", "0.25", "0.5", "1", "2", "4"))
        ax.minorticks_off()
        ax.set_xlim(0.09, 4.4)
        ax.set_ylim(-4, 104)
        ax.set_yticks((0, 20, 40, 60, 80, 100))
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.set_xlabel("Cold-query budget (ms)")
        ax.grid(axis="y", color="#DFE4E9", linewidth=0.65)
    axes[0].set_ylabel("Pools returning a candidate / 100")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.52, 1.00),
        columnspacing=1.25,
    )
    fig.suptitle(r"Cold first-return delivery at $\gamma=1$, $\rho=0.30$",
                 y=0.913, fontsize=10)
    fig.subplots_adjust(left=0.085, bottom=0.17, right=0.99, top=0.744, wspace=0.16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
