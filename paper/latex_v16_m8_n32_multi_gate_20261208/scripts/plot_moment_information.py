"""Plot common-node moment coverage and paired gains from the frozen archive."""

import argparse
from collections import defaultdict
import csv
import json
from math import ceil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STYLE = {
    "zero_moment": ("Zero moments", "#424242", "v", "-.", "white"),
    "one_moment": ("One moment", "#B63F30", "s", "--", "#B63F30"),
    "two_moment": ("Two moments", "#005EA8", "o", "-", "white"),
    "shifted_exact": ("Same-shift spectral", "#6D4C97", "^", ":", "#6D4C97"),
}
GRID = np.linspace(0.0, 1.0, 201)


def read_study(results):
    """Reaggregate the archived endpoint indices and check the displayed summaries."""
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((results / "protocol.json").read_text(encoding="utf-8"))
    pools = defaultdict(dict)
    with (results / "candidate_ablation.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            seed, candidate = int(row["seed"]), int(row["candidate"])
            if candidate in pools[seed]:
                raise ValueError(f"Duplicate candidate {candidate} in pool {seed}")
            pools[seed][candidate] = [int(row[method]) for method in STYLE]

    seeds = sorted(pools)
    if seeds != list(range(summary["seeds"][0], summary["seeds"][1] + 1)):
        raise ValueError("Candidate seeds differ from the declared replication cohort")
    if len(seeds) != summary["seed_count"]:
        raise ValueError("Candidate pool count differs from the archive summary")
    endpoints = np.asarray([list(pools[seed].values()) for seed in seeds], dtype=int)
    if endpoints.shape[0] * endpoints.shape[1] != summary["candidates"]:
        raise ValueError("Candidate count differs from the archive summary")
    if np.any((endpoints < -1) | (endpoints >= GRID.size)):
        raise ValueError("At least one endpoint is outside the certification grid")
    if np.any(np.diff(endpoints, axis=2) < 0):
        raise ValueError("Certification endpoints are not nested on the common grid")

    gate_index = int(np.searchsorted(GRID, summary["gate"]))
    np.testing.assert_allclose(GRID[gate_index], summary["gate"], rtol=0, atol=1e-12)
    best = endpoints.max(axis=1)
    best_radii = GRID[np.maximum(best, 0)]
    counts_at_gate = (endpoints >= gate_index).sum(axis=(0, 1))
    pools_at_gate = (best >= gate_index).sum(axis=0)
    method_results = [summary["method_results"][method] for method in STYLE]
    means = [record["mean_pool_best_rho"] for record in method_results]
    np.testing.assert_allclose(best_radii.mean(axis=0), means, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(counts_at_gate, [r["certified_candidates_at_gate"] for r in method_results])
    np.testing.assert_array_equal(pools_at_gate, [r["certified_pools_at_gate"] for r in method_results])

    method_keys = list(STYLE)
    contrasts = [summary["paired_contrasts"][f"{upper}_minus_{lower}"]
                 for lower, upper in zip(method_keys, method_keys[1:])]
    differences = np.diff(best_radii, axis=1)
    bootstrap = protocol["bootstrap"]
    draws = np.random.default_rng(bootstrap["bootstrap_seed"]).integers(
        len(seeds), size=(bootstrap["bootstrap_replicates"], len(seeds)))
    confidence_intervals = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975], axis=0).T
    np.testing.assert_allclose(differences.mean(axis=0), [d["mean_pool_best_rho"] for d in contrasts],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(confidence_intervals, [d["rho_ci95"] for d in contrasts], rtol=0, atol=1e-12)
    coverage = np.asarray([(endpoints >= index).sum(axis=(0, 1)) for index in range(GRID.size)])
    print(f"Verified {summary['candidates']} candidate endpoints across {len(seeds)} pools. "
          f"At rho={summary['gate']:.2f}: candidate counts {counts_at_gate.tolist()}, "
          f"pool counts {pools_at_gate.tolist()}. Verified means and paired bootstrap intervals.")
    return summary, coverage, counts_at_gate, means, contrasts


def plot_moment_information(results, output):
    summary, coverage, counts_at_gate, means, contrasts = read_study(results)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelpad": 4})
    fig = plt.figure(figsize=(7.2, 2.75))
    grid = fig.add_gridspec(1, 2, left=0.098, right=0.978, top=0.745, bottom=0.19,
                           wspace=0.16, width_ratios=(1, 1.10))
    left = fig.add_subplot(grid[0])
    comparison = fig.add_subplot(grid[1])

    tracks = []
    for index, (label, color, marker, linestyle, face) in enumerate(STYLE.values()):
        track, = left.plot(GRID, coverage[:, index], drawstyle="steps-post", label=label,
                          color=color, marker=marker, ls=linestyle, lw=1.35, ms=4.1,
                          markerfacecolor=face, markevery=(5 + 4 * index, 18))
        tracks.append(track)
    left.axvline(summary["gate"], color="#858585", ls="--", lw=0.8, zorder=0)
    left.set(xlim=(0, 0.50), ylim=(-25, 1240), xticks=[0.0, 0.10, 0.20, 0.30, 0.40, 0.50],
             yticks=[0, 300, 600, 900, 1200], xlabel=r"Relative radius $\rho$",
             ylabel=f"Certified candidates / {summary['candidates']}")
    left.set_title("(a) Candidate coverage across relative radii", fontsize=9, pad=7)
    left.set_axisbelow(True)
    left.grid(axis="y", color="#DBE0E4", linewidth=0.65)
    left.legend(tracks, [str(count) for count in counts_at_gate],
                title=rf"At $\rho={summary['gate']:.2f}$", title_fontsize=9,
                loc="lower left", bbox_to_anchor=(0.025, 0.045), frameon=False,
                ncol=2, numpoints=1, handlelength=1.20, columnspacing=0.60,
                handletextpad=0.38, borderaxespad=0)

    comparison.set(xlim=(0, 1), ylim=(-0.14, 1.04))
    comparison.set_axis_off()
    comparison.text(0.075, 0.91, "Rule", va="center", fontweight="semibold")
    comparison.text(0.388, 0.91, r"Mean best $\rho$", ha="center", va="center",
                    fontweight="semibold", fontsize=8.5)
    comparison.text(0.79, 0.91, "Gain vs. row above\n(95% CI)", ha="center", va="center",
                    fontweight="semibold", fontsize=8.5, linespacing=1.05)
    comparison.hlines(0.81, 0.005, 1, color="#858D94", linewidth=0.7)

    bar_start = 0.228
    bar_width = 0.32
    radius_limit = max(0.50, ceil(10 * max(means)) / 10)
    labels = ("Zero", "One", "Two", "Spectral")
    for position, label, radius, style, contrast in zip((0.687, 0.45, 0.214, -0.022), labels,
                                                         means, STYLE.values(), (None, *contrasts)):
        _, color, marker, _, face = style
        comparison.plot(0.031, position, marker=marker, color=color, markerfacecolor=face, ms=5.4)
        comparison.text(0.075, position, label, va="center")
        comparison.barh(position - 0.065, bar_width, left=bar_start, height=0.033, color="#E2E5E8")
        comparison.barh(position - 0.065, bar_width * radius / radius_limit, left=bar_start,
                        height=0.033, color=color)
        comparison.text(0.388, position + 0.030, f"{radius:.5f}", ha="center", va="center",
                        fontweight="semibold")
        if contrast is None:
            comparison.text(0.79, position, "Baseline", ha="center", va="center",
                            fontsize=8.5, color="#5B6066")
        else:
            lo, hi = contrast["rho_ci95"]
            delta = contrast["mean_pool_best_rho"]
            comparison.text(0.79, position + 0.047, f"{delta:+.5f}", ha="center", va="center")
            comparison.text(0.79, position - 0.052, f"[{lo:.5f}, {hi:.5f}]", ha="center",
                            va="center", fontsize=8.5, color="#454A50")
        comparison.hlines(position - 0.117, 0.005, 1, color="#DDE1E4", linewidth=0.6)

    for x, label in ((bar_start, "0"), (bar_start + bar_width, f"{radius_limit:.2f}")):
        comparison.plot([x, x], [-0.143, -0.174], color="#757D85", linewidth=0.65, clip_on=False)
        comparison.text(x, -0.192, label, ha="center", va="top", fontsize=8, color="#454A50")

    right_bounds = grid[1].get_position(fig)
    fig.text((right_bounds.x0 + right_bounds.x1) / 2, 0.77,
             "(b) Pool-best radius by rule", ha="center", va="bottom")
    fig.legend(handles=tracks, loc="upper center", ncol=len(STYLE), frameon=False,
               bbox_to_anchor=(0.53, 0.99), columnspacing=1.3, handlelength=2.2)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory holding the new moment ablation outputs")
    parser.add_argument("--out", type=Path, required=True, help="Output path prefix for the PDF and PNG")
    args = parser.parse_args()
    plot_moment_information(args.results, args.out)


if __name__ == "__main__":
    main()
