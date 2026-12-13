"""Verify the archived matched workload and draw its timing and traversal panels."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


METHODS = {
    "GK_dir": ("GK-D", "#B63F30", "//"),
    "EXACT_TR_FAST": ("TR-Fast", "#6D4C97", ".."),
    "MOMENT2": ("CM2", "#005EA8", ""),
}
STAGES = {
    "cold_full": ("prepare_ms", "gate_ms", "total_ms"),
    "cold_lazy": ("total_ms",),
    "warm": ("gate_ms", "total_ms"),
}
COUNT_FIELDS = ("checked_candidates", "checked_users")
TIMING_MODES = {
    "cold_full": "Cold full",
    "cold_lazy": "Cold on\ndemand",
    "warm": "Warm",
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle)


def checked_equal(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, err_msg=str(name))


def load_workload(archive, results=None, reference=None):
    if results is None:
        results = archive / "results_v634_fixed_workload/results"
    if reference is None:
        reference = archive / "results_v633_fresh_validation/benchmark/candidate_audit.csv"
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    protocol = summary["protocol"]
    first_seed, last_seed = protocol["seeds"]
    seeds = range(first_seed, last_seed + 1)
    repeats = protocol["repeats"]
    candidates = protocol["candidate_checks"]
    user_gates = protocol["user_checks"]
    gamma, rho = (protocol["gates"][key] for key in ("gamma", "rho"))

    prior_decisions = {}
    for row in read_rows(reference):
        if (float(row["gamma"]), float(row["rho"])) == (gamma, rho):
            key = int(row["seed"]), int(row["candidate"])
            if key in prior_decisions:
                raise ValueError(f"Duplicate candidate audit row {key}")
            prior_decisions[key] = row
    masks = {
        (seed, method): "".join(
            "1" if prior_decisions[seed, candidate][method] == "True" else "0"
            for candidate in range(candidates)
        )
        for seed in seeds for method in METHODS
    }

    timing = {}
    decision_matches = 0
    for row in read_rows(results / "fixed_workload_timing.csv"):
        seed, repeat = int(row["seed"]), int(row["repeat"])
        method, mode = row["method"], row["mode"]
        key = seed, method, mode, repeat
        mask = row["accepted_mask"]
        if (key in timing or mask != masks[seed, method] or
                int(row["accepted_candidates"]) != mask.count("1") or
                int(row["candidate_checks"]) != candidates or
                int(row["user_checks"]) != user_gates):
            raise ValueError(f"Inconsistent timing record {key}")
        timing[key] = row
        decision_matches += len(mask)
    checked_equal(decision_matches, summary["archive_candidate_decision_matches"], "candidate decisions")
    checked_equal(len(timing), len(seeds) * len(METHODS) * len(STAGES) * repeats, "timing rows")
    stored_medians = {
        (int(row["seed"]), row["method"], row["mode"]): row
        for row in read_rows(results / "fixed_workload_seed_medians.csv")
    }

    counts = defaultdict(list)
    seen = set()
    users_per_candidate = user_gates // candidates
    for row in read_rows(results / "first_return_counts.csv"):
        method = row["method"]
        key = int(row["seed"]), method
        first_pass = masks[key].find("1")
        found = first_pass >= 0
        selected = int(row["selected"]) if row["selected"] else -1
        visited, users = (int(row[field]) for field in COUNT_FIELDS)
        if (key in seen or selected != first_pass or visited != (first_pass + 1 if found else candidates) or
                row["available"] != str(found) or not visited <= users <= visited * users_per_candidate):
            raise ValueError(f"Inconsistent first-return record {key}")
        seen.add(key)
        counts[method].append((visited, users, found))
    checked_equal(len(seen), len(masks), "first-return rows")
    checked_equal(len(seen), summary["first_return_selection_matches"], "first-return selections")

    metrics = {}
    for method in METHODS:
        recorded = summary["latency"][method]
        sample = np.asarray(counts[method])
        checked_equal(sample[:, 2].sum(), recorded["first_return"]["available_pools"], method)
        method_counts = {}
        for index, field in enumerate(COUNT_FIELDS):
            mean = sample[:, index].mean()
            stats = recorded["first_return"][field]
            checked_equal([mean, *np.quantile(sample[:, index], [0.5, 0.95])],
                          [stats["mean"], stats["p50"], stats["p95"]], (method, field))
            method_counts[field] = mean
        modes = {}
        for mode, fields in STAGES.items():
            modes[mode] = {}
            for field in fields:
                seed_medians = np.median([
                    [float(timing[seed, method, mode, repeat][field]) for repeat in range(repeats)]
                    for seed in seeds
                ], axis=1)
                expected = [float(stored_medians[seed, method, mode][field]) for seed in seeds]
                checked_equal(seed_medians, expected, (method, mode, field, "seed medians"))
                p50, p95 = np.quantile(seed_medians, [0.5, 0.95])
                stats = recorded[mode][field]
                checked_equal([p50, p95], [stats["p50_ms"], stats["p95_ms"]], (method, mode, field))
                modes[mode][field] = p50
        metrics[method] = {**modes, "counts": method_counts}
    print(f"Verified {len(timing):,} timings, {decision_matches:,} candidate decisions, "
          f"{len(seen)} first-return records, and the nested medians.")
    return user_gates, metrics


def render(user_gates, metrics, output):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelpad": 4, "hatch.linewidth": 0.55})
    fig, (time_ax, count_ax) = plt.subplots(1, 2, figsize=(7.2, 2.65),
                                           gridspec_kw={"width_ratios": (1.94, 1)})
    fig.subplots_adjust(left=0.116, right=0.989, bottom=0.20, top=0.78, wspace=0.23)
    time_ax.set_title(f"(a) Total time for all {user_gates} user gates", fontsize=9, pad=7)
    count_ax.set_title("(b) First-return traversal counts", fontsize=9, pad=7)

    mode_positions = np.arange(len(TIMING_MODES))
    count_positions = np.arange(len(COUNT_FIELDS))
    for i, (method, (label, color, hatch)) in enumerate(METHODS.items()):
        style = {"color": color, "alpha": 0.77, "edgecolor": "#252525", "hatch": hatch,
                 "linewidth": 0.55}
        times = [metrics[method][mode]["total_ms"] for mode in TIMING_MODES]
        bars = time_ax.barh(mode_positions + (i - 1) * 0.26, times, height=0.20,
                            label=label, **style)
        time_ax.bar_label(bars, fmt="%.3f", padding=3)

        values = [metrics[method]["counts"][field] for field in COUNT_FIELDS]
        bars = count_ax.bar(count_positions + (i - 1) * 0.31, values, width=0.22, **style)
        count_ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)

    handles, labels = time_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.975),
               ncols=3, frameon=False, handlelength=1.5, handletextpad=0.4,
               columnspacing=1.2, borderaxespad=0)
    right_edge = max(metrics[method][mode]["total_ms"] for method in METHODS for mode in TIMING_MODES)
    time_ax.set(xlim=(0, right_edge * 1.17), ylim=(2.45, -0.45),
                yticks=mode_positions, yticklabels=list(TIMING_MODES.values()), xlabel="Wall time (ms)")
    time_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    time_ax.tick_params(axis="y", length=0, pad=6)
    max_count = max(metrics[method]["counts"][field] for method in METHODS for field in COUNT_FIELDS)
    count_ax.set(xlim=(-0.47, 1.47), ylim=(0, max_count * 1.23), xticks=(0, 1),
                 xticklabels=("Candidates\nvisited", "User\ngates"), ylabel="Mean per pool")
    count_ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    count_ax.tick_params(axis="x", length=0)
    for ax, axis in ((time_ax, "x"), (count_ax, "y")):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#DFE4E9", linewidth=0.65)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=210)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="root of the extracted reproducibility archive")
    parser.add_argument("--out", type=Path, required=True, help="output figure prefix")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    user_gates, metrics = load_workload(args.archive, args.results, args.reference)
    render(user_gates, metrics, args.out)


if __name__ == "__main__":
    main()
