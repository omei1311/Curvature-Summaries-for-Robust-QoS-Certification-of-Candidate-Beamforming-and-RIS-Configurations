"""Audit the recorded paired timing summary independently of the harness."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def gate(row):
    return float(row["gamma"]), float(row["rho"])


def audit(directory):
    protocol_file = HERE / "protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    summary = json.loads((directory / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert summary["protocol"]["freeze_protocol_sha256"] == sha256(protocol_file.read_bytes()).hexdigest()
    cases = tuple(tuple(g) for g in protocol["gates"])
    seeds = range(protocol["seed_first"], protocol["seed_last_inclusive"] + 1)
    methods = protocol["methods"]
    expected_reps = protocol["repeats"]
    candidates = read_csv(directory / "candidate_audit.csv")
    traces = read_csv(directory / "raw_timing.csv")
    by_test = defaultdict(list)
    for row in candidates:
        key = gate(row), int(row["seed"])
        assert row["EXACT_TR"] == row["EXACT_TR_FAST"]
        assert all(row[method] != "True" or row["EXACT_TR"] == "True" for method in methods)
        by_test[key].append(row)
    by_trace = defaultdict(list)
    for row in traces:
        by_trace[(gate(row), int(row["seed"]), row["mode"], row["method"])].append(row)

    print(f"{len(candidates):,} guarded exact-reference agreements")
    print(f"{len(traces):,} timed repetitions checked against full-pool decisions")
    assert len(traces) == len(seeds) * len(cases) * len(methods) * len(protocol["modes"]) * expected_reps
    assert len(candidates) == len(seeds) * len(cases) * protocol["network"]["P"]
    for gamma, rho in cases:
        item = summary["results"][f"{gamma:g}/{rho:.2f}"]
        for mode in protocol["modes"]:
            for method in methods:
                successful_medians = []
                successful_maxima = []
                for seed in seeds:
                    instances = by_test[((gamma, rho), seed)]
                    assert len(instances) == protocol["network"]["P"]
                    first = min((int(row["candidate"]) for row in instances
                                 if row[method] == "True"), default=None)
                    reps = by_trace[((gamma, rho), seed, mode, method)]
                    assert sorted(int(row["repeat"]) for row in reps) == list(range(expected_reps))
                    assert all(row["selected"] == ("" if first is None else str(first)) for row in reps)
                    if first is not None:
                        times = [float(row["decision_ms"]) for row in reps]
                        successful_medians.append(median(times))
                        successful_maxima.append(max(times))
                stats = item["modes"][mode]["methods"][method]
                assert len(successful_medians) == stats["available_pools"]
                for budget in protocol["all_budgets_ms"]:
                    count = sum(value <= budget for value in successful_medians)
                    assert count == stats["deadline_counts"][str(budget)]
                if (gamma, rho, mode) == (0.5, 0.30, "cold"):
                    cuts = protocol["report_budgets_ms"]
                    by_median = [sum(value <= budget for value in successful_medians) for budget in cuts]
                    by_maximum = [sum(value <= budget for value in successful_maxima) for budget in cuts]
                    print(f"{method} {cuts}: median-of-seven={by_median}; all-seven={by_maximum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE / "benchmark")
    audit(parser.parse_args().directory)
