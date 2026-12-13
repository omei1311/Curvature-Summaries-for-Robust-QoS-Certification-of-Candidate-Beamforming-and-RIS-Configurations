"""Independently reaggregate this run's main static and deadline outcomes."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


RESULTS = Path(__file__).resolve().parent
METHODS = ("CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def static_checks():
    primary = RESULTS / "static/primary"
    protocol = read_json(primary / "protocol.json")
    net = protocol["network"]
    assert net == dict(L=2, M=8, K=2, N=32, P=12), net
    summary = read_json(primary / "summary.json")
    observed = defaultdict(dict)
    for row in rows(primary / "candidate_endpoints.csv"):
        key = int(row["seed"]), row["gamma"]
        cid = int(row["candidate"])
        assert cid not in observed[key], (key, cid)
        observed[key][cid] = row
    report = {}
    for target, target_data in summary["outcomes"].items():
        pools = [data for (seed, gamma), data in observed.items() if float(gamma) == float(target)]
        assert len(pools) == 100 and all(len(p) == net["P"] for p in pools), target
        entries = {}
        for method, expected in target_data["methods"].items():
            endpoints = [[int(r[method]) for r in p.values()] for p in pools]
            best = mean(max(max(p), 0) for p in endpoints) * 0.005
            assert isclose(best, expected["mean_best_rho"], abs_tol=1e-12), (target, method)
            for gate, gate_data in expected["gates"].items():
                index = int(gate) * 2
                assert gate_data["certified_candidates"] == sum(k >= index for p in endpoints for k in p)
                assert gate_data["certified_pools"] == sum(max(p) >= index for p in endpoints)
            entries[method] = dict(mean_best_rho=best, **expected["gates"]["030"])
        report[target] = entries
    assert len(observed) == 300
    return report


def deadline_checks(timing):
    summary = read_json(timing / "summary.json")
    report = {}
    for raw_name, batches, count, gates in (
        ("raw_timing.csv", "two_cell", 56000, 4),
        ("scale_raw_timing.csv", "scaled", 13440, 4),
    ):
        grouped = defaultdict(dict)
        raw_count = 0
        for row in rows(timing / raw_name):
            gamma_rho = f"{float(row['gamma']):g}/{float(row['rho']):.2f}"
            key = row["cohort"], gamma_rho, row["method"], row["mode"], int(row["seed"])
            repeat = int(row["repeat"])
            assert repeat not in grouped[key], (key, repeat)
            grouped[key][repeat] = (float(row["decision_ms"]), row["selected"] != "")
            raw_count += 1
        assert raw_count == count, (raw_name, raw_count)
        for cohort, targets in summary[batches].items():
            report[cohort] = {}
            assert len(targets) == gates, (cohort, len(targets))
            for target, target_data in targets.items():
                report[cohort][target] = {}
                assert set(target_data["methods"]) == set(METHODS), (cohort, target)
                for method, expected in target_data["methods"].items():
                    matching = [list(data.values()) for key, data in grouped.items()
                                if key[:4] == (cohort, target, method, "cold")]
                    assert len(matching) == (100 if batches == "two_cell" else 24), (cohort, target, method)
                    assert all(len(data) == 7 for data in matching), (cohort, target, method)
                    accepted = [median(t for t, _ in data) for data in matching if all(ok for _, ok in data)]
                    assert len(accepted) == expected["available_pools"], (cohort, target, method)
                    for budget, expected_count in expected["cold_median_counts"].items():
                        assert sum(t <= float(budget) for t in accepted) == expected_count, (cohort, target, method, budget)
                        assert sum(all(t <= float(budget) and ok for t, ok in data) for data in matching) == \
                            expected["cold_all_seven_counts"][budget]
                        assert sum(t <= float(budget) and ok for data in matching for t, ok in data) == \
                            expected["cold_per_call_counts"][budget]
                    report[cohort][target][method] = dict(available_pools=len(accepted),
                        cold_median_counts=expected["cold_median_counts"],
                        cold_all_seven_counts=expected["cold_all_seven_counts"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", required=True, type=Path)
    args = parser.parse_args()
    report = dict(status="passed", static=static_checks(), deadline=deadline_checks(args.timing))
    (RESULTS / "core_results_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Static and deadline results agree with the rerun's raw candidate and timing files.")


if __name__ == "__main__":
    main()
