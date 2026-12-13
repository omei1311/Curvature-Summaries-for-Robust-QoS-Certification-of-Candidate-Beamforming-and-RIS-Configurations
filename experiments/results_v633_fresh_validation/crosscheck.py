"""Check fixed-gate candidate decisions against the independently audited grid."""

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHODS = ("SQ_dir", "GK_dir", "EXACT_TR", "MOMENT2", "EXACT_TR_FAST")


def candidate_key(row):
    return int(row["seed"]), float(row["gamma"]), int(row["candidate"])


def check(timed_file, grid_file):
    with grid_file.open(newline="", encoding="utf-8") as handle:
        grid = {candidate_key(row): row for row in csv.DictReader(handle)}
    with timed_file.open(newline="", encoding="utf-8") as handle:
        timed = list(csv.DictReader(handle))
    checked = set()
    cases = set()
    for row in timed:
        key = candidate_key(row)
        radius = float(row["rho"])
        index = round(radius / 0.005)
        if key not in grid or abs(index * 0.005 - radius) > 5e-14:
            raise AssertionError(("No matching static grid case", key, radius))
        if (key, radius) in checked:
            raise AssertionError(("Repeated timed candidate", key, radius))
        checked.add((key, radius))
        cases.add((key[1], radius))
        for name in METHODS:
            static_name = "EXACT_TR_FAST" if name == "EXACT_TR" else name
            expect = int(grid[key][static_name]) >= index
            if row[name] not in ("True", "False") or (row[name] == "True") != expect:
                raise AssertionError(("Timed and static decisions differ", key, radius, name,
                                      expect, row[name]))
    expected = {(key, rho) for key in grid for gamma, rho in cases if key[1] == gamma}
    if not checked or checked != expected:
        raise AssertionError("Timed and static candidate coverage differs")
    return {
        "fixed_gates": sorted(cases),
        "audited_candidate_gate_pairs": len(checked),
        "audited_binary_decisions": len(checked) * len(METHODS),
        "matched": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", type=Path, default=HERE / "benchmark/candidate_audit.csv")
    parser.add_argument("--grid", type=Path, default=HERE / "static/candidate_endpoints.csv")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(check(args.timed, args.grid), indent=2) + "\n"
    print(report, end="")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(report)


if __name__ == "__main__":
    main()
