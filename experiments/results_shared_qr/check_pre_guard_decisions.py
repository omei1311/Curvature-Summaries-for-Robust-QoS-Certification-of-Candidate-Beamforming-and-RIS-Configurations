"""Compare the candidate-gate decisions recorded by the pre-guard fresh-validation benchmark
(2026-11-20, curvature-moment sources before the guard) with the guarded five-method benchmark.

Both audits cover the primary cohort (seeds 8301-8400) at the four primary gates. CM2 (MOMENT2)
and TR-Fast (EXACT_TR_FAST) decisions must agree on every shared (seed, gamma, rho, candidate) key."""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRE = ROOT / "results_v633_fresh_validation" / "benchmark" / "candidate_audit.csv"
POST = HERE / "outputs" / "candidate_audit.csv"
FLAGS = ("SQ_dir", "GK_dir", "EXACT_TR", "MOMENT2", "EXACT_TR_FAST", "CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block")
PAIRS = (("MOMENT2", "CM2"), ("EXACT_TR_FAST", "TR-Fast"))


def rows(path, cohort=None):
    # The five-method audit encodes flags as 1/0; the fresh-validation audit as True/False.
    normalize = {"1": "True", "0": "False", "True": "True", "False": "False"}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if cohort is None or row["cohort"] == cohort:
                yield {key: (normalize[value] if key in FLAGS else value) for key, value in row.items()}


def index(path, cohort=None):
    table = {}
    for row in rows(path, cohort):
        key = (int(row["seed"]), float(row["gamma"]), float(row["rho"]), int(row["candidate"]))
        assert key not in table, key
        table[key] = row
    return table


def compare():
    pre, post = index(PRE), index(POST, "primary")
    assert set(pre) == set(post) and len(pre) == 4800
    report = {"shared_candidate_gates": len(pre), "gates": {}, "methods": {}}
    for gate in sorted({key[1:3] for key in pre}):
        report["gates"][f"gamma={gate[0]:g},rho={gate[1]:g}"] = sum(key[1:3] == gate for key in pre)
    for pre_name, post_name in PAIRS:
        disagreements = sum(pre[key][pre_name] != post[key][post_name] for key in pre)
        report["methods"][post_name] = {
            "disagreements": disagreements,
            "pre_guard_accepted": sum(pre[key][pre_name] == "True" for key in pre),
            "guarded_accepted": sum(post[key][post_name] == "True" for key in pre)}
        assert disagreements == 0, (post_name, disagreements)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = compare()
    text = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    print("Pre-guard and guarded CM2 and TR-Fast candidate-gate decisions agree on every shared gate.")
