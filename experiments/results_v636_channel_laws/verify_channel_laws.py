"""Reaggregate and verify the saved channel-law curvature records without rerunning solvers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
STEP = 0.005
METHODS = ("L_quad", "GK", "SQ_dir", "GK_dir", "CM1", "CM2", "EXACT_TR_FAST")


def resolve_archive_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    parent = HERE.parent
    if (parent / "results_v631_curvature_moments").is_dir() and (parent / "results_v69").is_dir():
        return parent
    extracted = parent / "tmp/curvature_guard_review_20261124/provenance/extracted/QoS_Certification_Reproducibility"
    if extracted.is_dir():
        return extracted.resolve()
    raise FileNotFoundError("Pass --archive-root pointing to the extracted reproducibility root.")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(records_dir: Path, archive_root: Path) -> dict:
    summary = json.loads((records_dir / "summary.json").read_text(encoding="utf-8"))
    proto = summary["protocol"]
    # The scaled run records the sources used by the current, guarded implementation.
    sys.path.insert(0, str(archive_root))
    import provenance_hashes
    assert all(source == "current" for source in provenance_hashes.verify_recorded_hashes(
        archive_root, proto["source_sha256"]
    ).values())

    users = read_csv(records_dir / "user_endpoints.csv")
    cands = read_csv(records_dir / "candidate_endpoints.csv")
    seeds_csv = read_csv(records_dir / "seed_summary.csv")
    witnesses = read_csv(records_dir / "rational_witnesses.csv")

    assert len(users) == 3 * 20 * 12 * 4 * 3
    assert len(cands) == 3 * 20 * 12 * 3
    assert len(seeds_csv) == 3 * 20 * 3 * len(METHODS)

    for row in users:
        lq, sqd, gkd, cm1, cm2, trf = (
            int(row["L_quad"]), int(row["SQ_dir"]), int(row["GK_dir"]),
            int(row["CM1"]), int(row["CM2"]), int(row["EXACT_TR_FAST"]),
        )
        assert lq <= sqd <= gkd <= trf
        assert lq <= cm1 <= cm2 <= trf
        assert lq <= int(row["GK"]) <= gkd
        assert row["shift_below_at_gate"] == "False"

    cm1_w = [w for w in witnesses if w["method"] == "CM1"]
    cm2_w = [w for w in witnesses if w["method"] == "CM2"]
    assert len(cm1_w) == summary["checks"]["rational_witnesses_cm1"]
    assert len(cm2_w) == summary["checks"]["rational_witnesses_cm2"]
    assert all(w["verified"] == "True" and float(w["slack"]) > 0.0 for w in witnesses)
    assert math.isclose(min(float(w["slack"]) for w in cm1_w), summary["checks"]["min_rational_slack_cm1"], rel_tol=1e-12)
    assert math.isclose(min(float(w["slack"]) for w in cm2_w), summary["checks"]["min_rational_slack_cm2"], rel_tol=1e-12)

    sampled = np.random.default_rng(int(proto["bootstrap_seed"])).integers(
        0, int(proto["seed_count"]), size=(int(proto["bootstrap_replicates"]), int(proto["seed_count"]))
    )
    for cname, cdata in summary["conditions"].items():
        for gstr, tdata in cdata["targets"].items():
            gamma = float(gstr)
            radii = {}
            for m in METHODS:
                rows = [r for r in seeds_csv if r["condition"] == cname and float(r["gamma"]) == gamma and r["method"] == m]
                assert len(rows) == 20
                arr = np.array([float(r["best_rho"]) for r in rows])
                radii[m] = arr
                expected_m = tdata["methods"][m]
                assert math.isclose(float(arr.mean()), expected_m["mean_best_rho"], abs_tol=1e-14)
                assert sum(int(r["candidates_030"]) for r in rows) == expected_m["candidates_030"]
                assert sum(int(r["candidates_030"]) > 0 for r in rows) == expected_m["pools_030"]
            for pair_key, expected_c in tdata["paired_radius_contrasts"].items():
                left, right = pair_key.split("_minus_")
                diff = radii[left] - radii[right]
                lo, hi = np.quantile(diff[sampled].mean(axis=1), [0.025, 0.975])
                assert math.isclose(float(diff.mean()), expected_c["mean"], abs_tol=1e-14)
                assert np.allclose([lo, hi], expected_c["ci95"], atol=1e-14)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=HERE / "results")
    parser.add_argument("--archive-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = verify(args.records.resolve(), resolve_archive_root(args.archive_root))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Verified channel-law records: {result['checks']['rational_witnesses_cm1']} CM1 and "
        f"{result['checks']['rational_witnesses_cm2']} CM2 rational witnesses."
    )


if __name__ == "__main__":
    main()
