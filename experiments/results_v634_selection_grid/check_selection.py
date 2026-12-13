"""Compare the reference grid indices of GK-D and CM selections."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parent / "results_v633_fresh_validation/static/candidate_endpoints.csv"


def compare(source):
    by_seed = defaultdict(list)
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if float(row["gamma"]) == 0.5:
                by_seed[int(row["seed"])].append(row)
    assert sorted(by_seed) == list(range(8301, 8401))
    best_rows = []
    unavailable = {"GK_dir": 0, "MOMENT2": 0}
    for seed, candidates in sorted(by_seed.items()):
        assert sorted(int(row["candidate"]) for row in candidates) == list(range(12))
        selectors = {}
        for method in unavailable:
            eligible = [row for row in candidates if int(row[method]) >= 0]
            if not eligible:
                unavailable[method] += 1
                continue
            selectors[method] = max(eligible, key=lambda row: (int(row[method]), -int(row["candidate"])))
        if len(selectors) != 2:
            continue
        gk, cm = selectors["GK_dir"], selectors["MOMENT2"]
        gk_ref, cm_ref = int(gk["EXACT_TR_FAST"]), int(cm["EXACT_TR_FAST"])
        assert min(gk_ref, cm_ref) >= 0
        best_rows.append({
            "seed": seed, "GK_dir_candidate": int(gk["candidate"]), "CM_candidate": int(cm["candidate"]),
            "GK_dir_reference_index": gk_ref, "CM_reference_index": cm_ref,
            "difference_in_reference_index": cm_ref - gk_ref,
        })
    diffs = [row["difference_in_reference_index"] for row in best_rows]
    mean = sum(diffs) * 0.005 / len(diffs)
    return best_rows, {
        "gamma": 0.5, "grid_step": 0.005, "pooled_seeds": len(by_seed),
        "unavailable": unavailable, "compared": len(best_rows),
        "same_candidate": sum(row["CM_candidate"] == row["GK_dir_candidate"] for row in best_rows),
        "CM_higher_lower_equal_reference_index": [sum(x > 0 for x in diffs), sum(x < 0 for x in diffs), sum(x == 0 for x in diffs)],
        "mean_CM_minus_GK_dir_reference_radius_grid": mean,
        "source_sha256": sha256(source.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-endpoints", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    rows, summary = compare(args.candidate_endpoints)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "selected_candidates.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
