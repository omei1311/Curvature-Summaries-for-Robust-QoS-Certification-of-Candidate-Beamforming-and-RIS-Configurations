"""Reaggregate the archived one-moment timing and audit decisions without retiming."""

import argparse
import csv
import json
import sys
from pathlib import Path

import run_one_moment as matched

sys.path.insert(0, str(matched.ROOT))
import provenance_hashes


def read_rows(path, field_types):
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: field_types.get(key, str)(value) for key, value in row.items()}
                for row in csv.DictReader(handle)]


def read_bool(value):
    return {"True": True, "False": False}[value]


def read_selection(value):
    return int(value) if value else None


def verify(folder):
    raw = read_rows(folder / "raw_timing.csv", dict(seed=int, repeat=int, order=int,
                    decision_ms=float, selected=read_selection, gamma=float, rho=float))
    builds = read_rows(folder / "build_timing.csv", dict(seed=int, repeat=int, order=int,
                       build_ms=float, user_states=int))
    candidates = read_rows(folder / "candidate_audit.csv",
                           {"seed": int, "candidate": int, **dict.fromkeys(matched.METHODS, read_bool)})
    users = read_rows(folder / "user_endpoints.csv", dict(seed=int, candidate=int, user=int,
                      dense_endpoint=int, endpoint=int, positive_gate=read_bool, dense_positive_gate=read_bool))
    witnesses = read_rows(folder / "rational_witnesses.csv", dict(seed=int, candidate=int, user=int,
                          verified=read_bool, shift=float, multiplier=float, lower_bound=float,
                          tau_upper=float, slack=float))
    expected = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    medians = read_rows(folder / "seed_medians.csv", dict(seed=int, decision_ms=float,
                        certified=read_bool, selected=read_selection))
    archived, dense = matched.load_prior()
    user_index = {(row["seed"], row["candidate"], row["user"]): row for row in users}
    assert len(users) == 4800 and set(user_index) == set(dense)
    for key, row in user_index.items():
        assert row["dense_endpoint"] == dense[key]
        assert row["positive_gate"] == (row["endpoint"] >= matched.GATE_INDEX)
        assert row["dense_positive_gate"] == (row["dense_endpoint"] >= matched.GATE_INDEX)
    positive = {(row["seed"], row["candidate"], row["user"]) for row in witnesses}
    assert positive == {key for key, row in user_index.items() if row["positive_gate"]}
    assert len(positive) == len(witnesses)
    assert all(row["verified"] and row["slack"] > 0.0 and row["multiplier"] > 0.0 for row in witnesses)
    candidate_index = {(row["seed"], row["candidate"]): row for row in candidates}
    assert len(candidates) == 1200 and set(candidate_index) == set(archived)
    for (seed, cid), row in candidate_index.items():
        assert row["MOMENT1"] == all(user_index[seed, cid, uid]["positive_gate"] for uid in range(4))
        assert not row["MOMENT1"] or row["EXACT_TR_FAST"]
        assert all(row[name] == archived[seed, cid][name] for name in matched.METHODS[1:])
    first = {(seed, name): next((cid for cid in range(12) if candidate_index[seed, cid][name]), None)
             for seed in matched.SEEDS for name in matched.METHODS}
    raw_key = {(row["seed"], row["mode"], row["method"], row["repeat"]) for row in raw}
    assert len(raw) == 4200 and raw_key == {(seed, mode, name, repeat) for seed in matched.SEEDS
           for mode in matched.MODES for name in matched.METHODS for repeat in range(matched.REPEATS)}
    assert all((row["gamma"], row["rho"]) == (matched.GAMMA, matched.RHO) and row["decision_ms"] > 0.0
               and row["selected"] == first[row["seed"], row["method"]] for row in raw)
    build_key = {(row["seed"], row["method"], row["repeat"]) for row in builds}
    assert len(builds) == 2100 and build_key == {(seed, name, repeat) for seed in matched.SEEDS
           for name in matched.METHODS for repeat in range(matched.REPEATS)}
    assert all(row["user_states"] == 48 and row["build_ms"] > 0.0 for row in builds)
    # The 2026-11-23 run used the pre-guard curvature-moment sources kept under the snapshot.
    provenance_hashes.verify_pre_guard_record(matched.ROOT, expected["protocol"]["source_sha256"])
    report, reaggregated = matched.summarize(raw, builds, candidates, matched.audit_summary(candidates, users, witnesses))
    report["protocol"] = expected["protocol"]
    assert report == expected and reaggregated == medians
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=matched.HERE / "results")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.records)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Verified one-moment aggregates, paired intervals, candidate masks and positive witness records.")
