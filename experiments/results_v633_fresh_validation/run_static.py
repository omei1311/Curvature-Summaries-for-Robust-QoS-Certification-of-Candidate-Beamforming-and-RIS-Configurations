"""Static certification replication on the disjoint RIS seeds 8301--8400."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "results_v631_curvature_moments"))
import run_benchmark as benchmark

import numpy as np
from threadpoolctl import threadpool_limits


CONFIG = "configs/eittee_v611_protocol.json"
SOURCES = (
    CONFIG, "results_v633_fresh_validation/run_static.py",
    "eittee_experiments.py", "certification_v611.py", "summary_clients.py",
    "h_certificate.py", "results_v622_fair_runtime/fair_rules.py",
    "results_v620_corrected/directional_bound_v2.py",
    "results_v631_curvature_moments/run_benchmark.py",
    "results_v631_curvature_moments/fast_tr_control.py",
    "results_v631_curvature_moments/curvature.py",
    "results_v631_curvature_moments/validate_holdout.py",
    "results_v631_curvature_moments/witness_audit.py",
)
SEEDS = tuple(range(8301, 8401))
GRID = np.linspace(0.0, 1.0, 201)
GAMMAS = (0.5, 1.0, 2.0)
GATES = {"015": 30, "030": 60}
METHODS = ("SQ_dir", "GK_dir", "MOMENT2", "EXACT_TR_FAST")
WITNESS_FIELDS = (
    "seed", "gamma", "candidate", "user", "rho", "uses", "guarded_float_margin",
    "proposed_dual_parameter", "verified", "lower_bound", "tau_upper", "slack",
)


def protocol(out, cfg, seeds):
    hashes = {}
    for name in SOURCES:
        file = ROOT / name
        if not file.is_file() and name.endswith("/directional_bound_v2.py"):
            raise FileNotFoundError(f"Missing unchanged directional implementation: {file}")
        hashes[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    settings = {
        "seeds": list(seeds),
        "model": cfg["condition"],
        "network": cfg["base_network"],
        "gammas": list(GAMMAS),
        "gates": {key: float(GRID[index]) for key, index in GATES.items()},
        "grid": {"step": 0.005, "max": 1.0, "nominal_failure_index": -1},
        "primary_static_contrast": "mean pool-best MOMENT2 minus GK_dir at gamma=0.5",
        "methods": list(METHODS),
        "data_provenance": (
            "Disjoint from the recorded main, transfer, and scaled cohorts. "
            "Protocol archived before generation in this replication."
        ),
        "solver": "Unchanged guarded float64 implementations and common acceptance threshold.",
        "audit": (
            "Exact rational verification of every accepted CM endpoint/gate; "
            "TR-Fast user boundary checks with the unaccelerated spectral reference."
        ),
        "statistics": {
            "unit": "independent seed, all candidates and users retained",
            "bootstrap_seed": cfg["statistics"]["bootstrap_seed"],
            "bootstrap_replicates": cfg["statistics"]["bootstrap_replicates"],
        },
        "input_sha256": hashes,
    }
    location = out / "protocol.json"
    if location.is_file():
        previous = json.loads(location.read_text(encoding="utf-8"))
        previous.pop("frozen_utc")
        if previous != settings:
            raise RuntimeError("Frozen static protocol or a source hash changed.")
    else:
        with location.open("x", encoding="utf-8") as handle:
            json.dump(dict(frozen_utc=datetime.now(timezone.utc).isoformat(), **settings),
                      handle, indent=2, allow_nan=False)
            handle.write("\n")
    return settings


def endpoint(accept, context):
    if not accept(context, 0.0):
        return -1
    lo, hi = 0, len(GRID) - 1
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if accept(context, float(GRID[middle])):
            lo = middle
        else:
            hi = middle - 1
    return lo


def summarize(seed_rows, protocol_data):
    stat = protocol_data["statistics"]
    sampled = np.random.default_rng(stat["bootstrap_seed"]).integers(
        len(protocol_data["seeds"]),
        size=(stat["bootstrap_replicates"], len(protocol_data["seeds"])),
    )
    results = {}
    for gamma in GAMMAS:
        rows = {name: [x for x in seed_rows if x["gamma"] == gamma and x["method"] == name]
                for name in METHODS}
        radii = {name: np.array([x["best_rho"] for x in entries]) for name, entries in rows.items()}
        metrics = {}
        for name, entries in rows.items():
            metrics[name] = dict(
                mean_best_rho=float(radii[name].mean()),
                grid_available_pools=sum(row["best_index"] >= 0 for row in entries),
                gates={
                    gate: dict(certified_candidates=sum(row[f"candidates_{gate}"] for row in entries),
                               certified_pools=sum(row[f"candidates_{gate}"] > 0 for row in entries))
                    for gate in GATES
                },
            )
        paired = {}
        for left, right in (("MOMENT2", "GK_dir"), ("MOMENT2", "SQ_dir"),
                            ("EXACT_TR_FAST", "MOMENT2")):
            delta = radii[left] - radii[right]
            paired[f"{left}_minus_{right}"] = dict(
                mean=float(delta.mean()),
                ci95=np.quantile(delta[sampled].mean(axis=1), [0.025, .975]).tolist(),
                positive=int(np.sum(delta > 0)), zero=int(np.sum(delta == 0)),
                negative=int(np.sum(delta < 0)),
            )
        results[f"{gamma:g}"] = dict(methods=metrics, paired_radius=paired)
    return results


def new_csv(stack, path, fields):
    handle = stack.enter_context(path.open("x", newline="", encoding="utf-8"))
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    return writer


def run(args, cfg, seeds, protocol_data):
    methods, generator = benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    import witness_audit
    from validate_holdout import reference_at_gate, verify_rational_witnesses

    out = args.out
    checks = Counter()
    min_slack = float("inf")
    seed_rows = []
    n_candidates = cfg["base_network"]["P"]
    n_users = cfg["base_network"]["L"] * cfg["base_network"]["K"]
    noise = cfg["noise_power"]
    t0 = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"), ExitStack() as stack:
        users_csv = new_csv(stack, out / "user_endpoints.csv",
                            ("seed", "gamma", "candidate", "user", *METHODS,
                             *(f"TR_status_{gate}" for gate in GATES)))
        candidates_csv = new_csv(stack, out / "candidate_endpoints.csv",
                                 ("seed", "gamma", "candidate", *METHODS))
        witnesses_csv = new_csv(stack, out / "rational_witnesses.csv", WITNESS_FIELDS)
        for seed in seeds:
            candidates = generator.candidates(seed, cfg["base_network"], cfg)
            if len(candidates) != n_candidates:
                raise AssertionError("Candidate generator no longer matches the base protocol.")
            for gamma in GAMMAS:
                pools = {name: [] for name in METHODS}
                for ci, candidate in enumerate(candidates):
                    users = candidate["users"]
                    local_indices = []
                    if len(users) != n_users:
                        raise AssertionError("User count no longer matches the base protocol.")
                    for ui, (b, h, C) in enumerate(users):
                        key = (seed, gamma, ci, ui)
                        contexts = {name: methods[name].prepare_warm(b, h, C, gamma, noise)
                                    for name in METHODS}
                        indices = {name: endpoint(methods[name].accepted, contexts[name])
                                   for name in METHODS}
                        tr_index = indices["EXACT_TR_FAST"]
                        if any(indices[name] > tr_index for name in METHODS[:-1]):
                            raise AssertionError(("Scalar endpoint above reference", key, indices))
                        checks["endpoint_order"] += len(METHODS) - 1
                        ref = contexts["EXACT_TR_FAST"]
                        scalars = (ref.p, ref.a, ref.I0, ref.beta0)
                        boundary = {max(0, tr_index), min(len(GRID)-1, tr_index+1)}
                        status_at = {}
                        for index in sorted(boundary | set(GATES.values())):
                            status, lower, upper = reference_at_gate(
                                ref.cache, scalars, ref.H, gamma, noise, float(GRID[index]))
                            status_at[index] = status
                            if ((status == "certified") != (index <= tr_index)):
                                raise AssertionError(("TR-Fast and TR disagree", key, index,
                                                      tr_index, status, lower, upper))
                            if index in boundary:
                                checks["exact_endpoint_boundaries"] += 1
                            if index in GATES.values():
                                checks["exact_fixed_gates"] += 1
                        moment_idx = indices["MOMENT2"]
                        moment = contexts["MOMENT2"]
                        witness_radii = {
                            float(GRID[index]): [f"gate_{gate}"]
                            for gate, index in GATES.items() if index <= moment_idx
                        }
                        if moment_idx >= 0:
                            witness_radii.setdefault(float(GRID[moment_idx]), []).append("endpoint")
                        if witness_radii:
                            witnesses = verify_rational_witnesses(
                                key, b, h, C, moment, witness_radii, witnesses_csv, witness_audit)
                            for witness in witnesses:
                                if not witness["verified"]:
                                    raise AssertionError(("CM rational witness failed", witness))
                                checks["rational_witnesses"] += 1
                                min_slack = min(min_slack, witness["slack"])
                        for name, index in indices.items():
                            for mark in {max(0, index), min(len(GRID)-1, index+1),
                                         *GATES.values()}:
                                passed = methods[name].accepted(contexts[name], float(GRID[mark]))
                                if passed != (mark <= index):
                                    raise AssertionError(("Nonprefix decision", key, name, mark, index))
                                checks["grid_boundary_and_gate"] += 1
                        users_csv.writerow(dict(seed=seed, gamma=gamma, candidate=ci, user=ui,
                                                **indices,
                                                **{f"TR_status_{gate}": status_at[index]
                                                   for gate, index in GATES.items()}))
                        local_indices.append(indices)
                    lowest = {name: min(entries[name] for entries in local_indices) for name in METHODS}
                    candidates_csv.writerow(dict(seed=seed, gamma=gamma, candidate=ci, **lowest))
                    for name in METHODS:
                        pools[name].append(lowest[name])
                for name, indices in pools.items():
                    best = max(indices)
                    seed_rows.append(dict(
                        seed=seed, gamma=gamma, method=name, best_index=best,
                        selected=indices.index(best) if best >= 0 else -1,
                        best_rho=float(GRID[max(0, best)]),
                        **{f"candidates_{gate}": sum(k >= index for k in indices)
                           for gate, index in GATES.items()},
                    ))
            if (seed - seeds[0] + 1) % 10 == 0 or seed == seeds[-1]:
                print(f"{seed-seeds[0]+1}/{len(seeds)} fresh seeds audited", flush=True)
        seed_csv = new_csv(stack, out / "seed_summary.csv", seed_rows[0].keys())
        seed_csv.writerows(seed_rows)
    summary = dict(
        seed_start=seeds[0], seed_end=seeds[-1], seed_count=len(seeds),
        protocol_sha256=hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest(),
        checks=dict(checks),
        minimum_rational_slack=min_slack if checks["rational_witnesses"] else None,
        outcomes=summarize(seed_rows, protocol_data),
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
    with (out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(summary["outcomes"]["0.5"], indent=2))
    print(json.dumps(summary["checks"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "static")
    parser.add_argument("--seed-count", type=int, default=len(SEEDS))
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seed_count <= len(SEEDS):
        parser.error("seed count must be 1..100")
    seeds = SEEDS[:args.seed_count]
    cfg = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    recorded = (set(cfg["seeds"]) | set(benchmark.ARCHIVED_SEEDS) |
                set(range(6101, 6121)) | set(range(8501, 8525)))
    if not set(seeds).isdisjoint(recorded):
        raise AssertionError("Proposed seeds overlap a recorded paper cohort.")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_data = protocol(args.out, cfg, seeds)
    if args.freeze_only:
        print(f"Static protocol fixed at {args.out/'protocol.json'}", flush=True)
        return
    run(args, cfg, seeds, protocol_data)


if __name__ == "__main__":
    main()
