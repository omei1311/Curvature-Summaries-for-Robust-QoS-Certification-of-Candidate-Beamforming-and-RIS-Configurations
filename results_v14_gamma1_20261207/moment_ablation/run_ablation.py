"""Isolate information in the curvature certificate on the 100 replication seeds."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
ROOT = WORKSPACE / "tmp/v13_m8_n32_20261207/archive"
sys.path.insert(0, str(ROOT / "results_v631_curvature_moments"))
import run_benchmark as benchmark

CONFIG = ROOT / "configs/eittee_v611_protocol.json"
ARCHIVED = WORKSPACE / "results_v13_m8_n32_20261207/static/primary/user_endpoints.csv"
SEEDS = tuple(range(8301, 8401))
GAMMA = 1.0
GRID = np.linspace(0.0, 1.0, 201)
GATE_INDEX = 60
METHODS = ("zero_moment", "one_moment", "two_moment", "shifted_exact")
# All nodes depend on the norm G**.5, never on M1 or M2. A linear sweep
# resolves ordinary ratios, and the log sweep includes very small ones.
RATIOS = np.unique(np.r_[np.geomspace(2.0**-20, 1.0, 129),
                         np.linspace(1.0 / 256.0, 1.0, 256)])


def protocol(path, cfg, static_endpoints):
    sources = (CONFIG, static_endpoints, Path(__file__).resolve(),
               ROOT / "results_v634_moment_ablation/run_ablation.py", ROOT / "eittee_experiments.py",
               ROOT / "certification_v611.py", ROOT / "summary_clients.py",
               ROOT / "results_v631_curvature_moments/curvature.py",
               ROOT / "results_v631_curvature_moments/fast_tr_control.py")
    data = dict(
        role="Post hoc matched information ablation on existing replication pools.",
        seeds=[SEEDS[0], SEEDS[-1]], seed_count=len(SEEDS), gamma=GAMMA,
        network=cfg["base_network"], grid={"step": 0.005, "maximum": 1.0},
        gate=float(GRID[GATE_INDEX]), shared_ratio_nodes=RATIOS.tolist(),
        methods=METHODS, numerical_scope="Guarded float64 diagnostic with exact-arithmetic-safe formulas.",
        moments="Reduced relative to the same eigendecomposition in all ablation arms.",
        common_inputs="Production shift and nominal parameters, spectral G, fixed radius grid, same threshold.",
        bootstrap={name: cfg["statistics"][name]
                   for name in ("bootstrap_seed", "bootstrap_replicates")},
        input_sha256={(p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name):
                      hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    path.write_text(json.dumps(dict(defined_at_utc=datetime.now(timezone.utc).isoformat(), **data),
                               indent=2) + "\n", encoding="utf-8")
    return data


def archived_rows(static_endpoints):
    with static_endpoints.open(newline="", encoding="utf-8") as handle:
        return {
            (int(row["seed"]), int(row["candidate"]), int(row["user"])): (
                int(row["MOMENT2"]), int(row["EXACT_TR_FAST"])
            )
            for row in csv.DictReader(handle)
            if float(row["gamma"]) == GAMMA and int(row["seed"]) in SEEDS
        }


def certified_endpoint(test):
    if not test(0):
        return -1
    lo, hi = 0, len(GRID) - 1
    while lo < hi:
        at = (lo + hi + 1) // 2
        if test(at):
            lo = at
        else:
            hi = at - 1
    return lo


def user_diagnostic(cm, exact, archived, threshold_and_guard):
    shift = cm.shift
    eigenvalues = np.asarray(exact.cache["lam"]) + shift
    weights = np.asarray(exact.cache["w"])
    G = float(np.sum(weights))
    m1 = float(weights @ eigenvalues)
    m2 = float(weights @ (eigenvalues**2))
    top = cm.six[0] + shift
    if np.any(eigenvalues <= 0) or np.max(eigenvalues) > top * (1.0 + 1e-12):
        raise AssertionError(("shifted spectral interval", eigenvalues, top))
    mass_one = m1 / top
    mass_two = m1 * (m1 / m2) if m2 > 0 else 0.0
    tau_two = m2 / m1 if m1 > 0 else 0.0
    if not 0.0 <= mass_one <= mass_two + G * 1e-12 <= G * (1.0 + 2e-12):
        raise AssertionError(("bad moment order", G, mass_one, mass_two))
    d = math.sqrt(G) * RATIOS
    margins = {}

    def at(index):
        if index in margins:
            return margins[index]
        r = cm.H * GRID[index]
        threshold, guard = threshold_and_guard(cm, r)
        common = cm.c - shift * r*r - threshold - guard
        if r == 0.0 or G == 0.0:
            value = np.full(len(METHODS), common)
        else:
            divided = 1.0 / d
            # A fixed d evaluates the exact shifted dual or its safe lower
            # bound at positive multiplier theta=d/r.
            curves = (d + G*divided,
                      d + (G-mass_one)*divided + mass_one/(d + r*top),
                      d + max(0.0, G-mass_two)*divided + mass_two/(d + r*tau_two),
                      d + np.sum(weights[:, None] / (d[None, :] + r*eigenvalues[:, None]), axis=0))
            value = common - r * np.array([np.min(curve) for curve in curves])
        point_tol = 5e-13 * max(1.0, max(abs(value)))
        if np.any(np.diff(value) < -point_tol):
            raise AssertionError(("moment bounds out of order", index, value))
        margins[index] = value
        return value

    indices = [certified_endpoint(lambda j: at(j)[i] > 0) for i in range(len(METHODS))]
    check_indices = {GATE_INDEX}
    for j in indices:
        check_indices.update((max(0, j), min(len(GRID)-1, j+1)))
    for j in sorted(check_indices):
        if any(bool(x > 0.0) != (k >= j) for x, k in zip(at(j), indices)):
            raise AssertionError(("nonmonotone certification decision", j, indices, at(j)))
    sorted_checked = np.stack([margins[j] for j in sorted(margins)])
    monotone_tol = 5e-13 * max(1.0, np.max(abs(sorted_checked)))
    if np.any(np.diff(sorted_checked, axis=0) > monotone_tol):
        raise AssertionError(("nonmonotone common-node margin", indices))
    if any(b < a for a, b in zip(indices, indices[1:])) or indices[-1] > archived[1]:
        raise AssertionError(("ablation/reference endpoint order", indices, archived))
    return indices, at(GATE_INDEX)


def open_csv(stack, path, fields):
    writer = csv.DictWriter(stack.enter_context(path.open("x", newline="", encoding="utf-8")),
                            fieldnames=fields)
    writer.writeheader()
    return writer


def run(out, static_endpoints=ARCHIVED):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Choose a new empty output directory: {out}")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    spec = protocol(out / "protocol.json", cfg, static_endpoints.resolve())
    methods, generator = benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    from curvature import threshold_and_guard

    preexisting = archived_rows(static_endpoints)
    users_per_seed = cfg["base_network"]["L"] * cfg["base_network"]["K"] * cfg["base_network"]["P"]
    if len(preexisting) != len(SEEDS) * users_per_seed:
        raise AssertionError(("archived user count", len(preexisting)))
    keys = (*METHODS, "CM_production", "TR_Fast")
    seed_records = {name: [] for name in keys}
    n_users = 0
    with threadpool_limits(limits=1, user_api="blas"), ExitStack() as stack:
        user_csv = open_csv(stack, out / "user_ablation.csv",
                            ("seed", "candidate", "user", *keys,
                             *(f"margin_rho030_{key}" for key in METHODS)))
        cand_csv = open_csv(stack, out / "candidate_ablation.csv", ("seed", "candidate", *keys))
        pool_csv = open_csv(stack, out / "pool_ablation.csv",
                            ("seed", "method", "best_index", "best_rho", "candidates_at_gate"))
        for seed in SEEDS:
            users = generator.candidates(seed, cfg["base_network"], cfg)
            if len(users) != cfg["base_network"]["P"]:
                raise AssertionError(("candidate count changed", seed, len(users)))
            candidate_endpoints = []
            for cid, candidate in enumerate(users):
                local = []
                for uid, (b, h, C) in enumerate(candidate["users"]):
                    old = preexisting[seed, cid, uid]
                    cm = methods["MOMENT2"].prepare_warm(b, h, C, GAMMA, cfg["noise_power"])
                    exact = methods["EXACT_TR_FAST"].prepare_warm(b, h, C, GAMMA, cfg["noise_power"])
                    endpoints, margins = user_diagnostic(cm, exact, old, threshold_and_guard)
                    row = (*endpoints, *old)
                    user_csv.writerow(dict(seed=seed, candidate=cid, user=uid,
                                           **dict(zip(keys, row)),
                                           **{f"margin_rho030_{key}": val
                                              for key, val in zip(METHODS, margins)}))
                    local.append(row)
                    n_users += 1
                c = np.min(local, axis=0)
                cand_csv.writerow(dict(seed=seed, candidate=cid, **dict(zip(keys, c))))
                candidate_endpoints.append(c)
            for name, values in zip(keys, np.array(candidate_endpoints).T):
                best_index = int(max(values))
                best = float(GRID[max(0, best_index)])
                certifies = int(sum(values >= GATE_INDEX))
                pool_csv.writerow(dict(seed=seed, method=name, best_index=best_index,
                                       best_rho=best, candidates_at_gate=certifies))
                seed_records[name].append((best, certifies))
    if n_users != len(preexisting):
        raise AssertionError(("user count changed", n_users))
    result = {}
    for name, rows in seed_records.items():
        best, certificates = np.asarray(rows).T
        result[name] = dict(mean_pool_best_rho=float(best.mean()),
                            certified_candidates_at_gate=int(certificates.sum()),
                            certified_pools_at_gate=int(sum(certificates > 0)))
    draws = np.random.default_rng(spec["bootstrap"]["bootstrap_seed"]).integers(
        len(SEEDS), size=(spec["bootstrap"]["bootstrap_replicates"], len(SEEDS)))
    contrasts = {}
    for stronger, weaker in zip(METHODS[1:], METHODS):
        upper, lower = np.asarray(seed_records[stronger]), np.asarray(seed_records[weaker])
        rad = upper[:, 0] - lower[:, 0]
        pool = (upper[:, 1] > 0).astype(float) - (lower[:, 1] > 0).astype(float)
        contrasts[f"{stronger}_minus_{weaker}"] = dict(
            mean_pool_best_rho=float(rad.mean()),
            rho_ci95=np.quantile(rad[draws].mean(axis=1), [.025, .975]).tolist(),
            pool_availability_percentage_points=float(100*pool.mean()),
            availability_ci95_percentage_points=np.quantile(100*pool[draws].mean(axis=1),
                                                            [.025, .975]).tolist(),
        )
    summary = dict(seeds=[SEEDS[0], SEEDS[-1]], seed_count=len(SEEDS), gamma=GAMMA,
                   gate=float(GRID[GATE_INDEX]), users=n_users, candidates=len(SEEDS)*cfg["base_network"]["P"],
                   common_multiplier_nodes=len(RATIOS), method_results=result,
                   paired_contrasts=contrasts)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--static-endpoints", type=Path, default=ARCHIVED)
    args = parser.parse_args()
    run(args.out, args.static_endpoints)
