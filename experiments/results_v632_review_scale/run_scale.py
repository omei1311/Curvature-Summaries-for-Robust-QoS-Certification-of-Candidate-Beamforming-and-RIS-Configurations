"""Controlled array and user scaling for the RIS certification benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "results_v631_curvature_moments"))
import run_benchmark as benchmark

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


CONFIG = ROOT / "configs/eittee_v611_protocol.json"
SEEDS = tuple(range(8501, 8525))
NETWORKS = {
    "M16_K3_N64": dict(L=2, M=16, K=3, N=64, P=24),
    "M32_K4_N128": dict(L=2, M=32, K=4, N=128, P=24),
}
CASES = ((1.0, 0.30), (2.0, 0.20), (4.0, 0.10), (4.0, 0.20))
RADIUS_TARGETS = (1.0, 2.0, 4.0)
MODES = ("cold", "warm")
METHODS = ("GK_dir", "EXACT_TR", "MOMENT2", "EXACT_TR_FAST")
RHO_STEP = 0.005
RHO_MAX_INDEX = 200
BOOTSTRAP_SEED = 2026112032
ORDER_SEED = 2026112031


def phased_codebook(n_elements, phase_states):
    """Quantize DFT linear ramps to the nearest 2-bit state, upward on ties."""
    ramp_indices = np.arange(phase_states) * n_elements // phase_states
    element_indices = np.arange(n_elements)
    quarter_turns = (8 * ramp_indices[:, None] * element_indices + n_elements) // (2 * n_elements)
    alphabet = np.array([1.0, 1j, -1.0, -1j])
    codebook = alphabet[quarter_turns % 4]
    if np.unique(codebook, axis=0).shape[0] != phase_states:
        raise AssertionError("Duplicate codebook beams")
    return codebook, ramp_indices.tolist()


def generate_pool(seed, network, config, cn):
    """Reuse the normalized channel law with a deterministic RIS codebook."""
    n_cells, n_tx, served, n_ris, n_candidates = (network[k] for k in ("L", "M", "K", "N", "P"))
    n_users = n_cells * served
    rng = np.random.default_rng(seed)
    stations = [cn(rng, (n_ris, n_tx), 1/n_tx) for _ in range(n_cells)]
    receivers = [cn(rng, (n_ris,), 1/n_ris) for _ in range(n_users)]
    direct = [[cn(rng, (n_tx,), 1/n_tx) for _ in range(n_users)] for _ in range(n_cells)]
    phases, _ = phased_codebook(n_ris, n_candidates // len(config["beam_types"]))
    pool = []
    for phase in phases:
        links = []
        for cell, matrix in enumerate(stations):
            links.append([
                (1 if user//served == cell else config["cross_cell_scale"])
                * (direct[cell][user] + matrix.conj().T @ (phase * receivers[user]))
                for user in range(n_users)
            ])
        for beam_type in config["beam_types"]:
            beams = np.zeros((n_cells*n_tx, n_users), complex)
            for cell in range(n_cells):
                user_indices = slice(cell*served, (cell+1)*served)
                serving_links = np.column_stack(links[cell][user_indices])
                if beam_type == "MRT":
                    precoder = serving_links
                elif beam_type == "RZF":
                    precoder = serving_links @ np.linalg.inv(
                        serving_links.conj().T @ serving_links
                        + config["RZF_regularization"] * np.eye(served)
                    )
                else:
                    raise ValueError(f"Unknown beam type {beam_type}")
                precoder *= math.sqrt(config["per_station_power"]/served) / np.linalg.norm(precoder, axis=0)
                beams[cell*n_tx:(cell+1)*n_tx, user_indices] = precoder
                if not np.isclose(np.linalg.norm(precoder)**2,
                                  config["per_station_power"], rtol=0, atol=2e-12):
                    raise AssertionError("Incorrect station power")
            pool.append([
                (beams[:, [user]],
                 np.concatenate([cell_links[user] for cell_links in links])[:, None],
                 beams[:, [other for other in range(n_users) if other != user]])
                for user in range(n_users)
            ])
    if len(pool) != n_candidates or any(len(users) != n_users for users in pool):
        raise AssertionError("Incorrect pool size")
    return pool


def search_endpoint(method, ctx):
    if not method.accepted(ctx, 0.0):
        return -1
    low, high = 0, RHO_MAX_INDEX
    while low < high:
        middle = (low + high + 1) // 2
        if method.accepted(ctx, middle * RHO_STEP):
            low = middle
        else:
            high = middle - 1
    return low


def compare_endpoints(seeds, pools, methods, noise, gate_lookup):
    endpoint_methods = ("GK_dir", "MOMENT2", "EXACT_TR_FAST")
    records = []
    checks = Counter()
    for seed, pool in zip(seeds, pools, strict=True):
        for gamma in RADIUS_TARGETS:
            for candidate, users in enumerate(pool):
                by_method = {method: [] for method in endpoint_methods}
                for geometry in users:
                    contexts = {name: methods[name].prepare_warm(*geometry, gamma, noise)
                                for name in endpoint_methods}
                    indices = {name: search_endpoint(methods[name], contexts[name])
                               for name in endpoint_methods}
                    for name, indices_by_user in by_method.items():
                        indices_by_user.append(indices[name])
                    exact_index = indices["EXACT_TR_FAST"]
                    if max(indices["GK_dir"], indices["MOMENT2"]) > exact_index:
                        raise AssertionError(("Endpoint above reference", seed, gamma, candidate, indices))
                    checks["reference_endpoint_order_checks"] += 2
                    # Verify the accelerated boundary directly against the
                    # unaccelerated reference from the same spectral cache.
                    fast_exact = contexts["EXACT_TR_FAST"]
                    audit_context = {
                        "cache": fast_exact.cache, "H": fast_exact.H, "gamma": fast_exact.gamma,
                        "noise": fast_exact.noise, "p": fast_exact.p, "a": fast_exact.a,
                        "I0": fast_exact.I0, "beta0": fast_exact.beta0,
                    }
                    checkpoints = {max(0, exact_index), min(RHO_MAX_INDEX, exact_index + 1)}
                    for index in checkpoints:
                        if methods["EXACT_TR"].accepted(audit_context, index * RHO_STEP) != (index <= exact_index):
                            raise AssertionError(("Accelerated reference endpoint mismatch", seed, gamma, candidate, index))
                        checks["reference_endpoint_boundary_checks"] += 1
                minimum = {name: min(indices) for name, indices in by_method.items()}
                for case_g, rho in CASES:
                    if case_g != gamma:
                        continue
                    row = gate_lookup[seed, gamma, rho, candidate]
                    index = round(rho / RHO_STEP)
                    for name in endpoint_methods:
                        if row[name] != (minimum[name] >= index):
                            raise AssertionError(("Gate differs from grid endpoint", name, row, minimum))
                        checks["gate_to_grid_checks"] += 1
                records.append(dict(seed=seed, gamma=gamma, candidate=candidate, **minimum))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(0, len(seeds), (benchmark.BOOTSTRAP_REPS, len(seeds)))
    sums = {}
    for gamma in RADIUS_TARGETS:
        best = {name: np.array([max(0, max(row[name] for row in records
                                           if row["seed"] == seed and row["gamma"] == gamma))
                                for seed in seeds], dtype=float)*RHO_STEP for name in endpoint_methods}
        differences = best["MOMENT2"] - best["GK_dir"]
        sums[str(gamma)] = dict(
            mean_best_certified_grid_radius={name: float(np.mean(values)) for name, values in best.items()},
            CM_minus_GK_dir=dict(mean=float(np.mean(differences)),
                                ci95=np.quantile(differences[sampled].mean(axis=1), [0.025, .975]).tolist(),
                                positive_seed_count=int(np.count_nonzero(differences > 0))),
            exact_minus_CM_max_seed_gap=float(np.max(best["EXACT_TR_FAST"] - best["MOMENT2"])),
        )
    return records, dict(checks), sums


def run(args):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    methods, generator = benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    methods = {name: methods[name] for name in METHODS}
    seeds = SEEDS[:args.seed_count]
    if set(seeds) & (set(config["seeds"]) | set(benchmark.ARCHIVED_SEEDS)):
        raise AssertionError("Scale seeds overlap base cohorts")
    paths = (CONFIG, Path(__file__), ROOT / "eittee_experiments.py", ROOT / "certification_v611.py",
             ROOT / "summary_clients.py", ROOT / "results_v622_fair_runtime/fair_rules.py",
             *(ROOT / "results_v631_curvature_moments" / name for name in
               ("run_benchmark.py", "curvature.py", "fast_tr_control.py")))
    settings = dict(
        network_law=config["condition"], networks=NETWORKS, seeds=seeds,
        cross_cell_scale=config["cross_cell_scale"], noise_power=config["noise_power"],
        per_station_power=config["per_station_power"], RZF_regularization=config["RZF_regularization"],
        beam_order=config["beam_types"], codebook="2-bit nearest-phase quantization of 12 uniformly spaced DFT ramps",
        dft_indices={name: phased_codebook(net["N"], net["P"]//2)[1] for name, net in NETWORKS.items()},
        timing_gates=CASES, timing_budgets_ms=benchmark.BUDGETS_MS, timing_order_seed=ORDER_SEED,
        timing_repetitions=args.repeats, timing_modes=MODES,
        timing_boundary="first certificate in common candidate/user order, excludes channel/candidate generation and transfer",
        warm_setup="eager per-user state for all candidates; timed separately",
        deadlines="empirical median of technical repetitions on each independent seed",
        grid_step=RHO_STEP, grid_targets=RADIUS_TARGETS, bootstrap_replicates=benchmark.BOOTSTRAP_REPS,
        endpoint_bootstrap_seed=BOOTSTRAP_SEED, deadline_bootstrap_seed=benchmark.BOOTSTRAP_SEED,
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        processor=platform.processor(), threadpools=threadpool_info(),
        input_sha256={path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in paths},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "protocol.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    noise = config["noise_power"]
    cases = {}
    # Complete all timing work before the separate endpoint audit.
    for label, network in NETWORKS.items():
        work = args.out / label
        work.mkdir(exist_ok=True)
        print(label, "timing", flush=True)
        pools = [generate_pool(seed, network, config, generator.cn) for seed in seeds]
        rng = np.random.default_rng(ORDER_SEED)
        timings, rows, warm_builds = [], [], []
        for seed, pool in zip(seeds, pools, strict=True):
            for gamma, rho in CASES:
                timed, builds, approved = benchmark.measure(methods, pool, gamma, rho, noise,
                                                             args.repeats, rng, MODES)
                timings.extend(dict(seed=seed, gamma=gamma, rho=rho, **row) for row in timed)
                warm_builds.extend(dict(seed=seed, gamma=gamma, rho=rho, method=name, build_ms=ms)
                                   for name, ms in builds.items())
                for cid in range(len(pool)):
                    by_method = {name: mask[cid] for name, mask in approved.items()}
                    if (by_method["EXACT_TR_FAST"] != by_method["EXACT_TR"]
                            or (by_method["MOMENT2"] or by_method["GK_dir"]) and not by_method["EXACT_TR"]):
                        raise AssertionError(("Fixed gate mismatch", seed, gamma, rho, cid, by_method))
                    rows.append(dict(seed=seed, gamma=gamma, rho=rho, candidate=cid, **by_method))
            if seed % 8 == 4 or seed == seeds[-1]:
                print(label, "timed through seed", seed, flush=True)
        results, deadline_rows, medians = benchmark.summarize(timings, rows, warm_builds, methods,
                                                              MODES, CASES, seeds, args.repeats)
        for filename, data in (("raw_timing.csv", timings), ("candidate_audit.csv", rows),
                               ("warm_setup_timing.csv", warm_builds), ("budget_curve.csv", deadline_rows),
                               ("seed_medians.csv", medians)):
            benchmark.write_rows(work / filename, data)
        timing_summary = dict(candidate_gate_reference_comparisons=len(rows),
                              timed_decisions_checked_against_audits=len(timings), results=results)
        (work / "timing_summary.json").write_text(json.dumps(timing_summary, indent=2) + "\n", encoding="utf-8")
        cases[label] = (work, pools, rows, timing_summary)
    summary = {}
    for label, (work, pools, rows, timings) in cases.items():
        print(label, "endpoint audit", flush=True)
        lookup = {(row["seed"], row["gamma"], row["rho"], row["candidate"]): row for row in rows}
        endpoints, checks, endpoint_summary = compare_endpoints(seeds, pools, methods, noise, lookup)
        benchmark.write_rows(work / "candidate_endpoints.csv", endpoints)
        summary[label] = dict(timing=timings, endpoint_checks=checks, radius_summary=endpoint_summary)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(label, "completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--seed-count", type=int, default=len(SEEDS))
    parser.add_argument("--repeats", type=int, default=7)
    arguments = parser.parse_args()
    if not 1 <= arguments.seed_count <= len(SEEDS) or arguments.repeats < 1:
        parser.error("Invalid seed count or number of technical repetitions")
    with threadpool_limits(limits=1):
        run(arguments)
