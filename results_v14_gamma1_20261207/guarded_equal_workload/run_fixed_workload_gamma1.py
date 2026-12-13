"""Measure equal-count, paired QoS certification workloads on seeds 8301--8400."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
ROOT = PROJECT_ROOT / "tmp/v13_m8_n32_20261207/archive"
sys.path.insert(0, str(ROOT / "results_v631_curvature_moments"))
import run_benchmark as bench

# The reference driver configures single-threaded numerical libraries first.
import numpy as np

SEEDS = tuple(range(8301, 8401))
METHODS = ("GK_dir", "MOMENT2", "EXACT_TR_FAST")
MODES = ("cold_full", "cold_lazy", "warm")
GAMMA, RHO = 1.0, 0.30
REPEATS = 7


def load_archive(path):
    by_seed = {seed: {} for seed in SEEDS}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (float(row["gamma"]), float(row["rho"])) == (GAMMA, RHO):
                by_seed[int(row["seed"])][int(row["candidate"])] = {
                    name: row[name] == "True" for name in METHODS
                }
    for seed, candidates in by_seed.items():
        if set(candidates) != set(range(12)):
            raise ValueError(f"Incomplete archive candidate set for seed {seed}")
    return path, by_seed


def evaluate_full(method, pool, noise, prepared=None):
    mask = []
    for cid, users in enumerate(pool):
        accepted = True
        for uid, (b, h, C) in enumerate(users):
            ctx = (method.prepare(b, h, C, GAMMA, noise)
                   if prepared is None else prepared[cid][uid])
            passed = method.accepted(ctx, RHO)
            # Evaluate before combining flags. Both user and candidate counts
            # remain fixed even after a failing user or a passing candidate.
            accepted = accepted and passed
        mask.append(accepted)
    return tuple(mask)


def count_first_return(method, pool, noise):
    checks = 0
    for cid, users in enumerate(pool):
        for b, h, C in users:
            checks += 1
            if not method.accepted(method.prepare(b, h, C, GAMMA, noise), RHO):
                break
        else:
            return cid + 1, checks, cid
    return len(pool), checks, None


def encode(mask):
    return "".join("1" if ok else "0" for ok in mask)


def measure_seed(seed, pool, methods, noise, archive, rng):
    masks = {name: tuple(archive[cid][name] for cid in range(len(pool))) for name in METHODS}
    prepared = {}
    for index in rng.permutation(len(METHODS)):
        name = METHODS[index]
        prepared[name] = bench.prepare_pool(methods[name], pool, GAMMA, noise)
    jobs = [(name, mode) for name in METHODS for mode in MODES]
    timings = []
    user_count = sum(len(users) for users in pool)
    for repeat in range(-1, REPEATS):
        for order, index in enumerate(rng.permutation(len(jobs))):
            name, mode = jobs[index]
            method = methods[name]
            cache = prepared[name] if mode == "warm" else None
            start = perf_counter_ns()
            if mode == "cold_full":
                cache = bench.prepare_pool(method, pool, GAMMA, noise)
            gate_start = perf_counter_ns() if mode == "cold_full" else start
            mask = evaluate_full(method, pool, noise, cache)
            stop = perf_counter_ns()
            if mask != masks[name]:
                raise AssertionError((seed, repeat, name, mode, mask, masks[name]))
            if repeat >= 0:
                timings.append(dict(
                    seed=seed, repeat=repeat, order=order, method=name, mode=mode,
                    candidate_checks=len(pool), user_checks=user_count,
                    prepare_ms=(gate_start-start)/1e6 if mode == "cold_full" else None,
                    gate_ms=(stop-gate_start)/1e6 if mode != "cold_lazy" else None,
                    total_ms=(stop-start)/1e6, accepted_mask=encode(mask),
                    accepted_candidates=sum(mask),
                ))
    first_return = []
    for name in METHODS:
        candidates, users, selected = count_first_return(methods[name], pool, noise)
        expected = next((cid for cid, ok in enumerate(masks[name]) if ok), None)
        if selected != expected:
            raise AssertionError((seed, name, selected, expected))
        first_return.append(dict(
            seed=seed, method=name, checked_candidates=candidates, checked_users=users,
            selected=selected, available=selected is not None,
        ))
    return timings, first_return


def latency_summary(timings, first):
    per_seed = []
    methods = {}
    medians = {}
    for name in METHODS:
        first_group = [row for row in first if row["method"] == name]
        methods[name] = {
            "first_return": {
                "available_pools": sum(row["available"] for row in first_group),
                **{
                    key: {
                        "mean": float(np.mean(sample)),
                        "p50": float(np.quantile(sample, 0.5)),
                        "p95": float(np.quantile(sample, 0.95)),
                    }
                    for key in ("checked_candidates", "checked_users")
                    for sample in ([row[key] for row in first_group],)
                },
            },
        }
        for mode in MODES:
            sample = sorted(
                (row for row in timings if (row["method"], row["mode"]) == (name, mode)),
                key=lambda row: (row["seed"], row["repeat"]),
            )
            assert len(sample) == len(SEEDS)*REPEATS
            fields = [key for key in ("prepare_ms", "gate_ms", "total_ms") if sample[0][key] is not None]
            stages = {}
            for key in fields:
                raw = np.asarray([row[key] for row in sample]).reshape(len(SEEDS), REPEATS)
                stages[key] = np.median(raw, axis=1)
                medians[name, mode, key] = stages[key]
            methods[name][mode] = {key: bench.quantiles(values) for key, values in stages.items()}
            for i, seed in enumerate(SEEDS):
                per_seed.append(dict(
                    seed=seed, method=name, mode=mode, **{
                        key: float(stages[key][i]) if key in stages else None
                        for key in ("prepare_ms", "gate_ms", "total_ms")
                    },
                ))
    rng = np.random.default_rng(bench.BOOTSTRAP_SEED)
    boot = rng.integers(0, len(SEEDS), (bench.BOOTSTRAP_REPS, len(SEEDS)))
    paired = {}
    for (name, mode, stage), a in medians.items():
        if name != "MOMENT2":
            continue
        for comparator in ("GK_dir", "EXACT_TR_FAST"):
            b = medians[comparator, mode, stage]
            delta = a-b
            paired[f"CM_minus_{comparator}/{mode}/{stage}"] = {
                "median_difference_ms": float(np.median(delta)),
                "pointwise_ci95_ms": [float(x) for x in
                    np.quantile(np.median(delta[boot], axis=1), [0.025, 0.975])],
            }
    return methods, paired, per_seed


def run(out, reference):
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    archive_path, archive = load_archive(reference.resolve())
    cfg_path = ROOT / "configs/eittee_v611_protocol.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    methods, generate = bench.load_methods(ROOT, baselines_only=False, fast_exact=True)
    noise, network = cfg["noise_power"], cfg["base_network"]
    rng = np.random.default_rng(bench.ORDER_SEED)
    raw, checks = [], []
    with bench.threadpool_limits(limits=1):
        environment = bench.threadpool_info()
        for seed in SEEDS:
            pool = [entry["users"] for entry in generate.candidates(seed, network, cfg)]
            assert len(pool) == 12 and all(len(users) == 4 for users in pool)
            rows, counts = measure_seed(seed, pool, methods, noise, archive[seed], rng)
            raw.extend(rows)
            checks.extend(counts)
            if seed % 20 == 0:
                print(f"Completed {seed} ({seed-SEEDS[0]+1}/{len(SEEDS)})", flush=True)
    latency, paired, medians = latency_summary(raw, checks)
    bench.write_rows(out / "fixed_workload_timing.csv", raw)
    bench.write_rows(out / "fixed_workload_seed_medians.csv", medians)
    bench.write_rows(out / "first_return_counts.csv", checks)
    dependencies = (
        ROOT / "results_v631_curvature_moments/run_benchmark.py",
        ROOT / "results_v631_curvature_moments/curvature.py",
        ROOT / "results_v631_curvature_moments/fast_tr_control.py",
        ROOT / "results_v622_fair_runtime/fair_rules.py",
        ROOT / "results_v620_corrected/directional_bound_v2.py",
        ROOT / "eittee_experiments.py",
        ROOT / "certification_v611.py",
        ROOT / "summary_clients.py",
        archive_path, cfg_path, Path(__file__).resolve(),
    )
    summary = {
        "protocol": {
            "network": network,
            "seeds": [SEEDS[0], SEEDS[-1]], "seed_count": len(SEEDS),
            "gates": {"gamma": GAMMA, "rho": RHO}, "warmups": 1, "repeats": REPEATS,
            "randomized_order_seed": bench.ORDER_SEED,
            "candidate_checks": 12, "user_checks": 48,
            "cold_full": "Prepare complete states for all 48 users, then evaluate all 48 gates.",
            "cold_lazy": "Use the operational lazy per-user constructor immediately before each gate; evaluate all 48 gates.",
            "warm": "Evaluate all 48 gates using reusable prebuilt state.",
            "scope": "Single-machine wall clock in a warmed Python process; channel, beam, and pool generation, audit, and I/O are excluded.",
            "numpy": np.__version__, "python": platform.python_version(),
            "platform": platform.platform(), "processor": platform.processor(),
            "thread_pools": [{key: lib[key] for key in ("user_api", "internal_api", "num_threads", "version")}
                             for lib in environment],
            "source_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                               for p in dependencies},
            "started_at_utc": started, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "archive_candidate_decision_matches": len(raw) * 12,
        "first_return_selection_matches": len(checks),
        "latency": latency,
        "paired_latency_ms": paired,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["latency"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.reference)
