"""Paired, fixed-gate CPU benchmark on the unchanged archived base pools."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Callable

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ARCHIVED_SEEDS = tuple(range(8201, 8301))
CASES = ((0.5, 0.30), (1.0, 0.30), (2.0, 0.15), (2.0, 0.30))
BUDGETS_MS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
ORDER_SEED = 2026111931
BOOTSTRAP_SEED = 2026111932
BOOTSTRAP_REPS = 4000


@dataclass(frozen=True)
class Method:
    prepare: Callable
    prepare_warm: Callable
    accepted: Callable


def find_root(hint: Path | None) -> Path:
    options = [hint] if hint is not None else [Path.cwd(), *HERE.parents]
    for option in options:
        if (option / "certification_v611.py").is_file():
            return option.resolve()
    raise FileNotFoundError("Pass --repo-root with certification_v611.py and configs/.")


def load_methods(root: Path, baselines_only: bool, fast_exact: bool):
    sys.path[:0] = [str(root), str(root / "results_v622_fair_runtime"),
                    str(root / "results_v620_corrected")]
    import certification_v611 as cert
    import eittee_experiments as generator
    import fair_rules as checked
    from summary_clients import tau_summary

    def exact_prepare(b, h, C, gamma, noise):
        ctx = checked.ctx_exact(b, h, C, gamma, noise)
        ctx["cache"] = cert.build_lowrank_cache(b, h, C, gamma, noise)
        return ctx

    def exact_accepted(ctx, rho):
        r = rho * ctx["H"]
        tau = tau_summary(ctx["p"], ctx["a"], ctx["I0"], ctx["beta0"],
                          ctx["gamma"], ctx["noise"], r)
        return cert.tr_decide(ctx["cache"], r, tau, rel_tol=1e-12,
                              reject_tau=0.0)["decision"] == "accepted"

    def summary_method(name, prepare_arrays):
        def warm_prepare(*geometry):
            ctx = checked.ctx_summary_raw(*geometry)
            prepare_arrays(ctx)
            return ctx

        def accepted(ctx, rho):
            return checked.is_certified(ctx, name, rho)

        return Method(checked.ctx_summary_raw, warm_prepare, accepted)

    methods = {
        "SQ_dir": summary_method("SQ_dir", checked._ensure_ldir_sep),
        "GK_dir": summary_method("GK_dir", checked._ensure_ldir_joint),
        "EXACT_TR": Method(exact_prepare, exact_prepare, exact_accepted),
    }
    if not baselines_only:
        import curvature
        methods["MOMENT2"] = Method(curvature.ctx_raw, curvature.ctx_raw,
                                    curvature.is_certified)
    if fast_exact:
        import fast_tr_control
        methods["EXACT_TR_FAST"] = Method(
            fast_tr_control.prepare_raw, fast_tr_control.prepare_raw,
            fast_tr_control.is_certified,
        )
    return methods, generator


def first_certificate(method, pool, gamma, rho, noise, prepared=None):
    for cid, users in enumerate(pool):
        contexts = prepared[cid] if prepared is not None else None
        for uid, (b, h, C) in enumerate(users):
            ctx = method.prepare(b, h, C, gamma, noise) if contexts is None else contexts[uid]
            if not method.accepted(ctx, rho):
                break
        else:
            return cid
    return None


def prepare_pool(method, pool, gamma, noise):
    return [[method.prepare_warm(b, h, C, gamma, noise) for b, h, C in users]
            for users in pool]


def audit_pool(methods, prepared, rho):
    return {name: [all(method.accepted(user_ctx, rho) for user_ctx in users)
                   for users in prepared[name]]
            for name, method in methods.items()}


def measure(methods, pool, gamma, rho, noise, repeats, rng, requested_modes):
    names = tuple(methods)
    prepared = {}
    build_ms = {}
    for index in rng.permutation(len(names)):
        name = names[index]
        tick = perf_counter_ns()
        prepared[name] = prepare_pool(methods[name], pool, gamma, noise)
        build_ms[name] = (perf_counter_ns() - tick) / 1e6

    tasks = [(name, mode) for mode in requested_modes for name in names]
    ticks = []
    for repeat in range(-1, repeats):
        for order, index in enumerate(rng.permutation(len(tasks))):
            name, mode = tasks[index]
            method = methods[name]
            cached = prepared[name] if mode == "warm" else None
            tick = perf_counter_ns()
            selected = first_certificate(method, pool, gamma, rho, noise, cached)
            elapsed_ms = (perf_counter_ns() - tick) / 1e6
            if repeat >= 0:
                ticks.append(dict(method=name, mode=mode, repeat=repeat,
                                  order=order, decision_ms=elapsed_ms, selected=selected))
    approved = audit_pool(methods, prepared, rho)
    expected = {name: next((cid for cid, ok in enumerate(mask) if ok), None)
                for name, mask in approved.items()}
    for row in ticks:
        if row["selected"] != expected[row["method"]]:
            raise AssertionError(("timed-audit mismatch", gamma, rho, row, expected))
    return ticks, build_ms, approved


def read_previous(path, cases, seeds):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        csv_rows = csv.DictReader(handle)
        rows = {(int(r["seed"]), float(r["gamma"]), int(r["candidate"]), r["method"]): r
                for r in csv_rows if int(r["seed"]) in seeds
                and r["method"] in {"SQ_dir", "GK_dir"}}
    return {(seed, gamma, rho, cid, method): row[f"gate{rho:g}"] == "True"
            for (seed, row_target, cid, method), row in rows.items()
            for gamma, rho in cases if gamma == row_target}


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def quantiles(sample):
    if len(sample) == 0:
        return {"p50_ms": None, "p95_ms": None}
    mid, tail = np.quantile(sample, [0.5, 0.95])
    return {"p50_ms": float(mid), "p95_ms": float(tail)}


def summarize(rows, candidate_rows, builds, names, modes, cases, seeds, repeats):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(0, len(seeds), (BOOTSTRAP_REPS, len(seeds)))
    answer, curves, seed_medians = {}, [], []
    for gamma, rho in cases:
        gate = f"{gamma:g}/{rho:.2f}"
        candidates = [r for r in candidate_rows if (r["gamma"], r["rho"]) == (gamma, rho)]
        gate_rows = [r for r in rows if (r["gamma"], r["rho"]) == (gamma, rho)]
        gate_builds = [r for r in builds if (r["gamma"], r["rho"]) == (gamma, rho)]
        answer[gate] = dict(candidate_counts={name: sum(r[name] for r in candidates)
                                             for name in names},
                            certified_outside_guarded_TR={name: sum(r[name] and not r["EXACT_TR"]
                                                                     for r in candidates)
                                                          for name in names if name != "EXACT_TR"},
                            warm_setup_by_seed={name: quantiles([r["build_ms"] for r in gate_builds
                                                                if r["method"] == name])
                                                for name in names}, modes={})
        for mode in modes:
            method_summary, indicators = {}, {}
            for name in names:
                group = sorted((r for r in gate_rows if r["method"] == name and r["mode"] == mode),
                               key=lambda r: (r["seed"], r["repeat"]))
                if len(group) != len(seeds) * repeats:
                    raise AssertionError(("incomplete timings", gamma, rho, mode, name, len(group)))
                durations = np.array([r["decision_ms"] for r in group]).reshape(len(seeds), repeats)
                successes = np.array([r["selected"] is not None for r in group]).reshape(len(seeds), repeats)
                assert np.all(successes == successes[:, :1])
                medians = np.median(durations, axis=1)
                has_candidate = successes[:, 0]
                budgeted = (medians[:, None] <= BUDGETS_MS) & has_candidate[:, None]
                indicators[name] = budgeted
                method_summary[name] = dict(available_pools=int(has_candidate.sum()),
                                            all_queries=quantiles(medians),
                                            successful_queries=quantiles(medians[has_candidate]),
                                            deadline_counts={str(b): int(budgeted[:, i].sum())
                                                             for i, b in enumerate(BUDGETS_MS)})
                for seed, median, ok, group_start in zip(seeds, medians, has_candidate, group[::repeats]):
                    seed_medians.append(dict(seed=seed, gamma=gamma, rho=rho, mode=mode,
                                              method=name, decision_ms=float(median),
                                              certified=int(ok), selected=group_start["selected"]))
                for i, budget in enumerate(BUDGETS_MS):
                    curves.append(dict(gamma=gamma, rho=rho, mode=mode, method=name,
                                       budget_ms=budget, certified_pools=int(budgeted[:, i].sum()),
                                       total_pools=len(seeds)))
            paired = {}
            if "MOMENT2" in indicators:
                for baseline in ("GK_dir", "EXACT_TR", "EXACT_TR_FAST"):
                    if baseline not in indicators:
                        continue
                    gap = indicators["MOMENT2"].astype(int) - indicators[baseline].astype(int)
                    low, high = np.quantile(gap[sampled].mean(axis=1) * 100.0, [0.025, 0.975], axis=0)
                    paired[f"MOMENT2_minus_{baseline}"] = {
                        str(budget): {"pool_count_difference": int(gap[:, i].sum()),
                                      "availability_difference_pp_95_pointwise": [float(low[i]), float(high[i])]}
                        for i, budget in enumerate(BUDGETS_MS)}
            answer[gate]["modes"][mode] = dict(methods=method_summary, paired_deadline_gains=paired)
    return answer, curves, seed_medians


def run(args):
    root = find_root(args.repo_root)
    methods, generator = load_methods(root, args.baselines_only, args.fast_exact)
    config_path = root / "configs/eittee_v611_protocol.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    network = config["base_network"]
    noise = config["noise_power"]
    seeds = ARCHIVED_SEEDS[:args.seed_count]
    if set(seeds).intersection(config["seeds"]):
        raise AssertionError("Archived cohort must be disjoint from development seeds.")
    cases = CASES[:1] if args.primary_only else CASES
    modes = ("cold", "warm") if args.mode == "both" else (args.mode,)
    old = args.archived_candidate_csv or (
        root / "tmp/second_reviewer_revision_20261112/holdout/candidate_grid_endpoints.csv")
    previous = read_previous(old, cases, seeds) if old.is_file() else None
    rng = np.random.default_rng(ORDER_SEED)
    timings, candidate_rows, warm_builds = [], [], []
    prior_checks = 0
    for seed in seeds:
        instances = generator.candidates(seed, network, config)
        pool = [candidate["users"] for candidate in instances]
        if len(pool) != network["P"] or any(len(users) != network["L"] * network["K"] for users in pool):
            raise AssertionError(("archived pool shape changed", seed))
        for gamma, rho in cases:
            timed, build, approved = measure(methods, pool, gamma, rho, noise, args.repeats, rng, modes)
            timings.extend(dict(seed=seed, gamma=gamma, rho=rho, **r) for r in timed)
            warm_builds.extend(dict(seed=seed, gamma=gamma, rho=rho, method=name, build_ms=ms)
                               for name, ms in build.items())
            for cid in range(len(pool)):
                by_method = {}
                for name, mask in approved.items():
                    by_method[name] = mask[cid]
                    if previous is not None and name in ("SQ_dir", "GK_dir"):
                        key = seed, gamma, rho, cid, name
                        if by_method[name] != previous[key]:
                            raise AssertionError(("frozen decision changed", key))
                        prior_checks += 1
                if args.fast_exact and by_method["EXACT_TR_FAST"] != by_method["EXACT_TR"]:
                    raise AssertionError(("optimized TR disagrees", seed, gamma, rho, cid, by_method))
                candidate_rows.append(dict(seed=seed, gamma=gamma, rho=rho, candidate=cid, **by_method))
    results, curves, seed_medians = summarize(timings, candidate_rows, warm_builds, methods, modes,
                                              cases, seeds, args.repeats)
    root_label = {"network": network, "seeds": [seeds[0], seeds[-1]],
                  "seed_count": len(seeds), "primary": {"gamma": CASES[0][0], "rho": CASES[0][1]},
                  "cases": cases, "budgets_ms": BUDGETS_MS, "modes": modes,
                  "candidate_order": "archived ascending ID; same early exit by user and candidate",
                  "output": "first configuration with all users certified, or no certificate",
                  "timing": "total CPU-path elapsed wall time, perf_counter_ns; excludes channel generation, I/O and transfer",
                  "cold": "from available raw (b,h,C) through lazy context construction and first candidate",
                  "warm": "geometry-dependent per-user parameters and angular arrays / TR spectral cache already built; timed query to first candidate",
                  "warm_setup": "one untimed-for-query setup for all candidates and all users per seed, target and gate; reported separately",
                  "deadline": "certified and median of paired repetitions no higher than the deadline; empirical",
                  "decision_level": "finite precision common tau_summary, guarded lower > tau; unpassed is not infeasible",
                  "uncertainty": "paired seed percentile bootstrap, pointwise; descriptive comparisons",
                  "repeats": args.repeats, "warmup_repetitions_per_seed_case_mode": 1,
                  "order_seed": ORDER_SEED, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_reps": BOOTSTRAP_REPS,
                  "frozen_candidate_decision_regression_checks": prior_checks,
                  "timed_decisions_checked_against_audits": len(timings),
                  "python": platform.python_version(), "numpy": np.__version__,
                  "platform": platform.platform(), "processor": platform.processor(),
                  "threadpools": [{k: r.get(k) for k in ("internal_api", "num_threads", "version", "architecture")}
                                  for r in threadpool_info()],
                  "input_sha256": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in (config_path, root / "eittee_experiments.py",
                                                root / "certification_v611.py",
                                                root / "results_v622_fair_runtime/fair_rules.py")},
                  "local_solver_sha256": {
                      name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                      for name in (("curvature.py", "fast_tr_control.py") if args.fast_exact else ("curvature.py",))
                  },
                  "previous_candidate_csv_sha256": hashlib.sha256(old.read_bytes()).hexdigest()
                                                   if previous is not None else None}
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "raw_timing.csv", timings)
    write_rows(args.out / "candidate_audit.csv", candidate_rows)
    write_rows(args.out / "warm_setup_timing.csv", warm_builds)
    write_rows(args.out / "budget_curve.csv", curves)
    write_rows(args.out / "seed_medians.csv", seed_medians)
    summary = dict(protocol=root_label, results=results)
    (args.out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for gate, result in results.items():
        print(f"{gate} | certified candidates {result['candidate_counts']}")
        for mode, mode_result in result["modes"].items():
            print(f"{mode} | certified pools", {name: r["available_pools"]
                                                 for name, r in mode_result["methods"].items()})
    print(f"Verified {prior_checks} frozen candidate decisions; wrote {args.out}")
    if any(sum(result["certified_outside_guarded_TR"].values()) for result in results.values()):
        raise AssertionError("A summary method certified a candidate outside the guarded TR set.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--archived-candidate-csv", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "benchmark")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed-count", type=int, default=100)
    parser.add_argument("--mode", choices=("cold", "warm", "both"), default="both")
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--fast-exact", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seed_count <= len(ARCHIVED_SEEDS) or args.repeats < 1:
        parser.error("seed count must be 1..100 and repetitions must be positive")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
