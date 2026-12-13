"""Matched first-return and build timing for one- and two-moment certificates."""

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
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "results_v631_curvature_moments"))
import run_benchmark as bench

import numpy as np

SEEDS = tuple(range(8301, 8401))
METHODS = ("MOMENT1", "MOMENT2", "EXACT_TR_FAST")
MODES = ("cold", "warm")
GAMMA, RHO = 0.5, 0.30
GATE_INDEX = 60
REPEATS = 7
BUDGETS = np.array((0.10, 0.25, 0.5, 1.0, 2.0, 4.0))
CONFIG = ROOT / "configs/eittee_v611_protocol.json"
FROZEN = ROOT / "results_v633_fresh_validation/benchmark/candidate_audit.csv"
COMMON = ROOT / "results_v634_moment_ablation/results/user_ablation.csv"


def load_prior():
    with FROZEN.open(encoding="utf-8-sig", newline="") as handle:
        frozen = {
            (int(row["seed"]), int(row["candidate"])):
                {name: row[name] == "True" for name in METHODS[1:]}
            for row in csv.DictReader(handle)
            if (float(row["gamma"]), float(row["rho"])) == (GAMMA, RHO)
        }
    with COMMON.open(encoding="utf-8-sig", newline="") as handle:
        common = {
            (int(row["seed"]), int(row["candidate"]), int(row["user"])):
                int(row["one_moment"])
            for row in csv.DictReader(handle)
        }
    assert len(frozen) == 1200 and len(common) == 4800
    return frozen, common


def summarize(timings, builds, audit, diagnostics):
    rng = np.random.default_rng(bench.BOOTSTRAP_SEED)
    choices = rng.integers(0, len(SEEDS), (bench.BOOTSTRAP_REPS, len(SEEDS)))
    result = {"modes": {}, "complete_build": {}, "audit": diagnostics,
              "candidate_counts": {name: int(sum(row[name] for row in audit)) for name in METHODS}}
    seed_rows = []
    for mode in MODES:
        summaries, paired_median, paired_all, paired_fraction = {}, {}, {}, {}
        for name in METHODS:
            sample = sorted((row for row in timings if (row["method"], row["mode"]) == (name, mode)),
                            key=lambda row: (row["seed"], row["repeat"]))
            durations = np.array([row["decision_ms"] for row in sample]).reshape(len(SEEDS), REPEATS)
            succeeds = np.array([row["selected"] is not None for row in sample]).reshape(len(SEEDS), REPEATS)
            assert np.all(succeeds == succeeds[:, :1])
            medians = np.median(durations, axis=1)
            hits = (durations[:, :, None] <= BUDGETS) & succeeds[:, :, None]
            paired_median[name] = (medians[:, None] <= BUDGETS) & succeeds[:, :1]
            paired_all[name] = hits.all(axis=1)
            paired_fraction[name] = hits.mean(axis=1)
            summaries[name] = {
                "available_pools": int(np.sum(succeeds[:, 0])),
                "query_seed_medians": bench.quantiles(medians),
                "deadline": {
                    str(budget): {
                        "seed_median_pools": int(paired_median[name][:, i].sum()),
                        "all_seven_pools": int(paired_all[name][:, i].sum()),
                        "pooled_hits_out_of_700": int(hits[:, :, i].sum()),
                        "by_pool_hit_histogram_0_to_7": np.bincount(hits[:, :, i].sum(axis=1), minlength=8).tolist(),
                    } for i, budget in enumerate(BUDGETS)
                },
            }
            for i, seed in enumerate(SEEDS):
                seed_rows.append(dict(seed=seed, mode=mode, method=name,
                                      decision_ms=float(medians[i]), certified=bool(succeeds[i, 0]),
                                      selected=sample[REPEATS * i]["selected"]))
        contrasts = {}
        for a, b in (("MOMENT1", "MOMENT2"), ("MOMENT1", "EXACT_TR_FAST"),
                     ("MOMENT2", "EXACT_TR_FAST")):
            comparison = {}
            for label, indicators in (("median", paired_median), ("all_seven", paired_all),
                                      ("pooled_repetitions", paired_fraction)):
                gap = indicators[a].astype(float) - indicators[b]
                limits = np.quantile(gap[choices].mean(axis=1) * 100, (.025, .975), axis=0)
                comparison[label] = {
                    str(budget): {
                        "difference_pp": float(gap[:, i].mean() * 100),
                        "paired_seed_bootstrap_ci95_pp": [float(v) for v in limits[:, i]],
                    } for i, budget in enumerate(BUDGETS)
                }
            contrasts[f"{a}_minus_{b}"] = comparison
        result["modes"][mode] = {"methods": summaries, "paired_differences": contrasts}
    for name in METHODS:
        sample = sorted((row for row in builds if row["method"] == name),
                        key=lambda row: (row["seed"], row["repeat"]))
        per_seed = np.median(np.array([row["build_ms"] for row in sample]).reshape(len(SEEDS), REPEATS), axis=1)
        result["complete_build"][name] = bench.quantiles(per_seed)
    return result, seed_rows


def audit_summary(candidates, user_rows, witnesses):
    return {
        "rational_positive_witnesses": len(witnesses),
        "minimum_rational_slack": float(min(row["slack"] for row in witnesses)),
        "prior_dense_grid_gate_differences": int(sum(
            row["positive_gate"] != row["dense_positive_gate"] for row in user_rows)),
        "prior_dense_grid_user_endpoint_differences": int(sum(
            row["endpoint"] != row["dense_endpoint"] for row in user_rows)),
        "maximum_grid_index_difference": int(max(
            abs(row["endpoint"] - row["dense_endpoint"]) for row in user_rows)),
        "prior_archive_candidate_decision_matches": len(candidates) * 2,
    }


def protocol(started, finished, environment):
    sources = (Path(__file__).resolve(), HERE / "one_moment.py", CONFIG, FROZEN, COMMON,
               ROOT / "eittee_experiments.py", ROOT / "certification_v611.py", ROOT / "summary_clients.py",
               ROOT / "results_v631_curvature_moments/run_benchmark.py",
               ROOT / "results_v631_curvature_moments/curvature.py",
               ROOT / "results_v631_curvature_moments/witness_audit.py",
               ROOT / "results_v631_curvature_moments/fast_tr_control.py")
    return {
        "role": "Secondary paired timing diagnostic on an existing seed cohort",
        "seeds": [SEEDS[0], SEEDS[-1]], "seed_count": len(SEEDS), "gate": [GAMMA, RHO],
        "methods": list(METHODS), "repeats": REPEATS, "warmups": 1,
        "budgets_ms": BUDGETS.tolist(), "order_seed": bench.ORDER_SEED,
        "build_order_seed": bench.ORDER_SEED + 1, "bootstrap_seed": bench.BOOTSTRAP_SEED,
        "bootstrap_draws": bench.BOOTSTRAP_REPS,
        "scope": "Computation-path wall time in one warmed process, after original arrays exist.",
        "platform": platform.platform(), "processor": platform.processor(),
        "python": platform.python_version(), "numpy": np.__version__,
        "threads": [{key: lib[key] for key in ("user_api", "internal_api", "num_threads", "version")}
                    for lib in environment],
        "started_at_utc": started, "finished_at_utc": finished,
        "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
    }


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    available, gen = bench.load_methods(ROOT, baselines_only=False, fast_exact=True)
    import curvature
    from one_moment import prepare_raw, audit_secant
    from witness_audit import prepare_witness

    available["MOMENT1"] = bench.Method(prepare_raw, prepare_raw, curvature.is_certified)
    methods = {name: available[name] for name in METHODS}
    network, noise = cfg["base_network"], cfg["noise_power"]
    frozen, common = load_prior()
    order = np.random.default_rng(bench.ORDER_SEED)
    build_order = np.random.default_rng(bench.ORDER_SEED + 1)
    pools = {}
    timings, builds, candidates, user_rows, witnesses = [], [], [], [], []
    with bench.threadpool_limits(limits=1):
        environment = bench.threadpool_info()
        print("Timing starts: interleaved first-return and full-pool construction", flush=True)
        for seed in SEEDS:
            pool = [entry["users"] for entry in gen.candidates(seed, network, cfg)]
            assert len(pool) == 12 and all(len(users) == 4 for users in pool)
            pools[seed] = pool
            rows, _, masks = bench.measure(methods, pool, GAMMA, RHO, noise, REPEATS, order, MODES)
            timings.extend(dict(seed=seed, gamma=GAMMA, rho=RHO, **row) for row in rows)
            for cid in range(len(pool)):
                decisions = {name: masks[name][cid] for name in METHODS}
                if any(decisions[name] != frozen[seed, cid][name] for name in METHODS[1:]):
                    raise AssertionError(("production decision changed", seed, cid, decisions))
                if decisions["MOMENT1"] and not decisions["EXACT_TR_FAST"]:
                    raise AssertionError(("one-moment accepted outside guarded reference", seed, cid))
                candidates.append(dict(seed=seed, candidate=cid, **decisions))
            for repeat in range(-1, REPEATS):
                for position, index in enumerate(build_order.permutation(len(METHODS))):
                    name = METHODS[index]
                    tick = perf_counter_ns()
                    cache = bench.prepare_pool(methods[name], pool, GAMMA, noise)
                    elapsed = (perf_counter_ns() - tick) / 1e6
                    if repeat >= 0:
                        builds.append(dict(seed=seed, repeat=repeat, order=position, method=name,
                                           user_states=48, build_ms=elapsed))
                    del cache
        print("Timing complete; auditing user-level grid decisions and rational witnesses", flush=True)
        for seed, pool in pools.items():
            for cid, users in enumerate(pool):
                for uid, (b, h, C) in enumerate(users):
                    context = prepare_raw(b, h, C, GAMMA, noise)
                    endpoint = curvature.grid_endpoint(context)
                    net, witness = curvature.witness(context, RHO)
                    prior_endpoint = common[seed, cid, uid]
                    if (endpoint >= GATE_INDEX) != (net > 0):
                        raise AssertionError(("one-moment endpoint differs from gate", seed, cid, uid))
                    user_rows.append(dict(seed=seed, candidate=cid, user=uid,
                                          endpoint=endpoint, dense_endpoint=prior_endpoint,
                                          positive_gate=net > 0, dense_positive_gate=prior_endpoint >= GATE_INDEX))
                    if net > 0:
                        exact = prepare_witness(b, h, C, GAMMA, noise, context.shift)
                        audit = audit_secant(exact, RHO, witness)
                        if not audit["verified"]:
                            raise AssertionError(("one-moment witness failed", seed, cid, uid, audit))
                        witnesses.append(dict(seed=seed, candidate=cid, user=uid, shift=context.shift,
                                              multiplier=witness, guarded_net=net, **audit))
    diagnostics = audit_summary(candidates, user_rows, witnesses)
    report, medians = summarize(timings, builds, candidates, diagnostics)
    bench.write_rows(out / "raw_timing.csv", timings)
    bench.write_rows(out / "build_timing.csv", builds)
    bench.write_rows(out / "seed_medians.csv", medians)
    bench.write_rows(out / "candidate_audit.csv", candidates)
    bench.write_rows(out / "user_endpoints.csv", user_rows)
    bench.write_rows(out / "rational_witnesses.csv", witnesses)
    report["protocol"] = protocol(started, datetime.now(timezone.utc).isoformat(), environment)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit": diagnostics, "counts": report["candidate_counts"],
                      "build": report["complete_build"],
                      "first_return": {mode: {name: {
                          "median_ms": row["query_seed_medians"]["p50_ms"],
                          "1 ms": row["deadline"]["1.0"],
                      } for name, row in report["modes"][mode]["methods"].items()}
                                       for mode in MODES}}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
