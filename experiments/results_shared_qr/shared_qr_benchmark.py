"""Paired cold/warm benchmark for CM1, CM2, TR-Fast, TR-Shared, and TR-Block.

Runs on the primary (8301-8400) and confirmation (91001-91100) two-cell cohorts
as well as the enlarged (16,3,64) and (32,4,128) codebook cohorts (8501-8524).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

for _env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "results_v631_curvature_moments"),
    str(ROOT / "results_v635_one_moment"),
    str(ROOT / "results_v632_review_scale"),
    str(ROOT / "results_v622_fair_runtime"),
    str(ROOT / "results_v620_corrected"),
    str(HERE),
]

import block_tr
import curvature
import eittee_experiments as generator
import fast_tr_control
import one_moment
import run_scale
import shared_tr


def _first_user_rule(prep_fn, check_fn, pool, gamma, rho, noise, prepared=None):
    for cid, users in enumerate(pool):
        if prepared is None:
            for b, h, C in users:
                if not check_fn(prep_fn(b, h, C, gamma, noise), rho):
                    break
            else:
                return cid
        else:
            for uid in range(len(users)):
                if not check_fn(prepared[cid][uid], rho):
                    break
            else:
                return cid
    return None


def _prepare_pool_user(prep_fn, pool, gamma, noise):
    return [[prep_fn(b, h, C, gamma, noise) for b, h, C in users] for users in pool]


def build_runners(n_cells=2):
    return {
        "CM1": (
            lambda pool, g, n: _prepare_pool_user(one_moment.prepare_raw, pool, g, n),
            lambda pool, g, r, n, prep=None: _first_user_rule(
                one_moment.prepare_raw, curvature.is_certified, pool, g, r, n, prep
            ),
            curvature.is_certified,
        ),
        "CM2": (
            lambda pool, g, n: _prepare_pool_user(curvature.ctx_raw, pool, g, n),
            lambda pool, g, r, n, prep=None: _first_user_rule(
                curvature.ctx_raw, curvature.is_certified, pool, g, r, n, prep
            ),
            curvature.is_certified,
        ),
        "TR-Fast": (
            lambda pool, g, n: _prepare_pool_user(fast_tr_control.prepare_raw, pool, g, n),
            lambda pool, g, r, n, prep=None: _first_user_rule(
                fast_tr_control.prepare_raw, fast_tr_control.is_certified, pool, g, r, n, prep
            ),
            fast_tr_control.is_certified,
        ),
        "TR-Shared": (
            shared_tr.prepare_pool_shared,
            shared_tr.first_certificate_shared,
            fast_tr_control.is_certified,
        ),
        "TR-Block": (
            lambda pool, g, n: block_tr.prepare_pool_block(pool, g, n, n_cells=n_cells),
            lambda pool, g, r, n, prep=None: block_tr.first_certificate_block(
                pool, g, r, n, prepared=prep, n_cells=n_cells
            ),
            fast_tr_control.is_certified,
        ),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cohort_suite(cohort_name, seeds, pools, gates, noise, repeats, rng, n_cells=2):
    runners = build_runners(n_cells=n_cells)
    names = tuple(runners.keys())
    modes = ("cold", "warm")
    tasks = [(m, mode) for mode in modes for m in names]

    timings = []
    warm_builds = []
    candidate_rows = []
    user_gate_checks = 0
    cand_gate_checks = 0
    pool_return_checks = 0
    fallback_count = 0

    for seed, pool in zip(seeds, pools, strict=True):
        for gamma, rho in gates:
            prepared = {}
            for idx in rng.permutation(len(names)):
                mname = names[idx]
                t0 = perf_counter_ns()
                prepared[mname] = runners[mname][0](pool, gamma, noise)
                dt_ms = (perf_counter_ns() - t0) / 1e6
                warm_builds.append(dict(
                    cohort=cohort_name, seed=seed, gamma=gamma, rho=rho,
                    method=mname, build_ms=dt_ms,
                ))

            # Audit per-user and per-candidate decisions outside timed loop
            expected_first = {}
            cand_masks = {mname: [] for mname in names}
            for cid, users in enumerate(pool):
                u_decs = {}
                for mname in names:
                    check_fn = runners[mname][2]
                    decs = [bool(check_fn(prepared[mname][cid][uid], rho)) for uid in range(len(users))]
                    u_decs[mname] = decs
                    cand_masks[mname].append(all(decs))
                    if mname in ("CM1", "CM2"):
                        fallback_count += sum(1 for ctx in prepared[mname][cid] if ctx.fallback is not None)
                # Verify exact agreement across TR-Fast, TR-Shared, and TR-Block!
                if not (u_decs["TR-Fast"] == u_decs["TR-Shared"] == u_decs["TR-Block"]):
                    raise AssertionError(("TR variant user mismatch", cohort_name, seed, gamma, rho, cid, u_decs))
                user_gate_checks += len(users)
                cand_gate_checks += 1
                row = dict(cohort=cohort_name, seed=seed, gamma=gamma, rho=rho, candidate=cid)
                for mname in names:
                    row[mname] = int(cand_masks[mname][-1])
                if (row["CM1"] or row["CM2"]) and not row["TR-Fast"]:
                    raise AssertionError(("Unsafe acceptance outside TR-Fast", row))
                candidate_rows.append(row)

            for mname in names:
                expected_first[mname] = next((cid for cid, ok in enumerate(cand_masks[mname]) if ok), None)
            if not (expected_first["TR-Fast"] == expected_first["TR-Shared"] == expected_first["TR-Block"]):
                raise AssertionError(("TR variant first-return mismatch", cohort_name, seed, gamma, rho, expected_first))
            pool_return_checks += 1

            # Timed repetitions (-1 is untimed warmup)
            for rep in range(-1, repeats):
                for order, tidx in enumerate(rng.permutation(len(tasks))):
                    mname, mode = tasks[tidx]
                    first_fn = runners[mname][1]
                    cached = prepared[mname] if mode == "warm" else None
                    t0 = perf_counter_ns()
                    sel = first_fn(pool, gamma, rho, noise, cached)
                    dt_ms = (perf_counter_ns() - t0) / 1e6
                    if sel != expected_first[mname]:
                        raise AssertionError(("Timed selection mismatch", cohort_name, seed, gamma, rho, mname, mode, sel, expected_first[mname]))
                    if rep >= 0:
                        timings.append(dict(
                            cohort=cohort_name, seed=seed, gamma=gamma, rho=rho,
                            method=mname, mode=mode, repeat=rep, order=order,
                            decision_ms=dt_ms,
                            selected="" if sel is None else sel,
                        ))
    checks = dict(
        user_gate_checks=user_gate_checks,
        candidate_gate_checks=cand_gate_checks,
        pool_first_returns=pool_return_checks,
        online_fallback_triggers=fallback_count,
    )
    return timings, warm_builds, candidate_rows, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    started_at = datetime.now(timezone.utc).isoformat()

    protocol = json.loads((HERE / "shared_qr_protocol.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs/eittee_v611_protocol.json").read_text(encoding="utf-8"))
    net, noise = cfg["base_network"], cfg["noise_power"]
    repeats = int(protocol["repeats"])
    rng = np.random.default_rng(int(protocol["order_seed"]))

    all_timings, all_builds, all_cands = [], [], []
    agreement_checks = {}

    with threadpool_limits(limits=1):
        libraries = [{key: lib[key] for key in ("user_api", "internal_api", "num_threads", "version")}
                     for lib in threadpool_info()]
        for cohort_name, bounds in protocol["cohorts"].items():
            seeds = list(range(bounds[0], bounds[1] + 1))
            print(f"Running two-cell cohort: {cohort_name} ({seeds[0]}..{seeds[-1]})", flush=True)
            pools = [[c["users"] for c in generator.candidates(s, net, cfg)] for s in seeds]
            t_rows, b_rows, c_rows, chk = run_cohort_suite(
                cohort_name, seeds, pools, [tuple(g) for g in protocol["gates"]],
                noise, repeats, rng, n_cells=int(net["L"]),
            )
            all_timings.extend(t_rows)
            all_builds.extend(b_rows)
            all_cands.extend(c_rows)
            agreement_checks[cohort_name] = chk
            print(f"  Completed {cohort_name}: {chk}", flush=True)

        scale_timings, scale_builds, scale_cands = [], [], []
        for sname, snet in protocol["scaled_cohorts"].items():
            s_bounds = snet["seeds"]
            seeds = list(range(s_bounds[0], s_bounds[1] + 1))
            net_dict = {k: int(snet[k]) for k in ("L", "M", "K", "N", "P")}
            print(f"Running scaled cohort: {sname} ({seeds[0]}..{seeds[-1]})", flush=True)
            pools = [run_scale.generate_pool(s, net_dict, cfg, generator.cn) for s in seeds]
            t_rows, b_rows, c_rows, chk = run_cohort_suite(
                sname, seeds, pools, [tuple(g) for g in protocol["scale_gates"]],
                noise, repeats, rng, n_cells=net_dict["L"],
            )
            scale_timings.extend(t_rows)
            scale_builds.extend(b_rows)
            scale_cands.extend(c_rows)
            agreement_checks[sname] = chk
            print(f"  Completed {sname}: {chk}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "raw_timing.csv", all_timings)
    write_csv(args.out / "warm_setup_timing.csv", all_builds)
    write_csv(args.out / "candidate_audit.csv", all_cands)
    write_csv(args.out / "scale_raw_timing.csv", scale_timings)
    write_csv(args.out / "scale_warm_setup_timing.csv", scale_builds)
    write_csv(args.out / "scale_candidate_audit.csv", scale_cands)
    dependencies = (
        *[Path(module.__file__).resolve() for module in (
            block_tr, curvature, generator, fast_tr_control, one_moment, run_scale, shared_tr,
            curvature.cert, curvature.witness_audit,
        )],
        ROOT / "summary_clients.py", ROOT / "configs/eittee_v611_protocol.json",
        HERE / "shared_qr_protocol.json", Path(__file__).resolve(),
    )
    meta = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        processor=platform.processor(),
        threadpools=libraries,
        started_at_utc=started_at,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
                       for p in dependencies},
        agreement_checks=agreement_checks,
    )
    (args.out / "run_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Wrote all raw timing and audit files to", args.out)


if __name__ == "__main__":
    main()
