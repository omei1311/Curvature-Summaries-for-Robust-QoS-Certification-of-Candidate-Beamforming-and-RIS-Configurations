"""Audit static certification on the fixed 100-seed archived cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in (
    "results_v622_fair_runtime", "results_v620_corrected", "."
)]
import certification_v611 as cert
import curvature
import eittee_experiments as ee
import fair_rules
from summary_clients import tau_summary

BASELINES = ("SQ_dir", "GK_dir")
METHODS = (*BASELINES, "moment2", "SQ_dir+moment2", "GK_dir+moment2")
GATES = (0.15, 0.30)
GATE_SUFFIXES = ("015", "030")
CONFIG = ROOT / "configs/eittee_v611_protocol.json"
ARCHIVE = ROOT / "tmp/second_reviewer_revision_20261112/holdout/user_grid_endpoints.csv"
ARCHIVE_IN_BUNDLE = ROOT / "results_direction_archived/user_grid_endpoints.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("holdout"))
    default_archive = ARCHIVE if ARCHIVE.is_file() else ARCHIVE_IN_BUNDLE
    parser.add_argument("--archive", type=Path, default=default_archive)
    parser.add_argument("--seed-count", type=int, default=100)
    parser.add_argument("--dense-profile-seeds", type=int, nargs="*", default=(8201, 8300))
    parser.add_argument("--rational-witness", action="store_true",
                        help="Verify every accepted gate and grid-endpoint witness using exact rationals.")
    args = parser.parse_args()
    if not 1 <= args.seed_count <= 100:
        parser.error("--seed-count must lie between 1 and 100")
    return args


def read_archived_endpoints(path, seeds):
    if not path.is_file():
        raise FileNotFoundError(f"Frozen user endpoint archive missing: {path}. See --archive.")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        records = csv.DictReader(handle)
        return {
            (int(r["seed"]), float(r["gamma"]), int(r["candidate"]), int(r["user"])):
            tuple(int(r[m]) for m in BASELINES)
            for r in records if int(r["seed"]) in seeds
        }


def reference_at_gate(cache, threshold_scalars, H, gamma, noise, rho):
    r = rho * H
    threshold = tau_summary(*threshold_scalars, gamma, noise, r)
    bracket = cert.tr_decide(cache, r, threshold, rel_tol=1e-12, reject_tau=0.0)
    if not bracket["valid"]:
        raise ArithmeticError(("Invalid reference value bracket", bracket))
    lo, hi = bracket["lower"], bracket["upper"]
    if lo > threshold:
        return "certified", lo, hi
    if hi < 0:
        return "violation", lo, hi
    return "unresolved", lo, hi


def combine_reference_status(statuses):
    if all(status == "certified" for status in statuses):
        return "certified"
    if any(status == "violation" for status in statuses):
        return "violation"
    return "unresolved"


def verify_rational_witnesses(key, b, h, C, moment, lookup, writer, witness_audit):
    seed, gamma, ci, ui = key
    context = witness_audit.prepare_witness(b, h, C, gamma, moment.noise, moment.shift)
    rows = []
    for rho, roles in lookup.items():
        fast_margin, shift = curvature.witness(moment, rho)
        result = witness_audit.verify_witness(context, rho, shift)
        row = dict(seed=seed, gamma=gamma, candidate=ci, user=ui, rho=rho,
                   uses="|".join(roles), guarded_float_margin=fast_margin,
                   proposed_dual_parameter=shift, **result)
        writer.writerow(row)
        rows.append(row)
    return rows


def run(seeds, dense_profile_seeds, archive, cfg, writer_user, writer_cand, writer_witness=None):
    if writer_witness is not None:
        import witness_audit

    noise = cfg["noise_power"]
    gammas = cfg["confirmation"]["gammas"]
    grid = fair_rules.GRID
    gate_indices = tuple(int(round(rho / cfg["confirmation"]["rho_step"])) for rho in GATES)
    expected = read_archived_endpoints(archive, seeds)
    n_candidates = cfg["base_network"]["P"]
    n_users = cfg["base_network"]["L"] * cfg["base_network"]["K"]
    if len(expected) != len(seeds) * len(gammas) * n_candidates * n_users:
        raise AssertionError(("Incomplete frozen archive", len(expected)))
    user_checks = Counter()
    user_gate_results = Counter()
    cand_reference_counts = Counter()
    gate_challenges = []
    seed_records = []
    witness_count = Counter()
    witness_discrepancies = []
    min_witness_slack = float("inf")
    for seed in seeds:
        candidates = ee.candidates(seed, cfg["base_network"], cfg)
        if len(candidates) != n_candidates:
            raise AssertionError("Unexpected candidate count")
        for gamma in gammas:
            by_method = {method: [] for method in METHODS}
            ref_candidate = {gate: [] for gate in GATE_SUFFIXES}
            for ci, cand in enumerate(candidates):
                user_results = []
                if len(cand["users"]) != n_users:
                    raise AssertionError("Unexpected user count")
                geometry_refs = {gate: [] for gate in GATE_SUFFIXES}
                for ui, (b, h, C) in enumerate(cand["users"]):
                    key = (seed, gamma, ci, ui)
                    ctx = fair_rules.ctx_summary_raw(b, h, C, gamma, noise)
                    baseline = tuple(fair_rules.grid_endpoint(ctx, method) for method in BASELINES)
                    if baseline != expected[key]:
                        raise AssertionError(("Frozen SQ/GK endpoint mismatch", key, baseline, expected[key]))
                    user_checks["frozen_baseline_endpoints"] += len(BASELINES)
                    moment = curvature.ctx_raw(b, h, C, gamma, noise)
                    moment_idx = curvature.grid_endpoint(moment)
                    # Direct checks verify the endpoints actually surround the same contiguous
                    # prefix that a fixed-radius user of the provider will observe.
                    checkpoints = {0, *gate_indices}
                    if moment_idx >= 0:
                        checkpoints.add(moment_idx)
                    if moment_idx < len(grid) - 1:
                        checkpoints.add(moment_idx + 1)
                    if seed in dense_profile_seeds:
                        checkpoints = set(range(len(grid)))
                        user_checks["dense_profiles"] += 1
                    for k in sorted(checkpoints):
                        actual = curvature.is_certified(moment, float(grid[k]))
                        if actual != (k <= moment_idx):
                            raise AssertionError(("Moment prefix mismatch", key, k, moment_idx, actual))
                        user_checks["direct_grid_decisions"] += 1
                    indices = (*baseline, moment_idx, max(baseline[0], moment_idx), max(baseline[1], moment_idx))
                    user_results.append(indices)
                    cache = cert.build_lowrank_cache(b, h, C, gamma, noise)
                    threshold_scalars = (ctx["p"], ctx["a"], ctx["I0"], ctx["beta0"])
                    user_row = dict(seed=seed, gamma=gamma, candidate=ci, user=ui,
                                    **dict(zip(METHODS, indices, strict=True)))
                    witness_radii = {}
                    for suffix, rho, k in zip(GATE_SUFFIXES, GATES, gate_indices, strict=True):
                        status, lo, hi = reference_at_gate(cache, threshold_scalars, ctx["H"], gamma,
                                                           noise, rho)
                        geometry_refs[suffix].append(status)
                        user_gate_results[gamma, suffix, status] += 1
                        user_row.update({f"TR_status_{suffix}": status, f"TR_lower_{suffix}": lo,
                                         f"TR_upper_{suffix}": hi})
                        if k <= moment_idx:
                            witness_radii[rho] = [f"gate_{suffix}"]
                            if status != "certified":
                                gate_challenges.append(dict(seed=seed, gamma=gamma, candidate=ci,
                                                            user=ui, rho=rho, kind="fixed_gate",
                                                            TR_status=status, TR_lower=lo, TR_upper=hi))
                    endpoint_ref = "not_applicable"
                    if moment_idx >= 0:
                        rho = float(grid[moment_idx])
                        witness_radii.setdefault(rho, []).append("endpoint")
                        endpoint_ref, lo, hi = reference_at_gate(cache, threshold_scalars, ctx["H"],
                                                                gamma, noise, rho)
                        user_checks[f"moment_endpoint_TR_{endpoint_ref}"] += 1
                        if endpoint_ref != "certified":
                            gate_challenges.append(dict(seed=seed, gamma=gamma, candidate=ci,
                                                        user=ui, rho=rho, kind="endpoint",
                                                        TR_status=endpoint_ref, TR_lower=lo, TR_upper=hi))
                    if writer_witness is not None and witness_radii:
                        rows = verify_rational_witnesses(key, b, h, C, moment, witness_radii,
                                                         writer_witness, witness_audit)
                        witness_count["unique_witnesses"] += len(rows)
                        for row in rows:
                            witness_count.update(row["uses"].split("|"))
                            if row["verified"]:
                                witness_count["verified"] += 1
                                min_witness_slack = min(min_witness_slack, row["slack"])
                            else:
                                witness_discrepancies.append(row)
                    user_row["TR_status_moment_endpoint"] = endpoint_ref
                    writer_user.writerow(user_row)
                indices = tuple(map(min, zip(*user_results, strict=True)))
                reference_row = {}
                for suffix, statuses in geometry_refs.items():
                    status = combine_reference_status(statuses)
                    cand_reference_counts[gamma, suffix, status] += 1
                    ref_candidate[suffix].append(status)
                    reference_row[f"TR_status_{suffix}"] = status
                for method, idx in zip(METHODS, indices, strict=True):
                    by_method[method].append(idx)
                writer_cand.writerow(dict(seed=seed, gamma=gamma, candidate=ci,
                                          **dict(zip(METHODS, indices, strict=True)), **reference_row))
            for method, indices in by_method.items():
                best = max(indices)
                selected = indices.index(best) if best >= 0 else -1
                seed_records.append(dict(seed=seed, gamma=gamma, method=method, selected=selected,
                                         best_index=best, best_rho=max(0.0, float(grid[max(0, best)])),
                                         **{f"candidates_{gate}": sum(idx >= k for idx in indices)
                                            for gate, k in zip(GATE_SUFFIXES, gate_indices, strict=True)}))
            seed_records.append(dict(seed=seed, gamma=gamma, method="TR", selected="",
                                     best_index="", best_rho="",
                                     **{f"candidates_{gate}": statuses.count("certified")
                                        for gate, statuses in ref_candidate.items()}))
        if (seed - seeds.start + 1) % 10 == 0 or seed == seeds.stop - 1:
            print(f"{seed - seeds.start + 1}/{len(seeds)} archived seeds audited", flush=True)
    rational_audit = None
    if writer_witness is not None:
        rational_audit = dict(counts=dict(witness_count), minimum_verified_slack=(
            min_witness_slack if witness_count["verified"] else None),
            unverified=witness_discrepancies)
    return seed_records, user_checks, user_gate_results, cand_reference_counts, gate_challenges, rational_audit


def summarize(seed_records, gammas, seed_count, stats):
    samples = np.random.default_rng(stats["bootstrap_seed"]).integers(
        seed_count, size=(stats["bootstrap_replicates"], seed_count)
    )
    out = {}
    for gamma in gammas:
        rows = {method: [r for r in seed_records if r["gamma"] == gamma and r["method"] == method]
                for method in (*METHODS, "TR")}
        result = {}
        for method, values in rows.items():
            result[method] = {f"gate_{suffix}": {
                "certified_candidates": sum(row[f"candidates_{suffix}"] for row in values),
                "certified_pools": sum(row[f"candidates_{suffix}"] > 0 for row in values),
            } for suffix in GATE_SUFFIXES}
            if method != "TR":
                result[method]["mean_best_rho"] = float(np.mean([row["best_rho"] for row in values]))
                result[method]["pools_with_grid_certificate"] = sum(row["selected"] >= 0 for row in values)
        base = np.asarray([row["best_rho"] for row in rows["GK_dir"]])
        contrasts = {}
        for method in ("moment2", "SQ_dir+moment2", "GK_dir+moment2"):
            delta = np.asarray([row["best_rho"] for row in rows[method]]) - base
            contrasts[f"{method}_minus_GK_dir"] = {
                "mean": float(delta.mean()),
                "ci95": np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist(),
                "improved": int(np.sum(delta > 0)), "tied": int(np.sum(delta == 0)),
                "decreased": int(np.sum(delta < 0)),
            }
        paired_pool_availability = {}
        for suffix in GATE_SUFFIXES:
            key = f"candidates_{suffix}"
            base_pass = np.asarray([row[key] > 0 for row in rows["GK_dir"]], dtype=int)
            moment_pass = np.asarray([row[key] > 0 for row in rows["moment2"]], dtype=int)
            delta = moment_pass - base_pass
            paired_pool_availability[f"gate_{suffix}"] = {
                "moment_improvement": int(np.sum(delta == 1)),
                "moment_loss": int(np.sum(delta == -1)),
                "net_improvement_fraction": float(delta.mean()),
                "ci95": np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist(),
            }
        out[f"{gamma:g}"] = dict(methods=result, paired_endpoints=contrasts,
                                moment2_minus_GK_dir_pool_availability=paired_pool_availability)
    return out


def status_records(counts, gammas):
    return {
        f"{gamma:g}": {f"gate_{gate}": {status: counts[gamma, gate, status]
                                      for status in ("certified", "violation", "unresolved")}
                      for gate in GATE_SUFFIXES}
        for gamma in gammas
    }


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = ("user_audit.csv", "candidate_endpoints.csv", "seed_summary.csv", "summary.json",
             "rational_witnesses.csv")
    for name in names:
        if (args.out / name).exists():
            raise FileExistsError(f"Choose a new output directory, {args.out / name} already exists")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    seeds = range(8201, 8201 + args.seed_count)
    gammas = cfg["confirmation"]["gammas"]
    assert np.array_equal(fair_rules.GRID, np.linspace(0, 1, 201))
    assert set(seeds).isdisjoint(cfg["seeds"])
    t0 = time.perf_counter()
    with threadpool_limits(limits=1, user_api="blas"), (
        (args.out / names[0]).open("x", newline="", encoding="utf-8")
    ) as handle_user, (args.out / names[1]).open("x", newline="", encoding="utf-8") as handle_cand:
        writer_user = csv.DictWriter(handle_user, [
            "seed", "gamma", "candidate", "user", *METHODS,
            *(f"TR_{value}_{gate}" for gate in GATE_SUFFIXES for value in ("status", "lower", "upper")),
            "TR_status_moment_endpoint",
        ])
        writer_cand = csv.DictWriter(handle_cand, [
            "seed", "gamma", "candidate", *METHODS, *(f"TR_status_{gate}" for gate in GATE_SUFFIXES),
        ])
        writer_user.writeheader()
        writer_cand.writeheader()
        audit_args = seeds, set(args.dense_profile_seeds), args.archive, cfg, writer_user, writer_cand
        if args.rational_witness:
            with (args.out / names[4]).open("x", newline="", encoding="utf-8") as handle_witness:
                writer_witness = csv.DictWriter(handle_witness, [
                    "seed", "gamma", "candidate", "user", "rho", "uses", "guarded_float_margin",
                    "proposed_dual_parameter", "verified", "lower_bound", "tau_upper", "slack",
                ])
                writer_witness.writeheader()
                results = run(*audit_args, writer_witness=writer_witness)
        else:
            results = run(*audit_args)
    rows, checks, user_status, candidate_status, challenges, rational_audit = results
    with (args.out / names[2]).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(seeds=[seeds.start, seeds.stop - 1], seed_count=len(seeds),
                   config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                   endpoint_archive_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                   dense_profile_seeds=sorted(set(args.dense_profile_seeds).intersection(seeds)),
                   user_checks=dict(checks), gates=GATES,
                   TR_note=("Independent full-geometry low-rank trust-region reference with guarded "
                            "float64; unresolved is not treated as a violation."),
                   TR_user_gate_status=status_records(user_status, gammas),
                   TR_candidate_gate_status=status_records(candidate_status, gammas),
                   moment_acceptances_not_reference_certified=challenges,
                   rational_witness_audit=rational_audit,
                   outcomes_by_target=summarize(rows, gammas, len(seeds), cfg["statistics"]),
                   seconds=round(time.perf_counter() - t0, 2))
    (args.out / names[3]).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    violations = sum(row["TR_status"] == "violation" for row in challenges)
    print(f"{len(seeds)} seeds complete. {len(challenges)} uncertified moment/reference cases, "
          f"including {violations} with negative reference upper bounds.")
    if rational_audit is not None:
        print(f"Exact rational verification: {rational_audit['counts'].get('verified', 0)} of "
              f"{rational_audit['counts'].get('unique_witnesses', 0)} verified.")
    if violations or (rational_audit and rational_audit["unverified"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
