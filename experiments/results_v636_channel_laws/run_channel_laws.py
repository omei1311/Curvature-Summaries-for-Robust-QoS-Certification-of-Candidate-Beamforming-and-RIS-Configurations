"""Channel-law sensitivity evaluation for curvature-summary and spectral rules.

Evaluates SQ-D, GK-D, CM1, CM2, and TR-Fast on the 20 independent channel seeds
(6101--6120, 12 candidates per seed, 4 users per candidate) across the three
channel laws of Section S10.4 (Balanced Rayleigh, Cross 0.9, Correlated Rician)
and targets gamma in {0.5, 1.0, 2.0} on the 0:0.005:1 relative-radius grid.

Checks performed:
1. Fresh evaluation of the original V6.9 L_quad and GK grid profiles and
   continuous reference brackets on every seed, condition, candidate, and target.
2. Unaccelerated TR boundary verification for all 8640 user-level TR-Fast grid
   endpoints and fixed gates rho in {0.15, 0.30}.
3. Exact rational arithmetic audit (Python Fraction) for every positive CM1
   and CM2 accepted user endpoint and gate (0.15, 0.30).
4. Spectral-shift optimality diagnostic checking whether the unrestricted
   trust-region dual optimizer satisfies mu* >= ell_0 across all user instances.
5. Paired 4000-resample seed-cluster bootstrap intervals (seed 2026102669).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import math
import platform
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
GRID = np.linspace(0.0, 1.0, 201)
STEP = 0.005
GATES = {"015": 30, "030": 60}
METHODS = ("L_quad", "GK", "SQ_dir", "GK_dir", "CM1", "CM2", "EXACT_TR_FAST")
SOURCES = (
    "results_v69/engineering/config.json",
    "engineering_v69.py",
    "engineering_v68.py",
    "v65_clients.py",
    "experiments_c.py",
    "core.py",
    "certification_v611.py",
    "summary_clients.py",
    "h_certificate.py",
    "results_v620_corrected/directional_bound_v2.py",
    "results_v622_fair_runtime/fair_rules.py",
    "results_v631_curvature_moments/curvature.py",
    "results_v631_curvature_moments/fast_tr_control.py",
    "results_v631_curvature_moments/witness_audit.py",
    "results_v635_one_moment/one_moment.py",
)


def resolve_archive_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    parent = HERE.parent
    if (parent / "results_v631_curvature_moments").is_dir() and (parent / "results_v69").is_dir():
        return parent
    extracted = parent / "tmp/curvature_guard_review_20261124/provenance/extracted/QoS_Certification_Reproducibility"
    if extracted.is_dir():
        return extracted.resolve()
    raise FileNotFoundError("Pass --archive-root pointing to the extracted reproducibility root.")


def load_modules(archive_root: Path):
    for rel in (
        "",
        "results_v635_one_moment",
        "results_v631_curvature_moments",
        "results_v622_fair_runtime",
        "results_v620_corrected",
    ):
        target = str(archive_root / rel) if rel else str(archive_root)
        if target not in sys.path:
            sys.path.insert(0, target)
    import certification_v611 as cert
    import curvature
    import engineering_v69 as v69
    import fair_rules as checked
    import fast_tr_control
    import one_moment
    from summary_clients import lquad_client, tau_summary
    import witness_audit
    return cert, curvature, v69, checked, fast_tr_control, one_moment, lquad_client, tau_summary, witness_audit


def grid_bisect(accept_fn) -> int:
    if not accept_fn(0.0):
        return -1
    lo, hi = 0, len(GRID) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if accept_fn(float(GRID[mid])):
            lo = mid
        else:
            hi = mid - 1
    return lo


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(archive_root: Path, out_dir: Path, condition_name: str | None = None) -> dict:
    cert, curvature, v69, checked, fast_tr_control, one_moment, _, tau_summary, witness_audit = load_modules(archive_root)
    cfg = json.loads((archive_root / "results_v69/engineering/config.json").read_text(encoding="utf-8"))

    noise = float(cfg["noise_power"])
    seeds = [int(s) for s in cfg["seeds"]]
    gammas = [float(g) for g in cfg["gammas"]]
    conditions = [c for c in cfg["conditions"] if condition_name is None or c["name"] == condition_name]
    if not conditions:
        raise ValueError(f"Unknown channel condition {condition_name!r}")

    source_hashes = {rel: sha256((archive_root / rel).read_bytes()).hexdigest() for rel in SOURCES}
    source_hashes["results_v636_channel_laws/run_channel_laws.py"] = sha256(Path(__file__).read_bytes()).hexdigest()

    checks = Counter()
    min_slack_cm1 = math.inf
    min_slack_cm2 = math.inf
    user_rows = []
    candidate_rows = []
    seed_rows = []
    witness_rows = []

    def exact_tr_accepts(cache, six_min, H, gamma, rho):
        p, a, I0, beta0 = six_min
        r = rho * H
        tau = tau_summary(p, a, I0, beta0, gamma, noise, r)
        return cert.tr_decide(cache, r, tau, rel_tol=1e-12, reject_tau=0.0)["decision"] == "accepted"

    for cond in conditions:
        cname = cond["name"]
        clabel = cond["label"]
        for seed in seeds:
            cands = v69.candidates_for(cond, seed, cfg)
            assert len(cands) == 12
            for gamma in gammas:
                cand_endpoints = {m: [] for m in METHODS}
                exact_brackets = []
                for cand in cands:
                    cid = int(cand["candidate_index"])
                    u_eps = {m: [] for m in METHODS}
                    user_brackets = []
                    for uid, (b, h, C) in enumerate(cand["users"]):
                        assert h.size == 2 * cfg["network"]["antennas_per_station"]
                        ctx_sum = checked.ctx_summary_raw(b, h, C, gamma, noise)
                        checked._ensure_ldir_sep(ctx_sum)
                        checked._ensure_ldir_joint(ctx_sum)
                        ctx_cm1 = one_moment.prepare_raw(b, h, C, gamma, noise)
                        ctx_cm2 = curvature.ctx_raw(b, h, C, gamma, noise)
                        ctx_trf = fast_tr_control.prepare_raw(b, h, C, gamma, noise)

                        # Preserve the original guarded grid and suffix closure for the old GK comparison.
                        _, closed, _, taus = v69.interval_profiles(
                            ctx_sum["six"], ctx_sum["H"], ctx_sum["kappa"], gamma, noise, GRID, cfg["theta_cells"]
                        )
                        lq_ids = np.flatnonzero(closed["L_quad"] > taus)
                        gk_ids = np.flatnonzero(closed["Q_GK"] > taus)
                        ep_lq = int(lq_ids[-1]) if lq_ids.size else -1
                        ep_gk = int(gk_ids[-1]) if gk_ids.size else -1
                        ep_sqd = grid_bisect(lambda rho: checked.is_certified(ctx_sum, "SQ_dir", rho))
                        ep_gkd = grid_bisect(lambda rho: checked.is_certified(ctx_sum, "GK_dir", rho))
                        ep_cm1 = curvature.grid_endpoint(ctx_cm1)
                        ep_cm2 = curvature.grid_endpoint(ctx_cm2)
                        ep_trf = grid_bisect(lambda rho: fast_tr_control.is_certified(ctx_trf, rho))

                        # Verify ordering safety on every user instance
                        assert ep_lq <= ep_sqd <= ep_gkd <= ep_trf, (cname, seed, cid, uid, gamma, ep_lq, ep_sqd, ep_gkd, ep_trf)
                        assert ep_lq <= ep_gk <= ep_gkd, (cname, seed, cid, uid, gamma, ep_lq, ep_gk, ep_gkd)
                        assert ep_lq <= ep_cm1 <= ep_cm2 <= ep_trf, (cname, seed, cid, uid, gamma, ep_lq, ep_cm1, ep_cm2, ep_trf)
                        checks["user_ordering_checks"] += 1

                        # Verify TR-Fast endpoint boundary and gates against unaccelerated TR
                        six_min = (ctx_trf.p, ctx_trf.a, ctx_trf.I0, ctx_trf.beta0)
                        bracket = v69.exact_radius(ctx_trf.cache, ctx_sum["six"], ctx_trf.H, gamma, noise, cfg)
                        if bracket["status"] == "bracketed":
                            width = bracket["upper"] - bracket["lower"]
                            assert width <= cfg["exact_rho_bracket_tolerance"] * 1.001
                            assert bracket["lower_margin"] > 0 and bracket["upper_margin"] < 0
                        else:
                            assert bracket["status"] == "nominal_infeasible"
                        user_brackets.append((bracket["lower"], bracket["upper"]))
                        checks["fresh_continuous_reference_brackets"] += 1
                        if ep_trf >= 0:
                            assert exact_tr_accepts(ctx_trf.cache, six_min, ctx_trf.H, gamma, ep_trf * STEP)
                            checks["tr_fast_boundary_checks"] += 1
                        if ep_trf < len(GRID) - 1:
                            assert not exact_tr_accepts(ctx_trf.cache, six_min, ctx_trf.H, gamma, (ep_trf + 1) * STEP)
                            checks["tr_fast_boundary_checks"] += 1
                        for gname, gidx in GATES.items():
                            grho = gidx * STEP
                            tr_ok = exact_tr_accepts(ctx_trf.cache, six_min, ctx_trf.H, gamma, grho)
                            assert fast_tr_control.is_certified(ctx_trf, grho) == tr_ok
                            assert curvature.is_certified(ctx_cm1, grho) == (ep_cm1 >= gidx)
                            assert curvature.is_certified(ctx_cm2, grho) == (ep_cm2 >= gidx)
                            checks["user_gate_consistency_checks"] += 1

                        # Shift optimality check at primary gate per gamma and at positive TR-Fast endpoint
                        lam = np.asarray(ctx_trf.cache["lam"], float)
                        weights = np.asarray(ctx_trf.cache["w"], float)
                        act = weights > 0.0
                        gate_for_gamma = 0.30 if gamma == 0.5 else (0.15 if gamma == 1.0 else 0.06)
                        r_gate = gate_for_gamma * ctx_cm2.H
                        den = lam[act] + ctx_cm2.shift
                        norm2_at_shift = float(np.sum(weights[act] / den**2)) if np.all(den > 0) else math.inf
                        below_at_gate = norm2_at_shift < r_gate * r_gate
                        checks["shift_gate_instances"] += 1
                        if below_at_gate:
                            checks["shift_gate_below_count"] += 1
                        if ep_trf > 0:
                            r_ep = (ep_trf * STEP) * ctx_cm2.H
                            checks["shift_positive_endpoint_instances"] += 1
                            if norm2_at_shift < r_ep * r_ep:
                                checks["shift_positive_endpoint_below_count"] += 1

                        # Rational witness audit for CM1 and CM2 at accepted endpoint and accepted gates
                        for rule_name, ctx_rule, ep_rule, is_secant in (
                            ("CM1", ctx_cm1, ep_cm1, True),
                            ("CM2", ctx_cm2, ep_cm2, False),
                        ):
                            points_to_check = {}
                            if ep_rule >= 0:
                                points_to_check[ep_rule] = ["endpoint"]
                            for gname, gidx in GATES.items():
                                if ep_rule >= gidx:
                                    points_to_check.setdefault(gidx, []).append(f"gate_{gname}")
                            if not points_to_check:
                                continue
                            wctx = witness_audit.prepare_witness(b, h, C, gamma, noise, ctx_rule.shift)
                            for idx_pt, tags in sorted(points_to_check.items()):
                                rho_pt = float(GRID[idx_pt])
                                fmargin, s_dual = curvature.witness(ctx_rule, rho_pt)
                                assert fmargin > 0.0
                                res = (
                                    one_moment.audit_secant(wctx, rho_pt, s_dual)
                                    if is_secant
                                    else witness_audit.verify_witness(wctx, rho_pt, s_dual)
                                )
                                assert res["verified"] and res["slack"] > 0.0, (cname, seed, cid, uid, gamma, rule_name, rho_pt, res)
                                if is_secant:
                                    checks["rational_witnesses_cm1"] += 1
                                    min_slack_cm1 = min(min_slack_cm1, res["slack"])
                                else:
                                    checks["rational_witnesses_cm2"] += 1
                                    min_slack_cm2 = min(min_slack_cm2, res["slack"])
                                witness_rows.append(dict(
                                    condition=cname, seed=seed, gamma=gamma, candidate=cid, user=uid,
                                    method=rule_name, rho=rho_pt, uses="+".join(tags),
                                    guarded_float_margin=fmargin, proposed_dual_parameter=s_dual,
                                    verified=res["verified"], lower_bound=res["lower_bound"],
                                    tau_upper=res["tau_upper"], slack=res["slack"],
                                ))

                        u_eps["L_quad"].append(ep_lq)
                        u_eps["GK"].append(ep_gk)
                        u_eps["SQ_dir"].append(ep_sqd)
                        u_eps["GK_dir"].append(ep_gkd)
                        u_eps["CM1"].append(ep_cm1)
                        u_eps["CM2"].append(ep_cm2)
                        u_eps["EXACT_TR_FAST"].append(ep_trf)
                        user_rows.append(dict(
                            condition=cname, seed=seed, gamma=gamma, candidate=cid, user=uid,
                            L_quad=ep_lq, GK=ep_gk, SQ_dir=ep_sqd, GK_dir=ep_gkd,
                            CM1=ep_cm1, CM2=ep_cm2, EXACT_TR_FAST=ep_trf,
                            shift_below_at_gate=below_at_gate,
                        ))

                    c_ep = {m: min(vals) for m, vals in u_eps.items()}
                    exact_lo = min(pair[0] for pair in user_brackets)
                    exact_hi = min(pair[1] for pair in user_brackets)
                    exact_brackets.append((exact_lo, exact_hi))

                    for m in METHODS:
                        cand_endpoints[m].append(c_ep[m])
                    candidate_rows.append(dict(
                        condition=cname, seed=seed, gamma=gamma, candidate=cid,
                        **{m: c_ep[m] for m in METHODS},
                        exact_rho_lower=exact_lo, exact_rho_upper=exact_hi,
                    ))

                oracle_lo = max(pair[0] for pair in exact_brackets)
                oracle_hi = max(pair[1] for pair in exact_brackets)
                for m in METHODS:
                    best_idx = max(cand_endpoints[m])
                    best_rho = max(0, best_idx) * STEP
                    selected = next((i for i, v in enumerate(cand_endpoints[m]) if v == best_idx), -1) if best_idx >= 0 else -1
                    seed_rows.append(dict(
                        condition=cname, condition_label=clabel, seed=seed, gamma=gamma, method=m,
                        selected=selected, best_index=best_idx, best_rho=best_rho,
                        candidates_015=sum(v >= 30 for v in cand_endpoints[m]),
                        candidates_030=sum(v >= 60 for v in cand_endpoints[m]),
                        oracle_exact_lower=oracle_lo, oracle_exact_upper=oracle_hi,
                    ))
            print(f"{cname}: completed seed {seed}", flush=True)

    # Paired bootstrap summary matching V6.9 seed=2026102669, 4000 resamples
    b_seed = int(cfg["statistics"]["bootstrap_seed"])
    b_reps = int(cfg["statistics"]["bootstrap_replicates"])
    sampled = np.random.default_rng(b_seed).integers(0, len(seeds), size=(b_reps, len(seeds)))

    summary_conditions = {}
    table_rows = []
    for cond in conditions:
        cname = cond["name"]
        clabel = cond["label"]
        summary_conditions[cname] = {"label": clabel, "targets": {}}
        for gamma in gammas:
            by_m = {
                m: [r for r in seed_rows if r["condition"] == cname and r["gamma"] == gamma and r["method"] == m]
                for m in METHODS
            }
            radii = {m: np.array([r["best_rho"] for r in rows]) for m, rows in by_m.items()}
            oracle_lower_mean = float(np.mean([r["oracle_exact_lower"] for r in by_m["L_quad"]]))
            m_stats = {}
            for m, rows in by_m.items():
                m_stats[m] = dict(
                    mean_best_rho=float(radii[m].mean()),
                    available_pools_grid=sum(r["best_index"] >= 0 for r in rows),
                    candidates_015=sum(r["candidates_015"] for r in rows),
                    pools_015=sum(r["candidates_015"] > 0 for r in rows),
                    candidates_030=sum(r["candidates_030"] for r in rows),
                    pools_030=sum(r["candidates_030"] > 0 for r in rows),
                )
            contrasts = {}
            for left, right in (
                ("GK", "L_quad"),
                ("GK_dir", "GK"),
                ("CM1", "GK_dir"),
                ("CM2", "GK_dir"),
                ("CM2", "CM1"),
                ("EXACT_TR_FAST", "CM2"),
            ):
                diff = radii[left] - radii[right]
                lo, hi = np.quantile(diff[sampled].mean(axis=1), [0.025, 0.975])
                contrasts[f"{left}_minus_{right}"] = dict(
                    mean=float(diff.mean()),
                    ci95=[float(lo), float(hi)],
                    positive=int(np.sum(diff > 0)),
                    zero=int(np.sum(diff == 0)),
                    negative=int(np.sum(diff < 0)),
                )
            summary_conditions[cname]["targets"][f"{gamma:g}"] = dict(
                methods=m_stats,
                oracle_exact_lower_mean=oracle_lower_mean,
                paired_radius_contrasts=contrasts,
            )
            table_rows.append(dict(
                condition=cname, label=clabel, gamma=gamma,
                **{f"{m}_mean_rho": m_stats[m]["mean_best_rho"] for m in METHODS},
                **{f"{m}_cands_030": m_stats[m]["candidates_030"] for m in METHODS},
                **{f"{m}_pools_030": m_stats[m]["pools_030"] for m in METHODS},
                oracle_exact_lower_mean=oracle_lower_mean,
                cm2_minus_gkd_mean=contrasts["CM2_minus_GK_dir"]["mean"],
                cm2_minus_gkd_ci_low=contrasts["CM2_minus_GK_dir"]["ci95"][0],
                cm2_minus_gkd_ci_high=contrasts["CM2_minus_GK_dir"]["ci95"][1],
            ))

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "user_endpoints.csv", user_rows)
    write_csv(out_dir / "candidate_endpoints.csv", candidate_rows)
    write_csv(out_dir / "seed_summary.csv", seed_rows)
    write_csv(out_dir / "rational_witnesses.csv", witness_rows)
    write_csv(out_dir / "channel_law_table.csv", table_rows)

    summary = dict(
        protocol=dict(
            seeds=[seeds[0], seeds[-1]],
            seed_count=len(seeds),
            candidates_per_seed=12,
            users_per_candidate=4,
            network=cfg["network"],
            conditions=[c["name"] for c in conditions],
            gammas=gammas,
            grid_step=STEP,
            gates={k: v * STEP for k, v in GATES.items()},
            bootstrap_seed=b_seed,
            bootstrap_replicates=b_reps,
            python=platform.python_version(),
            numpy=np.__version__,
            source_sha256=source_hashes,
        ),
        checks=dict(
            **checks,
            min_rational_slack_cm1=min_slack_cm1,
            min_rational_slack_cm2=min_slack_cm2,
        ),
        conditions=summary_conditions,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_part(archive_root, output, condition):
    with threadpool_limits(limits=1):
        return run_study(archive_root, output, condition)


def run_parallel(archive_root, out_dir, workers):
    cfg = json.loads((archive_root / "results_v69/engineering/config.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in cfg["conditions"]]
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="channel_law_parts_", dir=out_dir.parent) as temp:
        parts = [Path(temp) / name for name in names]
        with ProcessPoolExecutor(max_workers=min(workers, len(parts))) as pool:
            jobs = [pool.submit(run_part, archive_root, directory, name) for directory, name in zip(parts, names)]
            summaries = [job.result() for job in jobs]

        protocol = summaries[0]["protocol"]
        checks = Counter()
        minima = {}
        conditions = {}
        for name, part in zip(names, summaries):
            assert part["protocol"] == {**protocol, "conditions": [name]}
            assert list(part["conditions"]) == [name]
            conditions.update(part["conditions"])
            for key, value in part["checks"].items():
                if key.startswith("min_"):
                    minima[key] = min(value, minima.get(key, math.inf))
                else:
                    checks[key] += value

        out_dir.mkdir(parents=True, exist_ok=False)
        for filename in ("user_endpoints.csv", "candidate_endpoints.csv", "seed_summary.csv",
                         "rational_witnesses.csv", "channel_law_table.csv"):
            rows = []
            for directory, name in zip(parts, names):
                with (directory / filename).open(encoding="utf-8", newline="") as handle:
                    selected_rows = list(csv.DictReader(handle))
                assert all(row["condition"] == name for row in selected_rows), (directory, filename)
                if "seed" in selected_rows[0] and filename != "rational_witnesses.csv":
                    assert {int(row["seed"]) for row in selected_rows} == set(cfg["seeds"]), (directory, filename)
                rows.extend(selected_rows)
            write_csv(out_dir / filename, rows)
        summary = dict(protocol={**protocol, "conditions": names}, checks={**checks, **minima}, conditions=conditions)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    archive_root = resolve_archive_root(args.archive_root)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.workers == 1:
        summary = run_part(archive_root, args.out.resolve(), None)
    else:
        summary = run_parallel(archive_root, args.out.resolve(), args.workers)
    print(json.dumps(summary["checks"], indent=2))
    for cname, cdata in summary["conditions"].items():
        for gamma, tdata in cdata["targets"].items():
            m = tdata["methods"]
            c = tdata["paired_radius_contrasts"]["CM2_minus_GK_dir"]
            print(
                f"{cname:22s} g={gamma:3s} | Lq={m['L_quad']['mean_best_rho']:.4f} "
                f"GK={m['GK']['mean_best_rho']:.4f} GKD={m['GK_dir']['mean_best_rho']:.4f} "
                f"CM1={m['CM1']['mean_best_rho']:.4f} CM2={m['CM2']['mean_best_rho']:.4f} "
                f"TRF={m['EXACT_TR_FAST']['mean_best_rho']:.4f} | "
                f"CM2-GKD={c['mean']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}]"
            )


if __name__ == "__main__":
    main()
