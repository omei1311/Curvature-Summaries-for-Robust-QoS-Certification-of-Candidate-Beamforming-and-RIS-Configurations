"""Separate shift-floor, two-moment, and finite-node margin gaps after timing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from run_scale import CONFIG, HERE, NETWORKS, ROOT, SEEDS, benchmark, generate_pool
import numpy as np
from threadpoolctl import threadpool_limits


def margin_gaps(cache, r, shift, moments):
    import certification_v611 as cert
    g2, mass, point = moments
    positive = cache["w"] > 0
    den = cache["lam"][positive] + shift
    weights = cache["w"][positive]
    if np.any(den <= 0) or r <= 0:
        raise ArithmeticError(("Outside positive derivative diagnostic", den, r))
    derivative_norm2 = float(np.sum((weights / den) / den))
    bracket = cert.tr_bounds(cache, r)
    if not bracket["valid"] or bracket["gap"] > 5e-11:
        raise ArithmeticError(("Unresolved trust-region optimum", bracket))
    target_r2 = r*r
    shift_binds = derivative_norm2 < target_r2
    exact = bracket["q"]
    shift_value = cache["c"] - shift*target_r2 - float(np.sum(weights / den)) if shift_binds else exact
    residual = max(0.0, g2 - mass)
    if g2 == 0:
        continuous = sampled = cache["c"] - shift*target_r2
    else:
        norm = np.sqrt(g2)
        # The derivative of the moment dual vanishes inside this bracket,
        # or the continuous optimum is its lower endpoint at zero.
        lo, hi = 0.0, norm / r
        for _ in range(52):
            mid = (lo + hi)*.5
            if residual/mid**2 + mass/(mid+point)**2 > target_r2:
                lo = mid
            else:
                hi = mid
        continuous = cache["c"] - (shift+hi)*target_r2 - residual/hi - mass/(hi+point)
        left = max(np.sqrt(residual/g2), 2**-20)
        d = norm * np.exp(np.log(left) * np.linspace(1.0, 0.0, 33))
        sampled = cache["c"] - shift*target_r2 - r*float(np.min(d + residual/d + mass/(d+point*r)))
    gaps = np.array((exact-shift_value, shift_value-continuous, continuous-sampled))
    if np.any(gaps < -5e-11):
        raise AssertionError(("Gap decomposition ordering", gaps, r, bracket))
    return exact, shift_value, continuous, sampled, shift_binds, np.maximum(0.0, gaps)


def population(label, network, seeds, gamma, rho, config, generator, methods):
    from summary_clients import tau_summary
    from curvature import ctx_raw, witness
    details = []
    for seed in seeds:
        pool = ([candidate["users"] for candidate in generator.candidates(seed, network, config)]
                if label == "base" else generate_pool(seed, network, config, generator.cn))
        for cid, users in enumerate(pool):
            for uid, (b, h, C) in enumerate(users):
                prep = methods["EXACT_TR_FAST"].prepare(b, h, C, gamma, config["noise_power"])
                cm = ctx_raw(b, h, C, gamma, config["noise_power"])
                r = rho * prep.H
                tau = tau_summary(prep.p, prep.a, prep.I0, prep.beta0, gamma, config["noise_power"], r)
                cache = prep.cache
                shifted = cache["lam"] + cm.shift
                g2 = float(np.sum(cache["w"]))
                mu1 = float(np.dot(cache["w"], shifted))
                mu2 = float(np.dot(cache["w"], shifted**2))
                reduced = (g2, min(g2, mu1*(mu1/mu2)), mu2/mu1) if mu1 > 0 else (g2, 0.0, 0.0)
                v, f, c, d, binds, gaps = margin_gaps(cache, r, cm.shift, reduced)
                actual = witness(cm, rho)[0]
                if (v > tau) != methods["EXACT_TR_FAST"].accepted(prep, rho):
                    raise AssertionError(("Objective sign differs from benchmark decision", seed, cid, uid))
                details.append(dict(seed=seed, candidate=cid, user=uid, exact_TR=v, shifted_TR=f,
                                    moment_continuous=c, moment_33_nodes=d, guard_net_margin=actual,
                                    threshold=tau, shift_floor_binds=binds, shift_loss=gaps[0],
                                    moment_loss=gaps[1], node_loss=gaps[2]))
    certified = [row for row in details if row["exact_TR"] > row["threshold"]]
    return details, {
        "gamma": gamma, "rho": rho, "users": len(details), "TR_certified_users": len(certified),
        "binding_shift_count": int(sum(row["shift_floor_binds"] for row in details)),
        "binding_shift_in_TR_certified_users": int(sum(row["shift_floor_binds"] for row in certified)),
        "lost_certified_users_from_shift_only": int(sum(row["shifted_TR"] <= row["threshold"] for row in certified)),
        "loss_all_users": {key: {"mean": float(np.mean([row[key] for row in details])),
                                 "p95": float(np.quantile([row[key] for row in details], .95)),
                                 "max": float(max(row[key] for row in details))}
                           for key in ("shift_loss", "moment_loss", "node_loss")},
        "loss_TR_certified_users": {key: {"mean": float(np.mean([row[key] for row in certified])),
                                          "p95": float(np.quantile([row[key] for row in certified], .95)),
                                          "max": float(max(row[key] for row in certified))}
                                    for key in ("shift_loss", "moment_loss", "node_loss")},
    }


def run(out):
    methods, generator = benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    populations = {
        "base": (config["base_network"], benchmark.ARCHIVED_SEEDS, 2., .15),
        **{name: (net, SEEDS, 2., .20) for name, net in NETWORKS.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label, args in populations.items():
        details, values = population(label, *args, config, generator, methods)
        benchmark.write_rows(out / f"{label}.csv", details)
        summary[label] = values
        print(label, values, flush=True)
    # The exact-rank two-dimensional example has g in one eigenspace
    # and the optimum at the unshifted hard-case boundary.
    example = dict(lam=np.array([-.5, 1.]), w=np.array([0., 1.]), c=1., scale=1.)
    val, floor, cont, grid, binds, losses = margin_gaps(example, 1., 1., (1., 1., 2.))
    if not binds or not np.isclose(losses[0], 1/3, rtol=0, atol=1e-12):
        raise AssertionError(("Wrong strict-loss example", val, floor, losses))
    summary["strict_shift_example"] = dict(exact=val, restricted=floor, moment_continuous=cont,
                                             moment_grid=grid, shift_loss=float(losses[0]))
    summary["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "shift_diagnostic")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
