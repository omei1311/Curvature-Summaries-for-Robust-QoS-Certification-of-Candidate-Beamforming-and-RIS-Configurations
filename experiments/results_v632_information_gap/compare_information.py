"""Matched information and multiplier diagnostics on seeds 8201--8300."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / sub) for sub in (
    ".", "results_v622_fair_runtime", "results_v620_corrected", "results_v631_curvature_moments"
)]
import curvature
import eittee_experiments
import fair_rules
import fast_tr_control

GAMMA = 0.5
GATE = 0.30
SEEDS = range(8201, 8301)


def endpoint(accept):
    if not accept(0.0):
        return -1
    lo, hi = 0, 200
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if accept(float(fair_rules.GRID[middle])):
            lo = middle
        else:
            hi = middle - 1
    return lo


def dual_values(context, radius, shift):
    """Unrestricted and restricted dual optima, in float64 for diagnosis."""
    floor = max(0.0, -context.lambda_min)
    squared_radius = radius * radius

    def terms(mu):
        values = []
        for eigenvalue, weight in context.active:
            delta = eigenvalue + mu
            if delta <= 0:
                return math.inf, math.inf
            value = weight / delta
            values.append((value, value / delta))
        return math.fsum(dot for dot, _ in values), math.fsum(norm for _, norm in values)

    def dual(mu):
        dot, _ = terms(mu)
        return context.cache["c"] - mu * squared_radius - dot

    at_floor = terms(floor)[1]
    if at_floor <= squared_radius:
        optimum = floor
    else:
        bottom = floor
        top = floor + max(1.0, context.gradient_norm / radius)
        assert terms(top)[1] <= squared_radius
        for _ in range(55):
            middle = bottom + (top - bottom) * 0.5
            if terms(middle)[1] > squared_radius:
                bottom = middle
            else:
                top = middle
        optimum = top
    exact = dual(optimum)
    restricted = dual(max(optimum, shift))
    assert math.isfinite(exact) and math.isfinite(restricted)
    return optimum, exact, restricted


def run(out):
    cfg = json.loads((ROOT / "configs/eittee_v611_protocol.json").read_text(encoding="utf-8"))
    config = cfg["base_network"]
    noise = cfg["noise_power"]
    rows = []
    pools = []
    for seed in SEEDS:
        candidates = eittee_experiments.candidates(seed, config, cfg)
        pool = []
        for cid, candidate in enumerate(candidates):
            user_indices = []
            for uid, (b, h, C) in enumerate(candidate["users"]):
                spectral = fair_rules.ctx_summary_raw(b, h, C, GAMMA, noise)
                moment = curvature.ctx_raw(b, h, C, GAMMA, noise)
                tr = fast_tr_control.prepare_raw(b, h, C, GAMMA, noise)
                k_spectral = endpoint(lambda rho: fair_rules.component_margin(spectral, "qg", rho) > 0)
                k_tr = endpoint(lambda rho: fast_tr_control.is_certified(tr, rho))
                k_cm = curvature.grid_endpoint(moment)
                assert k_spectral <= k_tr and k_cm <= k_tr
                for k, decision in ((k_spectral, fair_rules.component_margin(spectral, "qg", GATE) > 0),
                                    (k_tr, fast_tr_control.is_certified(tr, GATE)),
                                    (k_cm, curvature.is_certified(moment, GATE))):
                    assert decision == (k >= 60)
                mu, q_star, q_restricted = dual_values(tr, GATE * tr.H, moment.shift)
                net, _ = curvature.witness(moment, GATE)
                guard = sum(curvature.threshold_and_guard(moment, GATE * moment.H))
                q_cm = net + guard
                scale = max(1.0, abs(q_star), abs(q_cm))
                assert q_cm <= q_restricted + 1e-10 * scale
                assert q_restricted <= q_star + 1e-10 * scale
                user_indices.append((k_spectral, k_cm, k_tr))
                rows.append(dict(seed=seed, candidate=cid, user=uid,
                                 spectral_index=k_spectral, moment_index=k_cm, tr_index=k_tr,
                                 mu_opt=mu, shift=moment.shift, q_star=q_star,
                                 q_shift_dual=q_restricted, q_moment=q_cm))
            pool.append(np.min(user_indices, axis=0))
        pools.append(pool)
    pool = np.asarray(pools)
    names = ("Q_G", "CM", "TR_Fast")
    metrics = {name: {
        "mean_best_rho": float(np.maximum(pool[:, :, i].max(axis=1), 0).mean() * 0.005),
        "gate_candidates": int((pool[:, :, i] >= 60).sum()),
        "gate_pools": int((pool[:, :, i].max(axis=1) >= 60).sum()),
    } for i, name in enumerate(names)}
    restricted = [row for row in rows if row["mu_opt"] < row["shift"]]
    shift_loss = np.array([row["q_star"] - row["q_shift_dual"] for row in restricted])
    report = {
        "seeds": [SEEDS.start, SEEDS.stop - 1], "gamma": GAMMA, "rho": GATE,
        "grid_spacing": 0.005, "network": config,
        "gate_metrics": metrics, "user_instances": len(rows),
        "optimum_below_shift": len(restricted),
        "conditional_shift_loss_p50_p95_max": [
            *np.quantile(shift_loss, [0.5, 0.95]).tolist(), float(shift_loss.max())
        ] if len(shift_loss) else [0.0] * 3,
        "numerics": "Float64 spectral dual optimization for the shift diagnostics. "
                    "The Q_G kernel uses six summaries after a separate H-to-r conversion. "
                    "All grid decisions use the common threshold and their own solver guard.",
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "user_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
