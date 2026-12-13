"""Configuration-selection evaluation on the confirmation cohort (seeds 91001-91100)."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "results_v631_curvature_moments"),
    str(ROOT / "results_v635_one_moment"),
    str(ROOT / "results_v622_fair_runtime"),
    str(ROOT / "results_v620_corrected"),
]

import curvature
import eittee_experiments as generator
import fast_tr_control
import one_moment


def grid_endpoint_bisect(is_ok, n_grid=201, step=0.005):
    if not is_ok(0.0):
        return -1
    lo, hi = 0, n_grid - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if is_ok(mid * step):
            lo = mid
        else:
            hi = mid - 1
    return lo


def compute_selection_summary(out_dir=HERE / "outputs"):
    config = ROOT / "configs/eittee_v611_protocol.json"
    cfg = json.loads(config.read_text(encoding="utf-8"))
    net, noise = cfg["base_network"], cfg["noise_power"]
    gamma = 0.5
    step = 0.005
    best_cert = {"CM1": [], "CM2": [], "TR-Fast": []}
    sel_ref = {"CM1": [], "CM2": [], "TR-Fast": []}
    cand_gate_30 = {"CM1": 0, "CM2": 0, "TR-Fast": 0}
    same_cm1_cm2 = 0
    pos_gap = {"CM1": 0, "CM2": 0}
    seed_details, candidate_details = [], []

    for seed in range(91001, 91101):
        pool = [c["users"] for c in generator.candidates(seed, net, cfg)]
        ep = {"CM1": [], "CM2": [], "TR-Fast": []}
        for ci, users in enumerate(pool):
            u_cm1, u_cm2, u_tr = [], [], []
            for b, h, C in users:
                c1 = one_moment.prepare_raw(b, h, C, gamma, noise)
                c2 = curvature.ctx_raw(b, h, C, gamma, noise)
                ct = fast_tr_control.prepare_raw(b, h, C, gamma, noise)
                u_cm1.append(grid_endpoint_bisect(lambda r, c=c1: curvature.is_certified(c, r)))
                u_cm2.append(grid_endpoint_bisect(lambda r, c=c2: curvature.is_certified(c, r)))
                u_tr.append(grid_endpoint_bisect(lambda r, c=ct: fast_tr_control.is_certified(c, r)))
            ep["CM1"].append(min(u_cm1))
            ep["CM2"].append(min(u_cm2))
            ep["TR-Fast"].append(min(u_tr))
            if max(ep["CM1"][-1], ep["CM2"][-1]) > ep["TR-Fast"][-1]:
                raise AssertionError(("Certificate exceeds reference", seed, ci))
            candidate_details.append({"seed": seed, "candidate": ci,
                                      **{k: values[-1] for k, values in ep.items()}})
        for k in ("CM1", "CM2", "TR-Fast"):
            cand_gate_30[k] += sum(v >= 60 for v in ep[k])
        ref_vec = ep["TR-Fast"]
        ref_best = max(ref_vec) * step
        choices = {}
        for k in ("CM1", "CM2", "TR-Fast"):
            best_idx = int(np.argmax(ep[k]))
            choices[k] = best_idx
            best_cert[k].append(ep[k][best_idx] * step)
            chosen_ref = ref_vec[best_idx] * step
            sel_ref[k].append(chosen_ref)
            if k in pos_gap and ref_best - chosen_ref > 1e-12:
                pos_gap[k] += 1
            seed_details.append(dict(seed=seed, method=k, chosen_candidate=best_idx,
                                     best_grid_index=ep[k][best_idx],
                                     selected_reference_index=ref_vec[best_idx],
                                     best_reference_index=max(ref_vec),
                                     candidates_at_rho_030=sum(v >= 60 for v in ep[k])))
        if choices["CM1"] == choices["CM2"]:
            same_cm1_cm2 += 1

    out = {
        "network": net,
        "config_sha256": sha256(config.read_bytes()).hexdigest(),
        "seeds": [91001, 91100],
        "gamma": gamma,
        "mean_best_certified_radius": {k: round(float(np.mean(v)), 5) for k, v in best_cert.items()},
        "mean_selected_reference_radius": {k: round(float(np.mean(v)), 5) for k, v in sel_ref.items()},
        "mean_gap_to_pool_reference": {
            k: round(float(np.mean(np.array(best_cert["TR-Fast"]) - np.array(sel_ref[k]))), 5)
            for k in ("CM1", "CM2", "TR-Fast")
        },
        "cm1_cm2_same_candidate_pools": same_cm1_cm2,
        "positive_gap_pools": pos_gap,
        "candidate_counts_at_rho_0p30": cand_gate_30,
    }
    delta = np.array(sel_ref["CM2"]) - np.array(sel_ref["CM1"])
    stats = cfg["statistics"]
    draws = np.random.default_rng(stats["bootstrap_seed"]).integers(
        len(delta), size=(stats["bootstrap_replicates"], len(delta))
    )
    out["paired_selected_reference_radius_CM2_minus_CM1"] = dict(
        mean=float(delta.mean()),
        ci95=np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        improved=int(np.count_nonzero(delta > 0)),
        equal=int(np.count_nonzero(delta == 0)),
        worsened=int(np.count_nonzero(delta < 0)),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("selection_seed_details", seed_details), ("selection_candidates", candidate_details)):
        with (out_dir / f"{name}.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "selection_summary_91001_91100.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    print(json.dumps(compute_selection_summary(parser.parse_args().out), indent=2))
