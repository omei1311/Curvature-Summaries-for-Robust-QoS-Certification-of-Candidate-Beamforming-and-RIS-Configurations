"""Generate fresh baseline and witness inputs for the M8/N32 rerun."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / p) for p in (
    "results_v633_fresh_validation", "results_v631_curvature_moments",
    "results_v635_one_moment", "results_v622_fair_runtime", "results_v620_corrected",
)]
import run_static as static


def build_transfer_baseline(path, config):
    methods, generator = static.benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    methods = {name: methods[name] for name in ("SQ_dir", "GK_dir")}
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, ("seed", "gamma", "candidate", "user", *methods))
        writer.writeheader()
        for seed in range(8201, 8301):
            candidates = generator.candidates(seed, config["base_network"], config)
            for gamma in static.GAMMAS:
                for ci, candidate in enumerate(candidates):
                    for ui, (b, h, C) in enumerate(candidate["users"]):
                        endpoints = {}
                        for name, method in methods.items():
                            ctx = method.prepare_warm(b, h, C, gamma, config["noise_power"])
                            endpoints[name] = static.endpoint(method.accepted, ctx)
                        writer.writerow(dict(seed=seed, gamma=gamma, candidate=ci, user=ui,
                                             **endpoints))
            if (seed - 8200) % 20 == 0:
                print(f"{seed - 8200}/100 transfer baselines computed", flush=True)


def audit_primary_cm1(out, config, ablation):
    import curvature
    import eittee_experiments
    import one_moment
    import witness_audit

    with ablation.open(newline="", encoding="utf-8") as handle:
        dense = {(int(row["seed"]), int(row["candidate"]), int(row["user"])):
                 int(row["one_moment"]) for row in csv.DictReader(handle)}
    if len(dense) != 4800:
        raise ValueError("Expected 4,800 same-network common-node user endpoints")
    gamma, rho, gate = 0.5, 0.30, 60
    out.mkdir(parents=True, exist_ok=False)
    checks = dict(users=0, audited_positive=0, gate_mismatches_common_node=0,
                  endpoint_mismatches_common_node=0, candidate_passes=0, pool_passes=0)
    minimum = None
    user_fields = ("seed", "candidate", "user", "endpoint", "dense_endpoint",
                   "positive_gate", "dense_positive_gate")
    witness_fields = ("seed", "candidate", "user", "rho", "shift", "multiplier",
                      "guarded_net", "verified", "lower_bound", "tau_upper", "slack")
    with (out / "user_endpoints.csv").open("x", encoding="utf-8", newline="") as endpoints, (
        out / "rational_witnesses.csv"
    ).open("x", encoding="utf-8", newline="") as witnesses:
        ew = csv.DictWriter(endpoints, user_fields)
        ww = csv.DictWriter(witnesses, witness_fields)
        ew.writeheader()
        ww.writeheader()
        for seed in static.SEEDS:
            candidates = eittee_experiments.candidates(seed, config["base_network"], config)
            pool_pass = False
            for ci, candidate in enumerate(candidates):
                candidate_pass = True
                for ui, (b, h, C) in enumerate(candidate["users"]):
                    ctx = one_moment.prepare_raw(b, h, C, gamma, config["noise_power"])
                    endpoint = curvature.grid_endpoint(ctx)
                    prior = dense[seed, ci, ui]
                    net, witness = curvature.witness(ctx, rho)
                    passed = bool(curvature.is_certified(ctx, rho))
                    if passed != (endpoint >= gate) or passed != (net > 0.0):
                        raise AssertionError(("CM1 fixed gate and prefix disagree", seed, ci, ui))
                    candidate_pass &= passed
                    checks["users"] += 1
                    checks["gate_mismatches_common_node"] += int(passed != (prior >= gate))
                    checks["endpoint_mismatches_common_node"] += int(endpoint != prior)
                    ew.writerow(dict(seed=seed, candidate=ci, user=ui, endpoint=endpoint,
                                     dense_endpoint=prior, positive_gate=passed,
                                     dense_positive_gate=prior >= gate))
                    if passed:
                        exact = witness_audit.prepare_witness(
                            b, h, C, gamma, config["noise_power"], ctx.shift
                        )
                        verified = one_moment.audit_secant(exact, rho, witness)
                        if not verified["verified"]:
                            raise AssertionError(("CM1 rational witness failed", seed, ci, ui, verified))
                        checks["audited_positive"] += 1
                        slack = verified["slack"]
                        minimum = slack if minimum is None else min(minimum, slack)
                        ww.writerow(dict(seed=seed, candidate=ci, user=ui, rho=rho,
                                         shift=ctx.shift, multiplier=witness, guarded_net=net, **verified))
                checks["candidate_passes"] += candidate_pass
                pool_pass |= candidate_pass
            checks["pool_passes"] += pool_pass
    summary = dict(network=config["base_network"], seed_range=[8301, 8400], gamma=gamma,
                   rho=rho, checks=checks, minimum_verified_slack=minimum,
                   ablation_sha256=sha256(ablation.read_bytes()).hexdigest())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="study", required=True)
    transfer = subparsers.add_parser("transfer-baseline")
    transfer.add_argument("--out", type=Path, required=True)
    cm1 = subparsers.add_parser("cm1-audit")
    cm1.add_argument("--out", type=Path, required=True)
    cm1.add_argument("--ablation-user-endpoints", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((ROOT / static.CONFIG).read_text(encoding="utf-8"))
    with threadpool_limits(limits=1):
        if args.study == "transfer-baseline":
            build_transfer_baseline(args.out, config)
        else:
            audit_primary_cm1(args.out, config, args.ablation_user_endpoints)


if __name__ == "__main__":
    main()
