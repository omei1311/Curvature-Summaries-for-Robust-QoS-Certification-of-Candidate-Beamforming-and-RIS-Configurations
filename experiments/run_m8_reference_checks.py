"""Re-run the V13 supplement's reference and spectral validation batches."""

import argparse
from collections import Counter
from pathlib import Path
import sys

import eittee_experiments as experiment
import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent


def spectral_and_brackets(config, out):
    import certification_v611 as cert

    sys.path[:0] = [str(ROOT / name) for name in ("results_v620_corrected", "results_v622_fair_runtime")]
    import fair_rules
    import verify_phase_a_v2 as directions

    seeds = config["seeds"]
    noise = config["noise_power"]
    grid = fair_rules.GRID
    records = []
    for seed in seeds:
        pool = experiment.candidates(seed, config["base_network"], config)
        for gamma in config["confirmation"]["gammas"]:
            for cid, candidate in enumerate(pool):
                for uid, (b, h, C) in enumerate(candidate["users"]):
                    ctx = fair_rules.ctx_summary_raw(b, h, C, gamma, noise)
                    six = cert.fast_six(b, h, C)
                    H = float(np.linalg.norm(h))
                    cache = cert.build_lowrank_cache(b, h, C, gamma, noise)
                    root = cert.exact_radius(cache, six, H, gamma, noise, experiment.root_cfg(config))
                    sq, gk = (fair_rules.grid_endpoint(ctx, rule) for rule in ("SQ_dir", "GK_dir"))
                    records.append(dict(seed=seed, candidate=cid, user=uid, gamma=gamma,
                                        status=root["status"], width_met=root["width_met"],
                                        lower=root["lower"], upper=root["upper"], SQ_dir=sq, GK_dir=gk))
                    for endpoint in (sq, gk):
                        if endpoint >= 0 and float(grid[endpoint]) > root["lower"]:
                            margin = cert.tr_bounds(cache, float(grid[endpoint]) * H)
                            if not margin["valid"] or margin["lower"] <= 0:
                                raise AssertionError(("uncertified grid endpoint", records[-1], margin))
        print(f"Verified reference brackets for seed {seed}", flush=True)
    counts = Counter(row["status"] for row in records)
    outcome = dict(network=config["base_network"], user_targets=len(records), statuses=dict(counts),
                   width_met=sum(bool(row["width_met"]) for row in records),
                   max_width=max(row["upper"] - row["lower"] for row in records),
                   endpoint_beyond_lower={rule: sum(bool(row[rule] >= 0 and grid[row[rule]] > row["lower"])
                                                   for row in records) for rule in ("SQ_dir", "GK_dir")})
    experiment.write_csv(out / "reference_brackets.csv", records)
    experiment.dump(out / "reference_brackets_summary.json", outcome)
    directions.HERE = out
    return directions.main(seeds)


def legacy_validation(config, out, part):
    import experiments_c as ec
    import utils

    # Preserve the validation batches' original RNG order and normalizations.
    ec.N_ANT = config["base_network"]["M"]
    ec.N_RIS = config["base_network"]["N"]

    def generate_seed(seed):
        rng = np.random.default_rng(seed)
        G = [ec._cn(rng, (ec.N_RIS, ec.N_ANT), 1.0 / ec.N_ANT) for _ in range(ec.N_BS)]
        f = [ec._cn(rng, (ec.N_RIS,), 1.0 / ec.N_RIS) for _ in range(ec.N_USER)]
        d = [[ec._cn(rng, (ec.N_ANT,), 1.0 / ec.N_ANT) for _ in range(ec.N_USER)]
             for _ in range(ec.N_BS)]
        phases = [np.ones(ec.N_RIS, dtype=complex)]
        phases.extend(ec.PHASE_VALUES[rng.integers(0, 4, size=ec.N_RIS)] for _ in range(5))
        return G, f, d, phases

    ec.generate_seed = generate_seed
    utils.set_dirs(results=str(out), figures=str(out))
    if part == "sdp":
        import cvxpy
        import sdp_baseline_v2 as sdp

        sdp.OUT_TAG = str(out)
        sdp.run_tests()
        sdp.run_smallcheck()
        rows, _ = sdp.run_batch()
        experiment.dump(out / "run_context.json", dict(network=config["base_network"],
                        cvxpy=cvxpy.__version__, solver=sdp.SOLVER, cases=len(rows), failures=sdp.FAILURES))
        return int(bool(sdp.FAILURES))

    import experiments_v41 as angular

    angular.run_resolution([], quick=False)
    experiment.dump(out / "run_context.json", dict(network=config["base_network"],
                    exploration_seeds=list(angular.EXPLORATION_SEEDS),
                    validation_seeds=list(angular.VALIDATION_SEEDS)))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("spectral", "sdp", "angular"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = experiment.load_cfg()
    assert config["base_network"] == {"L": 2, "M": 8, "K": 2, "N": 32, "P": 12}
    with threadpool_limits(limits=1):
        if args.part == "spectral":
            return spectral_and_brackets(config, out)
        return legacy_validation(config, out, args.part)


if __name__ == "__main__":
    raise SystemExit(main())
