"""Rebuild CM1/CM2 inputs and independently verify current exact witnesses.

Recorded endpoints and witness rows set the comparison scope. Their previous
shifts, multipliers, margins, and rational results are never used as inputs
to the new witness checks. The evidence retains binary64 radius, shift, and
multiplier encodings in hexadecimal so the exact check can be repeated from
each regenerated input. Input-array hashes use C-order little-endian complex128.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "results_v631_curvature_moments"),
    str(ROOT / "results_v635_one_moment"),
    str(ROOT / "results_v632_review_scale"),
]

import curvature
import eittee_experiments
import one_moment
import witness_audit


BASE_CONFIG = "configs/eittee_v611_protocol.json"
CHANNEL_CONFIG = "results_v69/engineering/config.json"
TIMING_PROTOCOL = "results_shared_qr/shared_qr_protocol.json"
SOURCES = (BASE_CONFIG, "eittee_experiments.py", "certification_v611.py", "summary_clients.py",
           "results_v631_curvature_moments/curvature.py",
           "results_v631_curvature_moments/witness_audit.py",
           "results_v635_one_moment/one_moment.py",
           "results_witness_replay/replay_witnesses.py")
CHANNEL_SOURCES = (CHANNEL_CONFIG, "engineering_v69.py", "engineering_v68.py",
                   "experiments_c.py", "core.py")
BUILDERS = {"CM1": one_moment.prepare_raw, "CM2": curvature.ctx_raw}
VERIFIERS = {"CM1": one_moment.audit_secant, "CM2": witness_audit.verify_witness}
GRID = np.linspace(0.0, 1.0, 201)


@dataclass(frozen=True)
class Dataset:
    cohort: str
    method: str
    directory: str
    endpoint_file: str
    endpoint_field: str
    expected_contexts: int
    expected_witnesses: int | None
    fixed_only: bool = False


DATASETS = (
    Dataset("primary", "CM2", "results_v633_fresh_validation/static", "user_endpoints.csv",
            "MOMENT2", 14_400, 28_358),
    Dataset("primary", "CM1", "results_v635_one_moment/results", "user_endpoints.csv",
            "endpoint", 4_800, 3_796, fixed_only=True),
    Dataset("transfer", "CM2", "results_v631_curvature_moments/holdout", "user_audit.csv",
            "moment2", 14_400, 29_138),
    Dataset("channel-law", "CM1", "results_v636_channel_laws/results", "user_endpoints.csv",
            "CM1", 8_640, 13_980),
    Dataset("channel-law", "CM2", "results_v636_channel_laws/results", "user_endpoints.csv",
            "CM2", 8_640, 14_087),
)


@dataclass(frozen=True, order=True)
class UserKey:
    condition: str
    seed: int
    gamma: float
    candidate: int
    user: int

    @classmethod
    def from_row(cls, row):
        return cls(row.get("condition", ""), int(row["seed"]), float(row.get("gamma", .5)),
                   int(row["candidate"]), int(row["user"]))


ENDPOINT_FIELDS = ("cohort", "method", "condition", "seed", "gamma", "candidate", "user",
                   "input_arrays_sha256", "prior_endpoint", "current_endpoint", "fallback_tag",
                   "current_pass_015", "current_pass_030")
WITNESS_FIELDS = ("cohort", "method", "condition", "seed", "gamma", "candidate", "user",
                  "rho", "rho_hex", "scope", "input_arrays_sha256", "in_archived_witnesses",
                  "online_accepted", "fallback_tag", "guarded_net_margin", "shift_hex", "theta_hex",
                  "exact_verified", "exact_lower_bound", "exact_threshold_upper", "exact_slack", "error")
TIMING_FIELDS = ("cohort", "seed", "gamma", "rho", "candidate", "method", "archived_pass",
                 "current_pass", "user_count", "passing_users", "fallback_tags")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def csv_writer(handle, fields):
    writer = csv.DictWriter(handle, fields, lineterminator="\n")
    writer.writeheader()
    return writer


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def file_hashes(paths):
    hashes = {}
    for path in sorted({path.resolve() for path in paths}):
        name = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
        hashes[name] = file_digest(path)
    return hashes


def array_digest(*arrays):
    running = sha256()
    for array in arrays:
        encoded = np.asarray(array, dtype="<c16", order="C")
        running.update(repr(encoded.shape).encode("ascii"))
        running.update(encoded.tobytes(order="C"))
    return running.hexdigest()


def load_records(dataset):
    directory = ROOT / dataset.directory
    endpoints = {}
    for row in csv_rows(directory / dataset.endpoint_file):
        key = UserKey.from_row(row)
        assert key not in endpoints, (dataset, key)
        endpoints[key] = int(row[dataset.endpoint_field])
    witnesses = defaultdict(dict)
    for row in csv_rows(directory / "rational_witnesses.csv"):
        if row.get("method", dataset.method) != dataset.method:
            continue
        key = UserKey.from_row(row)
        rho = float(row.get("rho", .30))
        assert key in endpoints and rho not in witnesses[key], (dataset, key, rho)
        witnesses[key][rho] = row.get("uses", "gate_030")
    assert len(endpoints) == dataset.expected_contexts, dataset
    if dataset.expected_witnesses is not None:
        assert sum(map(len, witnesses.values())) == dataset.expected_witnesses, dataset
    return endpoints, witnesses


def points_for_endpoint(dataset, endpoint):
    gates = {60: ["gate_030"]}
    if not dataset.fixed_only:
        gates[30] = ["gate_015"]
    points = {i: labels for i, labels in gates.items() if endpoint >= i}
    if endpoint >= 0 and not dataset.fixed_only:
        points.setdefault(endpoint, []).append("endpoint")
    return {float(GRID[i]): "|".join(labels) for i, labels in points.items()}


def load_inputs(datasets):
    config = json.loads((ROOT / BASE_CONFIG).read_text(encoding="utf-8"))
    if not any(dataset.cohort == "channel-law" for dataset in datasets):
        return config, None, None
    import engineering_v69

    channel_config = json.loads((ROOT / CHANNEL_CONFIG).read_text(encoding="utf-8"))
    return config, channel_config, engineering_v69.candidates_for


def audit_datasets(datasets, witnesses_writer, endpoints_writer, config, channel_config,
                   channel_generator):
    results = {}
    conditions = {x["name"]: x for x in channel_config["conditions"]} if channel_config else {}
    for dataset in datasets:
        endpoints, archived_points = load_records(dataset)
        primary_or_transfer = dataset.cohort != "channel-law"
        noise = (config if primary_or_transfer else channel_config)["noise_power"]
        minimum_slack = math.inf
        counts = Counter()
        for (condition, seed), keys in groupby(sorted(endpoints), lambda key: (key.condition, key.seed)):
            if primary_or_transfer:
                candidates = eittee_experiments.candidates(seed, config["base_network"], config)
                pool = dict(enumerate(candidates))
            else:
                candidates = channel_generator(conditions[condition], seed, channel_config)
                pool = {int(entry["candidate_index"]): entry for entry in candidates}

            for key in keys:
                beam, channel, interference = pool[key.candidate]["users"][key.user]
                arrays_hash = array_digest(beam, channel, interference)
                state = BUILDERS[dataset.method](beam, channel, interference, key.gamma, noise)
                current_endpoint = curvature.grid_endpoint(state)
                prior_endpoint = endpoints[key]
                fallback_tag = state.fallback is not None
                counts["grid_endpoints"] += 1
                counts["grid_endpoint_changes"] += current_endpoint != prior_endpoint
                counts["fallback_tagged_contexts"] += fallback_tag
                gate_indices = (60,) if dataset.fixed_only else (30, 60)
                decisions = {i: bool(curvature.is_certified(state, float(GRID[i]))) for i in gate_indices}
                counts["fixed_gate_checks"] += len(decisions)
                counts["fixed_gate_decision_changes"] += sum(
                    passed != (prior_endpoint >= i) for i, passed in decisions.items())
                prefix = dict(cohort=dataset.cohort, method=dataset.method, condition=key.condition,
                              seed=key.seed, gamma=key.gamma, candidate=key.candidate, user=key.user,
                              input_arrays_sha256=arrays_hash, fallback_tag=fallback_tag)
                endpoints_writer.writerow(dict(prefix, prior_endpoint=prior_endpoint,
                                                current_endpoint=current_endpoint,
                                                current_pass_015=decisions.get(30, ""),
                                                current_pass_030=decisions[60]))
                current_points = points_for_endpoint(dataset, current_endpoint)
                prior_points = archived_points.get(key, {})
                assert prior_points.keys() == points_for_endpoint(dataset, prior_endpoint).keys(), (dataset, key)
                counts["archived_positive_witnesses"] += len(prior_points)
                counts["current_positive_witness_points"] += len(current_points)
                counts["added_positive_points"] += len(current_points.keys() - prior_points.keys())
                counts["missing_positive_points"] += len(prior_points.keys() - current_points.keys())
                if not (prior_points or current_points):
                    continue

                exact_state = None
                exact_error = ""
                try:
                    exact_state = witness_audit.prepare_witness(
                        beam, channel, interference, key.gamma, noise, state.shift)
                except (ValueError, ArithmeticError) as exc:
                    exact_error = f"{type(exc).__name__}: {exc}"

                for rho in sorted(prior_points.keys() | current_points.keys()):
                    online = bool(curvature.is_certified(state, rho))
                    guarded_net, theta = curvature.witness(state, rho)
                    verified = None
                    error = exact_error
                    if exact_state is not None:
                        try:
                            verified = VERIFIERS[dataset.method](exact_state, rho, theta)
                        except (ValueError, ArithmeticError) as exc:
                            error = f"{type(exc).__name__}: {exc}"
                    ok = bool(verified and verified["verified"])
                    if ok:
                        minimum_slack = min(minimum_slack, verified["slack"])
                    counts["witness_rows"] += 1
                    counts["current_online_accepts"] += online
                    counts["current_exact_verified"] += ok
                    counts["online_accept_without_verified_witness"] += online and not ok
                    counts["online_rejected_points"] += not online
                    counts["fallback_tagged_witness_points"] += fallback_tag
                    witnesses_writer.writerow(dict(
                        prefix, rho=rho, rho_hex=rho.hex(), scope=current_points.get(rho, prior_points.get(rho)),
                        in_archived_witnesses=rho in prior_points, online_accepted=online,
                        guarded_net_margin=guarded_net, shift_hex=float(state.shift).hex(),
                        theta_hex=float(theta).hex(), exact_verified=ok,
                        exact_lower_bound=verified["lower_bound"] if verified else "",
                        exact_threshold_upper=verified["tau_upper"] if verified else "",
                        exact_slack=verified["slack"] if verified else "", error=error))

        ok = (counts["grid_endpoint_changes"] == 0
              and counts["fixed_gate_decision_changes"] == 0
              and counts["witness_rows"] == counts["current_online_accepts"] == counts["current_exact_verified"])
        label = f"{dataset.cohort}/{dataset.method}"
        results[label] = dict(counts, minimum_exact_slack=minimum_slack if math.isfinite(minimum_slack) else None,
                              all_checks_pass=ok)
        print(f"{label}: {counts['current_exact_verified']:,} exact witnesses, "
              f"{counts['grid_endpoints']:,} grid endpoints, "
              f"{counts['grid_endpoint_changes']} endpoint changes", flush=True)
    return results


def audit_timing_masks(timing_directory, writer, config):
    from run_scale import generate_pool

    protocol = json.loads((ROOT / TIMING_PROTOCOL).read_text(encoding="utf-8"))
    noise = config["noise_power"]
    results = defaultdict(Counter)
    expected_rows = set()
    base_gates = protocol["gates"]
    for cohort, (first_seed, last_seed) in protocol["cohorts"].items():
        expected_rows.update((cohort, seed, gamma, rho, cid)
                             for seed in range(first_seed, last_seed + 1)
                             for gamma, rho in base_gates for cid in range(config["base_network"]["P"]))
    scale_gates = protocol["scale_gates"]
    for cohort, scale in protocol["scaled_cohorts"].items():
        first_seed, last_seed = scale["seeds"]
        expected_rows.update((cohort, seed, gamma, rho, cid)
                             for seed in range(first_seed, last_seed + 1)
                             for gamma, rho in scale_gates for cid in range(scale["P"]))
    inputs = [timing_directory / f"{prefix}candidate_audit.csv" for prefix in ("", "scale_")]
    for path in inputs:
        rows = sorted(csv_rows(path), key=lambda row: (row["cohort"], int(row["seed"]),
                      float(row["gamma"]), int(row["candidate"]), float(row["rho"])))
        for (cohort, seed_text), by_pool in groupby(rows, lambda row: (row["cohort"], row["seed"])):
            seed = int(seed_text)
            scale = protocol["scaled_cohorts"].get(cohort)
            if scale is None:
                pool = [entry["users"] for entry in eittee_experiments.candidates(seed, config["base_network"], config)]
            else:
                pool = generate_pool(seed, scale, config, eittee_experiments.cn)
            counts = results[cohort]
            counts["pools"] += 1
            for (gamma, cid), grouped in groupby(by_pool, lambda row: (float(row["gamma"]), int(row["candidate"]))):
                users = pool[cid]
                states = {name: [build(b, h, C, gamma, noise) for b, h, C in users]
                          for name, build in BUILDERS.items()}
                for row in grouped:
                    rho = float(row["rho"])
                    expected_rows.remove((cohort, seed, gamma, rho, cid))
                    counts["candidate_gate_rows"] += 1
                    for method, contexts in states.items():
                        fallback_tags = sum(x.fallback is not None for x in contexts)
                        accepted_users = sum(bool(curvature.is_certified(x, rho)) for x in contexts)
                        decision = accepted_users == len(users)
                        archived = bool(int(row[method]))
                        counts["method_decisions"] += 1
                        counts["method_decision_changes"] += decision != archived
                        counts["user_decisions"] += len(users)
                        counts["fallback_tagged_user_decisions"] += fallback_tags
                        writer.writerow(dict(cohort=cohort, seed=seed, gamma=gamma, rho=rho, candidate=cid,
                                             method=method, archived_pass=archived, current_pass=decision,
                                             user_count=len(users), passing_users=accepted_users,
                                             fallback_tags=fallback_tags))
    assert not expected_rows, f"{len(expected_rows)} timing candidate masks are missing."
    return {cohort: dict(counts, all_checks_pass=counts["method_decision_changes"] == 0)
            for cohort, counts in sorted(results.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for evidence CSVs and summary")
    parser.add_argument("--cohorts", nargs="+", choices=("primary", "transfer", "channel-law"),
                        default=["primary"], help="Witness record cohorts to re-audit (default: primary)")
    parser.add_argument("--timing-dir", type=Path,
                        help="Optionally compare current CM1/CM2 decisions with timing-run candidate masks")
    parser.add_argument("--datasets-manifest", type=Path,
                        help="List of fresh endpoint and witness datasets with their expected context counts")
    parser.add_argument("--timing-only", action="store_true", help="Independently replay timing candidate masks")
    args = parser.parse_args()
    configured = DATASETS
    if args.datasets_manifest:
        manifest = json.loads(args.datasets_manifest.read_text(encoding="utf-8"))
        configured = [Dataset(**entry) for entry in manifest]
    if args.timing_only and not args.timing_dir:
        parser.error("--timing-only requires --timing-dir")
    datasets = [] if args.timing_only else [dataset for dataset in configured if dataset.cohort in args.cohorts]
    config, channel_config, channel_generator = load_inputs(datasets)
    sources = list(SOURCES)
    active_modules = {
        module.__name__: Path(module.__file__).resolve().relative_to(ROOT).as_posix()
        for module in (curvature, one_moment, witness_audit, eittee_experiments)
    }
    assert set(active_modules.values()) <= set(sources), active_modules
    inputs = [ROOT / dataset.directory / name for dataset in datasets
              for name in (dataset.endpoint_file, "rational_witnesses.csv")]
    if args.datasets_manifest:
        inputs.append(args.datasets_manifest)
    if channel_config:
        sources.extend(CHANNEL_SOURCES)
    if args.timing_dir:
        sources.extend((TIMING_PROTOCOL, "results_v632_review_scale/run_scale.py"))
        inputs.extend(args.timing_dir / name for name in ("candidate_audit.csv", "scale_candidate_audit.csv"))
    source_paths = [ROOT / name for name in sources]
    source_hashes = file_hashes(source_paths)
    input_hashes = file_hashes(inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    witness_path = args.out / "witnesses.csv"
    endpoint_path = args.out / "endpoints.csv"
    evidence = [witness_path, endpoint_path]

    with threadpool_limits(limits=1):
        libraries = [{key: lib[key] for key in ("user_api", "internal_api", "version", "num_threads")}
                     for lib in threadpool_info()]
        with witness_path.open("w", encoding="utf-8", newline="") as witness_file, \
                endpoint_path.open("w", encoding="utf-8", newline="") as endpoint_file:
            results = audit_datasets(datasets, csv_writer(witness_file, WITNESS_FIELDS),
                                     csv_writer(endpoint_file, ENDPOINT_FIELDS), config,
                                     channel_config, channel_generator)
        timings = {}
        if args.timing_dir:
            timing_path = args.out / "timing_candidate_decisions.csv"
            with timing_path.open("w", encoding="utf-8", newline="") as timing_file:
                timings = audit_timing_masks(args.timing_dir, csv_writer(timing_file, TIMING_FIELDS), config)
            evidence.append(timing_path)

    assert source_hashes == file_hashes(source_paths) and input_hashes == file_hashes(inputs), \
        "A source or input changed while the audit was running."
    passed = all(v["all_checks_pass"] for v in (*results.values(), *timings.values()))
    summary = dict(
        all_checks_pass=passed, current_code_witness_reaudit=results, timing_mask_replay=timings,
        active_modules=active_modules, source_sha256=source_hashes, input_sha256=input_hashes,
        evidence_sha256={path.name: file_digest(path) for path in evidence},
        environment=dict(python=platform.python_version(), numpy=np.__version__,
                         platform=platform.platform(), threadpools=libraries),
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    print(f"Audit {'passed' if passed else 'failed'}; evidence in {args.out}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
