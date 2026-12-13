"""Replay the unchanged V6.31 timing harness on disjoint base-network seeds."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD_CODE = ROOT / "results_v631_curvature_moments"
sys.path.insert(0, str(OLD_CODE))
import run_benchmark as benchmark


CONFIRMATION_SEEDS = tuple(range(8301, 8401))
REPEATS = 7
SOURCES = (
    "results_v633_fresh_validation/run_fresh_benchmark.py",
    "configs/eittee_v611_protocol.json",
    "eittee_experiments.py",
    "certification_v611.py",
    "summary_clients.py",
    "h_certificate.py",
    "results_v620_corrected/directional_bound_v2.py",
    "results_v622_fair_runtime/fair_rules.py",
    "results_v631_curvature_moments/run_benchmark.py",
    "results_v631_curvature_moments/curvature.py",
    "results_v631_curvature_moments/fast_tr_control.py",
)


def source_hashes():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}


def frozen_fields():
    cfg = json.loads((ROOT / SOURCES[1]).read_text(encoding="utf-8"))
    named_cohorts = {
        "prior_base": [cfg["seeds"][0], cfg["seeds"][-1]],
        "prior_transfer": [benchmark.ARCHIVED_SEEDS[0], benchmark.ARCHIVED_SEEDS[-1]],
        "prior_channel_laws": [6101, 6120],
        "prior_larger_codebooks": [8501, 8524],
    }
    for first, last in named_cohorts.values():
        if set(CONFIRMATION_SEEDS).intersection(range(first, last + 1)):
            raise AssertionError("The confirmation seed range overlaps a recorded study cohort.")
    return {
        "scope": "new simulation pools for a disjoint-seed rerun on the same channel generator and base network",
        "seed_first": CONFIRMATION_SEEDS[0],
        "seed_last_inclusive": CONFIRMATION_SEEDS[-1],
        "seed_count": len(CONFIRMATION_SEEDS),
        "recorded_disjoint_cohorts": named_cohorts,
        "network": cfg["base_network"],
        "noise": cfg["noise_power"],
        "primary": {"gamma": 0.5, "rho": 0.30, "mode": "cold", "budget_ms": 1.0},
        "report_budgets_ms": [1.0, 2.0, 4.0],
        "all_budgets_ms": list(benchmark.BUDGETS_MS),
        "gates": [list(case) for case in benchmark.CASES],
        "methods": ["SQ_dir", "GK_dir", "EXACT_TR", "MOMENT2", "EXACT_TR_FAST"],
        "modes": ["cold", "warm"],
        "repeats": REPEATS,
        "warmup_repetitions": 1,
        "order_seed": benchmark.ORDER_SEED,
        "bootstrap_seed": benchmark.BOOTSTRAP_SEED,
        "bootstrap_resamples": benchmark.BOOTSTRAP_REPS,
        "metric": "Certified first candidate returned within the budget using the seed-level median of seven timed repetitions.",
        "timing_scope": "One CPU BLAS thread, perf_counter_ns wall time; includes descriptor or spectral-cache construction for cold queries and starts from prepared state for warm queries.",
        "frozen_after": "The existing methods and results on previous cohorts were already known; only this new cohort was frozen before evaluation.",
        "source_sha256": source_hashes(),
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def freeze(path):
    fields = frozen_fields()
    fields["frozen_at_utc"] = utc_now()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(fields, handle, indent=2)
        handle.write("\n")
    print(f"Froze {path} at {fields['frozen_at_utc']}", flush=True)


def run(protocol_path, out):
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    stamp = protocol.pop("frozen_at_utc")
    if protocol != frozen_fields():
        raise RuntimeError("The benchmark protocol or implementation has changed since the freeze.")
    if out.exists():
        raise FileExistsError(f"Use an unused results directory: {out}")
    if (out / "unused.previous_candidate_csv").exists():
        raise RuntimeError("The confirmation cohort must start without a candidate-approval cache.")
    args = argparse.Namespace(
        repo_root=ROOT, archived_candidate_csv=out / "unused.previous_candidate_csv",
        out=out, repeats=REPEATS, seed_count=len(CONFIRMATION_SEEDS), mode="both",
        primary_only=False, baselines_only=False, fast_exact=True,
    )
    start = utc_now()
    print(f"Running frozen seeds {CONFIRMATION_SEEDS[0]}–{CONFIRMATION_SEEDS[-1]} at {start}", flush=True)
    benchmark.ARCHIVED_SEEDS = CONFIRMATION_SEEDS
    with benchmark.threadpool_limits(limits=1):
        benchmark.run(args)
    result_path = out / "benchmark_summary.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["protocol"].update({
        "candidate_order": "ascending candidate ID; same early exit by user and candidate",
        "frozen_at_utc": stamp,
        "started_at_utc": start,
        "finished_at_utc": utc_now(),
        "freeze_protocol_sha256": sha256(protocol_path.read_bytes()).hexdigest(),
        "confirmation_seed_scope": protocol["scope"],
    })
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol.json")
    parser.add_argument("--out", type=Path, default=HERE / "benchmark")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.protocol)
    else:
        run(args.protocol, args.out)


if __name__ == "__main__":
    main()
