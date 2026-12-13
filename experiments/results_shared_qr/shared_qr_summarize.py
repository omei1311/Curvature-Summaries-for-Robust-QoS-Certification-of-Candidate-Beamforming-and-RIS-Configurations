"""Aggregate paired 5-method timing records for two-cell and scaled cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _binom_two_sided_p(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def summarize_suite(timings, builds, cands, cohorts, gates, budgets_ms, warm_budget_ms, repeats, boot_seed, boot_reps):
    methods = ("CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block")
    out = {}
    delivery_csv_rows = []
    for cohort in cohorts:
        out[cohort] = {}
        c_timings = [r for r in timings if r["cohort"] == cohort]
        c_builds = [r for r in builds if r["cohort"] == cohort]
        c_cands = [r for r in cands if r["cohort"] == cohort]
        seeds = sorted({int(r["seed"]) for r in c_timings})
        n_seeds = len(seeds)
        rng = np.random.default_rng(boot_seed)
        sampled = rng.integers(0, n_seeds, (boot_reps, n_seeds))

        for gamma, rho in gates:
            gkey = f"{gamma:g}/{rho:.2f}"
            g_timings = [r for r in c_timings if (float(r["gamma"]), float(r["rho"])) == (gamma, rho)]
            g_builds = [r for r in c_builds if (float(r["gamma"]), float(r["rho"])) == (gamma, rho)]
            g_cands = [r for r in c_cands if (float(r["gamma"]), float(r["rho"])) == (gamma, rho)]

            cand_counts = {m: sum(int(r[m]) for r in g_cands) for m in methods}
            build_p50 = {}
            build_p95 = {}
            for m in methods:
                bvals = [float(r["build_ms"]) for r in g_builds if r["method"] == m]
                build_p50[m] = float(np.median(bvals))
                build_p95[m] = float(np.quantile(bvals, 0.95))

            cold_med_ind = {}
            cold_all_ind = {}
            method_stats = {}
            for m in methods:
                m_cold = sorted(
                    (r for r in g_timings if r["method"] == m and r["mode"] == "cold"),
                    key=lambda r: (int(r["seed"]), int(r["repeat"])),
                )
                m_warm = sorted(
                    (r for r in g_timings if r["method"] == m and r["mode"] == "warm"),
                    key=lambda r: (int(r["seed"]), int(r["repeat"])),
                )
                d_cold = np.array([float(r["decision_ms"]) for r in m_cold]).reshape(n_seeds, repeats)
                d_warm = np.array([float(r["decision_ms"]) for r in m_warm]).reshape(n_seeds, repeats)
                ok = np.array([r["selected"] != "" for r in m_cold[::repeats]], dtype=bool)

                med_cold = np.median(d_cold, axis=1)
                max_cold = np.max(d_cold, axis=1)
                med_warm = np.median(d_warm, axis=1)
                max_warm = np.max(d_warm, axis=1)

                b_arr = np.asarray(budgets_ms, dtype=float)
                ind_med = (med_cold[:, None] <= b_arr[None, :]) & ok[:, None]
                ind_all = (max_cold[:, None] <= b_arr[None, :]) & ok[:, None]
                ind_calls = (d_cold[:, :, None] <= b_arr[None, None, :]) & ok[:, None, None]

                cold_med_ind[m] = ind_med
                cold_all_ind[m] = ind_all

                method_stats[m] = dict(
                    available_pools=int(ok.sum()),
                    certified_candidates=cand_counts[m],
                    cold_p50_ms=float(np.median(med_cold)),
                    cold_p95_ms=float(np.quantile(med_cold, 0.95)),
                    warm_p50_ms=float(np.median(med_warm)),
                    warm_p95_ms=float(np.quantile(med_warm, 0.95)),
                    full_build_p50_ms=build_p50[m],
                    full_build_p95_ms=build_p95[m],
                    cold_median_counts={str(b): int(ind_med[:, i].sum()) for i, b in enumerate(budgets_ms)},
                    cold_all_seven_counts={str(b): int(ind_all[:, i].sum()) for i, b in enumerate(budgets_ms)},
                    cold_per_call_counts={str(b): int(ind_calls[:, :, i].sum()) for i, b in enumerate(budgets_ms)},
                    cold_total_calls=int(n_seeds * repeats),
                    warm_median_count=int(((med_warm <= warm_budget_ms) & ok).sum()),
                    warm_all_seven_count=int(((max_warm <= warm_budget_ms) & ok).sum()),
                )

                if (gamma, rho) == gates[0]:
                    row = {"cohort": cohort, "method": m}
                    for i, b in enumerate(budgets_ms):
                        row[f"ms_{str(b).replace('.', 'p')}"] = int(ind_med[:, i].sum())
                    delivery_csv_rows.append(row)

            paired = {}
            for num_m in ("CM1", "CM2"):
                for den_m in ("TR-Shared", "TR-Block", "TR-Fast"):
                    key = f"{num_m}_minus_{den_m}"
                    paired[key] = {}
                    for i, b in enumerate(budgets_ms):
                        diff = cold_med_ind[num_m][:, i].astype(int) - cold_med_ind[den_m][:, i].astype(int)
                        ci = np.quantile(diff[sampled].mean(axis=1) * 100.0, [0.025, 0.975])
                        wins_num = int(np.sum(diff > 0))
                        wins_den = int(np.sum(diff < 0))
                        diff_all = cold_all_ind[num_m][:, i].astype(int) - cold_all_ind[den_m][:, i].astype(int)
                        ci_all = np.quantile(diff_all[sampled].mean(axis=1) * 100.0, [0.025, 0.975])
                        paired[key][str(b)] = dict(
                            median_pool_diff=int(diff.sum()),
                            median_pp_ci95=[round(float(ci[0]), 2), round(float(ci[1]), 2)],
                            wins_losses=[wins_num, wins_den],
                            sign_test_p=_binom_two_sided_p(wins_num, wins_den),
                            all_seven_pool_diff=int(diff_all.sum()),
                            all_seven_pp_ci95=[round(float(ci_all[0]), 2), round(float(ci_all[1]), 2)],
                        )
            out[cohort][gkey] = dict(methods=method_stats, paired_gains=paired)
    return out, delivery_csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=HERE / "outputs")
    args = parser.parse_args()

    protocol = json.loads((HERE / "shared_qr_protocol.json").read_text(encoding="utf-8"))
    repeats = int(protocol["repeats"])
    boot_seed = int(protocol["bootstrap_seed"])
    boot_reps = int(protocol["bootstrap_reps"])
    budgets = protocol["cold_budgets_ms"]
    warm_b = float(protocol["warm_budget_ms"])

    two_cell_summary, delivery_rows = summarize_suite(
        _read_csv(args.in_dir / "raw_timing.csv"),
        _read_csv(args.in_dir / "warm_setup_timing.csv"),
        _read_csv(args.in_dir / "candidate_audit.csv"),
        tuple(protocol["cohorts"].keys()),
        [tuple(g) for g in protocol["gates"]],
        budgets, warm_b, repeats, boot_seed, boot_reps,
    )

    scale_budgets = [0.25, 0.5, 1.0, 2.0, 4.0]
    scale_summary, _ = summarize_suite(
        _read_csv(args.in_dir / "scale_raw_timing.csv"),
        _read_csv(args.in_dir / "scale_warm_setup_timing.csv"),
        _read_csv(args.in_dir / "scale_candidate_audit.csv"),
        tuple(protocol["scaled_cohorts"].keys()),
        [tuple(g) for g in protocol["scale_gates"]],
        scale_budgets, warm_b, repeats, boot_seed, boot_reps,
    )

    with (args.in_dir / "shared_qr_cold_delivery.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=tuple(delivery_rows[0]))
        w.writeheader()
        w.writerows(delivery_rows)

    full = dict(two_cell=two_cell_summary, scaled=scale_summary)
    (args.in_dir / "summary.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")

    print("=== Two-Cell Primary Gate (0.5/0.30) ===")
    for c in ("primary", "confirmation"):
        ms = two_cell_summary[c]["0.5/0.30"]["methods"]
        print(f"\nCohort: {c}")
        for m in ("CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block"):
            d = ms[m]
            print(
                f"  {m:10s}: med_counts={d['cold_median_counts']} | "
                f"all7_0.5={d['cold_all_seven_counts']['0.5']} (calls={d['cold_per_call_counts']['0.5']}/700) | "
                f"all7_1.0={d['cold_all_seven_counts']['1.0']} | warm0.25={d['warm_median_count']} "
                f"(warm_p95={d['warm_p95_ms']:.3f}ms, build_p50={d['full_build_p50_ms']:.3f}ms)"
            )
        pg = two_cell_summary[c]["0.5/0.30"]["paired_gains"]
        for k in ("CM2_minus_TR-Shared", "CM2_minus_TR-Block", "CM1_minus_TR-Block"):
            print(f"  Gain {k} @0.5ms:", pg[k]["0.5"], "@1.0ms:", pg[k]["1.0"])

    print("\n=== Scaled Cohorts @ (2/0.20) and (1/0.30) ===")
    for s in ("M16_K3_N64", "M32_K4_N128"):
        for g in ("1/0.30", "2/0.20", "4/0.10", "4/0.20"):
            ms = scale_summary[s][g]["methods"]
            print(f"\n{s} gate {g}:")
            for m in ("CM1", "CM2", "TR-Fast", "TR-Shared", "TR-Block"):
                d = ms[m]
                print(
                    f"  {m:10s}: avail={d['available_pools']:2d} | med={d['cold_median_counts']} | "
                    f"all7_1ms={d['cold_all_seven_counts']['1.0']} all7_2ms={d['cold_all_seven_counts']['2.0']} | "
                    f"cold_p95={d['cold_p95_ms']:.3f}ms warm_p95={d['warm_p95_ms']:.3f}ms"
                )


if __name__ == "__main__":
    main()
