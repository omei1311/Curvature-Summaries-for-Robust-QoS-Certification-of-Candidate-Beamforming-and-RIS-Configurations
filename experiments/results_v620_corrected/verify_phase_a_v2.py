"""Phase A v2: corrected mathematical and implementation checks.

Corrections relative to V6.19:
  * A4 (TR no-contradiction) is checked INSIDE the envelope loop, for
    both joint and sep separately.
  * The report records the EXACT number of radii, branches, and checks
    performed (no inflated counts).
  * Adds the delta <= beta theorem check on every instance (proves
    alpha*delta and alpha*min(beta,delta) coincide).
  * No midpoint fallback for empty eta intervals: the conservative
    [0, kappa] fallback is counted; gross inconsistencies raise.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import certification_v611 as cert  # noqa: E402
import eittee_experiments as ee  # noqa: E402
import directional_bound_v2 as db  # noqa: E402

CFG = json.loads((ROOT / "configs" / "eittee_v611_protocol.json").read_text())
HERE = Path(__file__).resolve().parent
NOISE = CFG["noise_power"]
CELLS = CFG["confirmation"]["theta_cells"]
RADII = (0.02, 0.10, 0.18, 0.26, 0.34, 0.47, 0.60)  # exactly 7 radii
ENVELOPES = ("joint", "sep")


def instance_terms(b, h, C, gamma):
    p = float(np.vdot(b, b).real)
    v = (b / np.sqrt(p)).reshape(-1, 1)
    M = C @ C.conj().T
    g = (p * np.outer(v, v.conj()) - gamma * M) @ h
    s = complex(np.vdot(v, h))
    u = h - s * v
    d = C.conj().T @ v
    Bu = C.conj().T @ u
    return dict(eta=float(abs(np.vdot(v, g.reshape(-1, 1)))),
                cross=float(abs(np.vdot(d, Bu))),
                unorm=float(np.linalg.norm(u)))


def degenerate_unit_checks():
    out = []
    gamma, noise = 0.5, NOISE
    n = 6
    b = np.zeros((n, 1), complex)
    b[0] = np.sqrt(3.0)
    v = b / np.sqrt(3.0)
    C_a0 = np.zeros((n, 2), complex)
    C_a0[1, 0] = 0.8
    C_a0[2, 1] = 0.6
    h_a0 = (v + 0.4 * np.eye(n)[3:4].T).reshape(-1, 1)
    six = cert.fast_six(b, h_a0, C_a0)
    H = float(np.linalg.norm(h_a0))
    kappa = cert.kappa_value(b, h_a0, C_a0, gamma)
    lo, hi = db.eta_interval(six, H, kappa, gamma)
    out.append(("alpha=0 interval", lo <= hi))
    C_d0 = np.zeros((n, 1), complex)
    C_d0[0, 0] = 0.9
    h_d0 = (v + 0.3 * np.eye(n)[1:2].T).reshape(-1, 1)
    six = cert.fast_six(b, h_d0, C_d0)
    H = float(np.linalg.norm(h_d0))
    kappa = cert.kappa_value(b, h_d0, C_d0, gamma)
    lo, hi = db.eta_interval(six, H, kappa, gamma)
    out.append(("delta=0 interval", lo <= hi))
    h_Ha = v.copy()
    six = cert.fast_six(b, h_Ha, C_a0)
    H = float(np.linalg.norm(h_Ha))
    kappa = cert.kappa_value(b, h_Ha, C_a0, gamma)
    lo, hi = db.eta_interval(six, H, kappa, gamma)
    out.append(("H=a interval", lo <= hi))
    try:
        db.eta_interval((2.0, 1.0, 0.5, 0.0, 0.8, 1.0), 1.2, 0.7, 0.5)
        out.append(("gross inconsistency raises", False))
    except ValueError:
        out.append(("gross inconsistency raises", True))
    out.append(("D kappa=0", abs(float(db.d_value(0.3, 0.4, 0.0, 0.0, 0.0))) < 1e-15))
    out.append(("D x=y=0", float(db.d_value(0.0, 0.0, 1.5, 0.2, 0.9)) == 0.0))
    return out


def main(seeds):
    results = Counter()
    failures = []
    delta_le_beta_min_gap = np.inf
    for seed in seeds:
        cands = ee.candidates(seed, CFG["base_network"], CFG)
        for gamma in CFG["confirmation"]["gammas"]:
            for ci, cand in enumerate(cands):
                for ui, (b, h, C) in enumerate(cand["users"]):
                    six = cert.fast_six(b, h, C)
                    H = float(np.linalg.norm(h))
                    kappa = cert.kappa_value(b, h, C, gamma)
                    p, a, I0, alpha, beta, beta0 = six
                    # theorem: delta <= beta (hence alpha*min(beta,delta)=alpha*delta)
                    delta = np.sqrt(max(0.0, beta0 * beta0 - alpha * alpha))
                    delta_le_beta_min_gap = min(delta_le_beta_min_gap, beta - delta)
                    results["delta_le_beta"] += 1
                    if beta - delta < -1e-12:
                        failures.append(("theorem-delta<=beta", seed, gamma,
                                         ci, ui, beta, delta))
                    t = instance_terms(b, h, C, gamma)
                    # A1: eta containment (conservative alpha*delta form)
                    lo, hi = db.eta_interval(six, H, kappa, gamma)
                    if not (lo - 1e-9 <= t["eta"] <= hi + 1e-9):
                        failures.append(("A1-eta", seed, gamma, ci, ui,
                                         lo, t["eta"], hi))
                    results["A1_eta"] += 1
                    # A2: cross bound alpha*delta*||u||
                    if t["cross"] > alpha * delta * t["unorm"] * (1 + 1e-9) + 1e-12:
                        failures.append(("A2-cross", seed, gamma, ci, ui,
                                         t["cross"], alpha * delta * t["unorm"]))
                    results["A2_cross"] += 1
                    # A3/A4: per envelope, TR comparison inside the loop
                    cache = cert.build_lowrank_cache(b, h, C, gamma, NOISE)
                    for rho in RADII:
                        r = float(rho * H)
                        lq = cert.lquad_lb(six, kappa, r, gamma, NOISE)
                        tru = cert.tr_bounds(cache, r)["upper"]
                        for env in ENVELOPES:
                            ldir = db.l_dir_lb(six, H, kappa, r, gamma, NOISE,
                                               cells=CELLS, envelope=env)
                            if ldir < lq - 1e-9:
                                failures.append(("A3-below-Lquad", seed, gamma,
                                                 ci, ui, env, rho, ldir, lq))
                            results["A3_Ldir_ge_Lquad"] += 1
                            if ldir > tru + 1e-6 * max(1.0, abs(tru)):
                                failures.append(("A4-above-TR", seed, gamma,
                                                 ci, ui, env, rho, ldir, tru))
                            results["A4_below_TR_upper"] += 1
                    # A5: continuous endpoint vs exact root upper endpoint
                    root = cert.exact_radius(cache, six, H, gamma, NOISE,
                                             dict(rho_max=1.0,
                                                  exact_rho_bracket_tolerance=1e-5,
                                                  exact_multiplier_relative_tolerance=1e-12))
                    for env in ENVELOPES:
                        m0 = db.l_dir_lb(six, H, kappa, 0.0, gamma, NOISE,
                                         cells=CELLS, envelope=env)
                        from summary_clients import tau_summary
                        if m0 - tau_summary(p, a, I0, beta0, gamma, NOISE, 0.0) <= 0.0:
                            rho_c, anyc = 0.0, False
                        else:
                            lo_c, hi_c = 0.0, 1.0
                            def margin(x):
                                return (db.l_dir_lb(six, H, kappa, x * H, gamma,
                                                    NOISE, cells=CELLS,
                                                    envelope=env)
                                        - tau_summary(p, a, I0, beta0, gamma,
                                                      NOISE, x * H))
                            if margin(1.0) > 0.0:
                                lo_c = 1.0
                            else:
                                while hi_c - lo_c > 1e-7:
                                    mid = 0.5 * (lo_c + hi_c)
                                    if margin(mid) > 0.0:
                                        lo_c = mid
                                    else:
                                        hi_c = mid
                            rho_c, anyc = lo_c, True
                        if anyc and rho_c > root["upper"] + 1e-9:
                            failures.append(("A5-endpoint", seed, gamma, ci, ui,
                                             env, rho_c, root["upper"]))
                        results["A5_endpoint"] += 1
                    # A6: margin nonincreasing on a 21-point grid (joint only)
                    from summary_clients import tau_summary
                    ms = []
                    for rho in np.linspace(0.0, 1.0, 21):
                        ms.append(db.l_dir_lb(six, H, kappa, float(rho) * H,
                                              gamma, NOISE, cells=CELLS,
                                              envelope="joint")
                                  - tau_summary(p, a, I0, beta0, gamma, NOISE,
                                                float(rho) * H))
                    if any(ms[i] < ms[i + 1] - 1e-10 for i in range(20)):
                        failures.append(("A6-monotone", seed, gamma, ci, ui))
                    results["A6_monotone_21pt"] += 1
        print(f"seed {seed}: checks={sum(results.values())} "
              f"failures={len(failures)}", flush=True)
    for name, ok in degenerate_unit_checks():
        results[f"degenerate_{name}"] = 1
        if not ok:
            failures.append(("degenerate", name))
    n_inst = results["delta_le_beta"]
    report = dict(
        status="PASS" if not failures else "FAIL",
        instances=n_inst,
        exact_check_counts=dict(
            delta_le_beta=results["delta_le_beta"],
            eta_containment=results["A1_eta"],
            cross_bound=results["A2_cross"],
            Ldir_ge_Lquad=f"{results['A3_Ldir_ge_Lquad']} "
                          f"(= {n_inst} instances x {len(RADII)} radii x "
                          f"{len(ENVELOPES)} envelopes)",
            below_TR_upper=f"{results['A4_below_TR_upper']} "
                           f"(= {n_inst} x {len(RADII)} x {len(ENVELOPES)})",
            endpoint_safety=results["A5_endpoint"],
            monotone_21pt=results["A6_monotone_21pt"],
            radii_checked=list(RADII),
            envelopes=ENVELOPES),
        delta_le_beta_min_gap=float(delta_le_beta_min_gap),
        eta_interval_fallbacks=db.FALLBACKS["eta_interval"],
        n_failures=len(failures), failures=failures[:40])
    (HERE / "phase_a_v2_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items()
                      if k != "failures"}, indent=1))
    if failures:
        print("FIRST FAILURES:")
        for f in failures[:10]:
            print(f)
    return 0 if not failures else 1


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "full"
    seeds = CFG["seeds"][:5] if which == "debug" else CFG["seeds"]
    raise SystemExit(main(seeds))
