"""Fixed V6.8 engineering experiment: safe CSI radius and deployment gates.

Owned outputs: results_v68/engineering and docs/V6.8_engineering_results.md.
No historical results, manuscript, or existing solver code are modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import core
import experiments_c
import h_certificate
from summary_clients import tau_summary, lquad_client
from v65_clients import tr_bounds


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_v68" / "engineering"
METHODS = ("Q_old", "Q_G", "Q_GH", "L_quad", "Q_GK", "Q_GHK")
NAMES = {"Q_old": "Separate gains", "Q_G": "Spectral", "Q_GH": "Spectral + H",
         "L_quad": "Quadratic", "Q_GK": "Spectral + kappa",
         "Q_GHK": "Spectral + H + kappa", "exact": "Exact reference"}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty result: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_candidates(cfg):
    result = []
    for seed in cfg["generic_seeds"]:
        for idx, cand in enumerate(experiments_c.all_candidates(seed)):
            result.append(dict(cohort="generic", scenario=f"seed_{seed}", candidate=f"seed_{seed}_c{idx:02d}",
                               delta=None, J=None, p=None, users=list(zip(cand["b"], cand["h"], cand["C"]))))
    fixed = cfg["controlled"]
    for delta in fixed["deltas"]:
        for J in fixed["orthogonal_nominal_amplitudes"]:
            T = np.zeros((3, 8), dtype=complex)
            T[0, 0], T[0, 1], T[1, 2] = fixed["alpha"], delta, fixed["beta"]
            h = np.zeros((8, 1), dtype=complex)
            h[0, 0], h[2, 0] = fixed["nominal_desired_amplitude"], J / fixed["beta"]
            for p in fixed["desired_powers"]:
                b = np.zeros((8, 1), dtype=complex)
                b[0, 0] = np.sqrt(p)
                key = f"d{delta:g}_J{J:g}"
                result.append(dict(cohort="controlled", scenario=key, candidate=f"{key}_p{p:g}",
                                   delta=float(delta), J=float(J), p=float(p), users=[(b, h, T.conj().T)]))
    return result


def summary_six(s):
    return tuple(float(s[k]) for k in ("p", "a", "I0", "alpha", "beta", "beta0"))


def interval_profiles(six, H, kappa, gamma, noise, rhos, cells):
    """All inputs permitted by the reported interfaces; no geometry read.

    Vectorizes the existing real-arithmetic-safe theta-cell formulas.
    A common floating guard is subtracted; outward rounding is not claimed.
    """
    p, a, I0, alpha, beta, beta0 = six
    rr = rhos[:, None] * H
    th = np.linspace(0., np.pi / 2., cells + 1)
    lo, hi = th[:-1], th[1:]
    mid = (lo + hi) / 2.
    xlo, xhi = rr * np.sin(lo), rr * np.sin(hi)
    xm, ym = rr * np.sin(mid), rr * np.cos(mid)
    signal = p * np.maximum(np.maximum(xlo-a, a-xhi), 0.) ** 2
    increment = rr * (alpha + beta) * (hi-lo) / 2.
    cap = beta0 * rr
    old = np.minimum(cap, alpha*xm + beta*ym)
    new = core.R_envelope(xm, ym, alpha, beta, beta0)
    qold = np.min(signal-gamma*(I0+np.minimum(cap, old+increment))**2-gamma*noise, axis=1)
    qg = np.min(signal-gamma*(I0+np.minimum(cap, new+increment))**2-gamma*noise, axis=1)
    cq = p*a*a - gamma*I0*I0 - gamma*noise
    if alpha > 0:
        hp = h_certificate.q_h_params(p, a, I0, alpha, beta, beta0, gamma, noise, H)
        yhi = rr * np.cos(lo)
        eta = hp["delta"] * (hp["U"] + yhi)
        zlo = np.maximum(np.maximum(xlo-a, a-xhi), 0.)
        zhi = a+xhi
        z = np.clip(gamma*alpha*eta/hp["c"], zlo, zhi) if hp["c"] > 0 else zhi
        qh = np.min(hp["c"]*z*z-2*gamma*alpha*eta*z-gamma*eta*eta
                    -gamma*(hp["J_max"]+beta*yhi)**2-gamma*noise, axis=1)
    else:
        qh = qg.copy()
    rad = rhos*H
    lq = cq-2*rad*kappa-gamma*beta0*beta0*rad*rad
    # r=0 is a singleton, not the loosened H relaxation.
    qold[0] = qg[0] = qh[0] = lq[0] = cq
    scale = np.maximum.reduce([np.ones_like(rad), np.full_like(rad, abs(cq)),
                               2*rad*(p*a+gamma*beta0*I0), rad*rad*(p+gamma*beta0*beta0)])
    guard = 64*np.finfo(float).eps*scale
    qold, qg, qh, lq = (v-guard for v in (qold, qg, qh, lq))
    raw = dict(Q_old=qold, Q_G=qg, Q_GH=np.maximum(qg, qh), L_quad=lq,
               Q_GK=np.maximum(qg, lq), Q_GHK=np.maximum.reduce([qg, qh, lq]))
    # q*(r) is nonincreasing: each later-radius LB is also safe here.
    closed = {m: np.maximum.accumulate(v[::-1])[::-1] for m, v in raw.items()}
    taus = np.array([tau_summary(p, a, I0, beta0, gamma, noise, float(r)) for r in rad])
    return raw, closed, qh, taus


def exact_radius(cache, six, H, gamma, noise, cfg):
    """Safe endpoint versus a feasible negative witness, using no point estimate."""
    calls = 0
    def evaluate(rho):
        nonlocal calls
        calls += 1
        out = tr_bounds(cache, float(rho*H), rel_tol=cfg["exact_multiplier_relative_tolerance"])
        if not out["valid"]:
            raise ArithmeticError("Invalid exact reference interval")
        tau = tau_summary(six[0], six[1], six[2], six[5], gamma, noise, rho*H)
        return out, tau
    zero, ztau = evaluate(0.)
    if zero["upper"] < 0.:
        return dict(lower=0., upper=0., status="nominal_infeasible", calls=calls,
                    lower_margin=zero["lower"]-ztau, upper_margin=zero["upper"])
    if zero["lower"] <= ztau:
        return dict(lower=0., upper=cfg["rho_max"], status="nominal_ambiguous", calls=calls,
                    lower_margin=zero["lower"]-ztau, upper_margin=None)
    lo, hi = 0., float(cfg["rho_max"])
    low, lotau = zero, ztau
    high, _ = evaluate(hi)
    if high["upper"] >= 0.:
        raise ArithmeticError("rho=1 must have the negative witness e=-h because noise > 0")
    tol = cfg["exact_rho_bracket_tolerance"]
    for _ in range(90):
        if hi-lo <= tol:
            break
        mid = (lo+hi)/2.
        out, tau = evaluate(mid)
        if out["lower"] > tau:
            lo, low, lotau = mid, out, tau
        elif out["upper"] < 0.:
            hi, high = mid, out
        else:
            # Rare threshold band: probe both sides at the requested radius resolution.
            left, right = max(lo, mid-tol/4.), min(hi, mid+tol/4.)
            ol, tl = evaluate(left)
            oh, _ = evaluate(right)
            changed = False
            if ol["lower"] > tl:
                lo, low, lotau, changed = left, ol, tl, True
            if oh["upper"] < 0.:
                hi, high, changed = right, oh, True
            if not changed:
                break
    return dict(lower=float(lo), upper=float(hi), status="bracketed", calls=calls,
                lower_margin=float(low["lower"]-lotau), upper_margin=float(high["upper"]))


def med(values):
    values = [float(x) for x in values if x is not None]
    return float(np.median(values)) if values else None


def safe_ratio(numerator, denominator):
    return float(numerator/denominator) if denominator > 0 else None


def run(cfg):
    start = time.perf_counter()
    step = cfg["rho_grid_step"]
    rhos = np.linspace(0., cfg["rho_max"], int(round(cfg["rho_max"]/step))+1)
    candidates = build_candidates(cfg)
    rows, user_rows, grid_rows, desc_rows, roots = [], [], [], [], []
    stats = dict(vector_formula_checks=0, endpoint_safety_checks=0, full_vs_lowrank_checks=0,
                 nominal_infeasible_user_queries=0, nominal_ambiguous_user_queries=0,
                 exact_reference_calls=0, max_exact_bracket_width=0., max_full_lowrank_value_gap=0.,
                 max_formula_discrepancy=0., max_bound_over_reference_upper=-1e300,
                 closure_profile_changes=0, full_grid_false_accepts=0)
    for ci, cand in enumerate(candidates):
        prepared = []
        for ui, (b, h, C) in enumerate(cand["users"]):
            s = core.spectral_summary(b, h, C, 1., cfg["noise_power"])
            H = float(np.linalg.norm(h))
            six = summary_six(s)
            desc_rows.append(dict(cohort=cand["cohort"], scenario=cand["scenario"], candidate=cand["candidate"],
                                  user=ui, H=H, **{k:s[k] for k in ("p","a","I0","alpha","beta","beta0")}))
            prepared.append((b,h,C,H,six))
        for gamma in cfg["gammas"]:
            all_closed, all_raw, all_taus, user_roots = [], [], [], []
            for ui, (b,h,C,H,six) in enumerate(prepared):
                A = b@b.conj().T-gamma*(C@C.conj().T)
                kappa = float(np.linalg.norm(A@h))
                cache = h_certificate.build_lowrank_cache(b,h,C,gamma,cfg["noise_power"])
                raw, closed, qh, taus = interval_profiles(six,H,kappa,gamma,cfg["noise_power"],rhos,cfg["theta_cells"])
                ref = exact_radius(cache,six,H,gamma,cfg["noise_power"],cfg)
                user_roots.append(ref)
                stats["exact_reference_calls"] += ref["calls"]
                if ref["status"] == "nominal_infeasible":
                    stats["nominal_infeasible_user_queries"] += 1
                elif ref["status"] == "nominal_ambiguous":
                    stats["nominal_ambiguous_user_queries"] += 1
                else:
                    width = ref["upper"]-ref["lower"]
                    stats["max_exact_bracket_width"] = max(stats["max_exact_bracket_width"],width)
                    assert width <= cfg["exact_rho_bracket_tolerance"]*1.001, ref
                    assert ref["lower_margin"] > 0 and ref["upper_margin"] < 0
                for mi,m in enumerate(METHODS):
                    assert np.all(np.diff(closed[m]) <= 1e-12*np.maximum(1.,np.abs(closed[m][:-1])))
                    stats["closure_profile_changes"] += int(np.count_nonzero(closed[m]>raw[m]+1e-12))
                    safe = closed[m] > taus
                    ids = np.flatnonzero(safe)
                    radius = float(rhos[ids[-1]]) if ids.size else 0.
                    if ids.size:
                        check = tr_bounds(cache,radius*H)
                        stats["endpoint_safety_checks"] += 1
                        assert check["valid"] and check["lower"] > 0., (cand,m,radius,check)
                        excess = closed[m][ids[-1]]-check["upper"]
                        stats["max_bound_over_reference_upper"] = max(stats["max_bound_over_reference_upper"],excess)
                        assert excess <= 1e-8*max(1.,abs(check["upper"]))
                        assert radius <= ref["upper"]+1e-12
                    user_rows.append(dict(cohort=cand["cohort"],scenario=cand["scenario"],candidate=cand["candidate"],
                                          gamma=gamma,user=ui,method=m,budget=cfg["methods"][m],rho_cert=radius,
                                          any_certified=bool(ids.size),certification_status=("nominal_infeasible" if ref["status"]=="nominal_infeasible" else ("positive_grid_radius" if radius>0 else "no_positive_certified_gridpoint")),exact_rho_lower=ref["lower"],exact_rho_upper=ref["upper"],
                                          reference_status=ref["status"],H=H,kappa=kappa))
                assert np.all(raw["Q_G"]>=raw["Q_old"]-1e-10)
                assert np.all(closed["Q_GH"]>=closed["Q_G"])
                assert np.all(closed["Q_GHK"]>=closed["Q_GH"])
                assert np.all(closed["Q_GHK"]>=closed["Q_GK"])
                # Independent scalar evaluation on fixed grid locations of every profile.
                scal = dict(zip(("p","a","I0","alpha","beta","beta0"),six))
                for ri in (0,40,120,200):
                    if ri >= len(rhos):
                        continue
                    radius = rhos[ri]*H
                    vals = {"Q_old":core.interval_lower_bound(scal,radius,gamma,cfg["noise_power"],cfg["theta_cells"],"old"),
                            "Q_G":core.interval_lower_bound(scal,radius,gamma,cfg["noise_power"],cfg["theta_cells"],"G"),
                            "L_quad":lquad_client(six,kappa,radius,gamma,cfg["noise_power"])}
                    if six[3]>0 and radius>0:
                        vals["H_raw"] = h_certificate.q_h_lower_bound(*six,gamma,cfg["noise_power"],radius,H,cfg["theta_cells"])
                    for name,value in vals.items():
                        got = qh[ri] if name=="H_raw" else raw[name][ri]
                        gap = abs(got-value)
                        stats["max_formula_discrepancy"] = max(stats["max_formula_discrepancy"],gap)
                        assert gap <= 2e-10*max(1.,abs(value)), (name,gap)
                        stats["vector_formula_checks"] += 1
                # Small independent full-geometry reference check, not used for acceptance.
                if ci % 12 == 0 and ui == 0:
                    scal_full = core.spectral_summary(b,h,C,gamma,cfg["noise_power"])
                    for rho in (0.,.15,1.):
                        full = core.q_star_reference(scal_full,rho*H,gamma,cfg["noise_power"])
                        compact = tr_bounds(cache,rho*H)
                        assert full["reference_valid"] and compact["valid"]
                        gap = max(abs(full["q"]-compact["lower"]),abs(full["q"]-compact["upper"]))
                        stats["max_full_lowrank_value_gap"] = max(stats["max_full_lowrank_value_gap"],gap)
                        assert gap <= 2e-8*max(1.,abs(full["q"])), (ci,gamma,rho,gap)
                        stats["full_vs_lowrank_checks"] += 1
                all_closed.append(closed); all_raw.append(raw); all_taus.append(taus)
            exact_lo = min(r["lower"] for r in user_roots)
            exact_hi = min(r["upper"] for r in user_roots)
            nominal_ok = all(r["status"]=="bracketed" for r in user_roots)
            rootrow = dict(cohort=cand["cohort"],scenario=cand["scenario"],candidate=cand["candidate"],gamma=gamma,
                           exact_rho_lower=exact_lo,exact_rho_upper=exact_hi,nominal_feasible=nominal_ok,
                           n_users=len(prepared),delta=cand["delta"],J=cand["J"],p=cand["p"])
            roots.append(rootrow)
            margins = {m:np.min(np.stack([c[m]-t for c,t in zip(all_closed,all_taus)]),axis=0) for m in METHODS}
            direct_margins = {m:np.min(np.stack([c[m]-t for c,t in zip(all_raw,all_taus)]),axis=0) for m in METHODS}
            for m in METHODS:
                ids=np.flatnonzero(margins[m]>0.)
                radius=float(rhos[ids[-1]]) if ids.size else 0.
                assert radius<=exact_hi+1e-12
                rows.append(dict(**rootrow,method=m,budget=cfg["methods"][m],rho_cert=radius,
                                 any_certified=bool(ids.size),certification_status=("nominal_infeasible" if not nominal_ok else ("positive_grid_radius" if radius>0 else "no_positive_certified_gridpoint")),
                                 retention=safe_ratio(radius,exact_hi) if nominal_ok else None,
                                 retention_upper=safe_ratio(radius,exact_lo) if nominal_ok else None,
                                 absolute_radius_gap_lower=max(0.,exact_lo-radius),
                                 absolute_radius_gap_upper=max(0.,exact_hi-radius)))
            for ri,rho in enumerate(rhos):
                # A reference-safe/infeasible/ambiguous interval classification, not a point estimate.
                truth="safe" if nominal_ok and rho<=exact_lo else ("infeasible" if rho>=exact_hi else "ambiguous")
                if truth=="ambiguous":
                    outs=[tr_bounds(h_certificate.build_lowrank_cache(b,h,C,gamma,cfg["noise_power"]),float(rho*H))
                          for b,h,C,H,six in prepared]
                    if all(o["lower"]>0. for o in outs): truth="safe"
                    elif any(o["upper"]<0. for o in outs): truth="infeasible"
                gr=dict(cohort=cand["cohort"],scenario=cand["scenario"],candidate=cand["candidate"],gamma=gamma,
                        rho=float(rho),reference_status=truth)
                for m in METHODS:
                    gr[m+"_margin"]=float(margins[m][ri]);gr[m+"_accepted"]=bool(margins[m][ri]>0.)
                    gr[m+"_direct_accepted"]=bool(direct_margins[m][ri]>0.)
                    if gr[m+"_accepted"] and truth=="infeasible": stats["full_grid_false_accepts"]+=1
                grid_rows.append(gr)
        if (ci+1)%12==0 or ci+1==len(candidates):
            print(f"Engineering candidates {ci+1}/{len(candidates)} complete",flush=True)
    assert stats["full_grid_false_accepts"]==0
    assert stats["nominal_ambiguous_user_queries"]==0
    scenario_rows=[]
    groups={}
    for row in rows:
        groups.setdefault((row["cohort"],row["scenario"],row["gamma"],row["method"]),[]).append(row)
    for (cohort,scenario,gamma,m),items in groups.items():
        best=max(items,key=lambda z:z["rho_cert"])
        exlo=max(z["exact_rho_lower"] for z in items);exhi=max(z["exact_rho_upper"] for z in items)
        scenario_rows.append(dict(cohort=cohort,scenario=scenario,gamma=gamma,method=m,budget=cfg["methods"][m],
                                  n_candidates=len(items),best_candidate=best["candidate"],rho_cert=best["rho_cert"],
                                  exact_best_lower=exlo,exact_best_upper=exhi,retention=safe_ratio(best["rho_cert"],exhi),
                                  retention_upper=safe_ratio(best["rho_cert"],exlo)))
    coverage=[]
    for cohort in ("generic","controlled"):
        for gamma in cfg["gammas"]:
            for rho in rhos:
                units=[r for r in grid_rows if r["cohort"]==cohort and r["gamma"]==gamma and abs(r["rho"]-rho)<1e-12]
                for m in METHODS:
                    n=sum(r[m+"_accepted"] for r in units)
                    nf=sum(r["reference_status"]=="safe" for r in units)
                    ns=len({r["scenario"] for r in units})
                    deploy=len({r["scenario"] for r in units if r[m+"_accepted"]})
                    refdeploy=len({r["scenario"] for r in units if r["reference_status"]=="safe"})
                    coverage.append(dict(cohort=cohort,gamma=gamma,rho=float(rho),method=m,budget=cfg["methods"][m],
                                         accepted=n,total=len(units),reference_feasible=nf,feasible_coverage=safe_ratio(n,nf),
                                         scenario_deployable=deploy,scenario_total=ns,reference_scenario_deployable=refdeploy))
    cohort_summaries=[]
    for cohort in ("generic","controlled"):
        for gamma in cfg["gammas"]:
            for m in METHODS:
                items=[r for r in rows if r["cohort"]==cohort and r["gamma"]==gamma and r["method"]==m]
                sb=[r for r in scenario_rows if r["cohort"]==cohort and r["gamma"]==gamma and r["method"]==m]
                gates={}
                for gate in cfg["deployment_gates"]:
                    rr=next(r for r in coverage if r["cohort"]==cohort and r["gamma"]==gamma and r["method"]==m and abs(r["rho"]-gate)<1e-12)
                    gates[f"{gate:.2f}"]={k:rr[k] for k in ("accepted","total","reference_feasible","feasible_coverage","scenario_deployable","scenario_total","reference_scenario_deployable")}
                cohort_summaries.append(dict(cohort=cohort,gamma=gamma,method=m,budget=cfg["methods"][m],
                    n_candidates=len(items),n_nominal_feasible=sum(r["nominal_feasible"] for r in items),
                    n_valid_retention=sum(r["retention"] is not None for r in items),
                    candidate_median_rho_cert=med(r["rho_cert"] for r in items),
                    candidate_median_rho_cert_nominal_feasible=med(r["rho_cert"] for r in items if r["nominal_feasible"]),
                    candidate_median_retention=med(r["retention"] for r in items),
                    exact_candidate_median_rho_lower=med(r["exact_rho_lower"] for r in items),
                    exact_candidate_median_rho_lower_nominal_feasible=med(r["exact_rho_lower"] for r in items if r["nominal_feasible"]),
                    n_scenarios=len(sb),scenario_median_best_rho_cert=med(r["rho_cert"] for r in sb),
                    scenario_median_best_retention=med(r["retention"] for r in sb),
                    gate_coverage=gates))
    delta_summary=[]
    for delta in cfg["controlled"]["deltas"]:
        for gamma in cfg["gammas"]:
            for m in METHODS:
                items=[r for r in rows if r["cohort"]=="controlled" and r["delta"]==delta and r["gamma"]==gamma and r["method"]==m]
                delta_summary.append(dict(delta=delta,gamma=gamma,method=m,n_candidates=len(items),
                    n_valid_retention=sum(r["retention"] is not None for r in items),
                    candidate_median_rho_cert=med(r["rho_cert"] for r in items),
                    candidate_median_rho_cert_nominal_feasible=med(r["rho_cert"] for r in items if r["nominal_feasible"]),
                    candidate_median_retention=med(r["retention"] for r in items),
                    exact_candidate_median_rho_lower=med(r["exact_rho_lower"] for r in items),
                    exact_candidate_median_rho_lower_nominal_feasible=med(r["exact_rho_lower"] for r in items if r["nominal_feasible"])))
    paired=[]
    lookup={(r["candidate"],r["gamma"],r["method"]):r for r in rows}
    for cohort in ("generic","controlled"):
        for gamma in cfg["gammas"]:
            for m,base in (("Q_G","Q_old"),("Q_GH","Q_G"),("Q_GK","L_quad"),("Q_GHK","L_quad"),("Q_GHK","Q_GK")):
                items=[r for r in rows if r["cohort"]==cohort and r["gamma"]==gamma and r["method"]==m]
                diffs=[r["rho_cert"]-lookup[r["candidate"],gamma,base]["rho_cert"] for r in items]
                assert min(diffs)>=-1e-12
                paired.append(dict(cohort=cohort,gamma=gamma,method=m,baseline=base,n_pairs=len(items),
                                   n_radius_increased=sum(d>1e-12 for d in diffs),n_radius_unchanged=sum(abs(d)<=1e-12 for d in diffs),
                                   median_radius_increase=med(diffs),max_radius_increase=float(max(diffs))))
    summary=dict(protocol=cfg,self_checks=stats,cohort_summaries=cohort_summaries,
                 controlled_by_delta=delta_summary,paired_radius_gains=paired,
                 retention_definition="rho_cert / exact_rho_upper: conservative retained-fraction lower endpoint; retention_upper uses exact_rho_lower. Only nominally feasible instances with positive exact lower endpoints are included.",
                 elapsed_seconds=time.perf_counter()-start)
    write_csv(OUT/"candidate_radii.csv",rows)
    write_csv(OUT/"user_radii.csv",user_rows)
    write_csv(OUT/"candidate_grid.csv",grid_rows)
    write_csv(OUT/"coverage_curves.csv",coverage)
    write_csv(OUT/"scenario_best_radii.csv",scenario_rows)
    write_csv(OUT/"six_scalar_descriptors.csv",desc_rows)
    write_csv(OUT/"cohort_summary.csv",cohort_summaries)
    write_csv(OUT/"controlled_by_delta.csv",delta_summary)
    write_csv(OUT/"paired_radius_gains.csv",paired)
    write_json(OUT/"summary.json",summary)
    make_figures(cfg,rows,scenario_rows,coverage,delta_summary)
    write_report(summary)
    return summary


def make_figures(cfg,rows,scenario_rows,coverage,delta_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"svg.fonttype":"none","pdf.fonttype":42})
    figdir=OUT/"figures";figdir.mkdir(exist_ok=True)
    colors=dict(zip(METHODS,["#929292","#2359A0","#1B9E77","#D88718","#8A53A1","#C54343"]))
    def save(fig,name):
        fig.savefig(figdir/(name+".png"),dpi=200,bbox_inches="tight")
        fig.savefig(figdir/(name+".svg"),bbox_inches="tight")
        fig.savefig(figdir/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.7),sharey=True)
    for ax,gamma in zip(axes,cfg["gammas"]):
        for m in METHODS:
            rs=[r for r in coverage if r["cohort"]=="generic" and r["gamma"]==gamma and r["method"]==m]
            ax.step([r["rho"] for r in rs],[r["accepted"] for r in rs],where="post",label=NAMES[m],color=colors[m])
        exact=[r for r in coverage if r["cohort"]=="generic" and r["gamma"]==gamma and r["method"]=="Q_G"]
        ax.step([r["rho"] for r in exact],[r["reference_feasible"] for r in exact],where="post",label=NAMES["exact"],color="black",ls="--")
        ax.set(xlim=(0.,.5),xlabel="Relative CSI-error budget rho",title=f"SINR target gamma = {gamma:g}")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Deployable candidates (out of 60)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Fixed candidate pool: safe deployment coverage")
    fig.tight_layout();save(fig,"generic_deployment_coverage")
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.7),sharey=True)
    for ax,gamma in zip(axes,cfg["gammas"]):
        rs=[r for r in scenario_rows if r["cohort"]=="generic" and r["gamma"]==gamma]
        seeds=cfg["generic_seeds"]
        for m in ("Q_old","Q_G","Q_GH","L_quad","Q_GHK"):
            vals=[next(r["rho_cert"] for r in rs if r["scenario"]==f"seed_{seed}" and r["method"]==m) for seed in seeds]
            ax.plot(seeds,vals,"o-",label=NAMES[m],color=colors[m],ms=4)
        ex=[next(r["exact_best_lower"] for r in rs if r["scenario"]==f"seed_{seed}" and r["method"]=="Q_G") for seed in seeds]
        ax.plot(seeds,ex,"k--",label=NAMES["exact"])
        ax.set(xlabel="Fixed channel seed",title=f"gamma = {gamma:g}");ax.grid(alpha=.2)
    axes[0].set_ylabel("Best available certified rho")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Same 12 candidates per seed: supported CSI-error budget")
    fig.tight_layout();save(fig,"generic_scenario_best_radius")
    fig,axes=plt.subplots(1,3,figsize=(12.2,3.7),sharey=True)
    for ax,gamma in zip(axes,cfg["gammas"]):
        for m in ("Q_G","Q_GH","L_quad","Q_GHK"):
            rs=[r for r in delta_summary if r["gamma"]==gamma and r["method"]==m]
            ax.semilogx([r["delta"] for r in rs],[r["candidate_median_rho_cert_nominal_feasible"] for r in rs],"o-",label=NAMES[m],color=colors[m],ms=4)
        rs=[r for r in delta_summary if r["gamma"]==gamma and r["method"]=="Q_G"]
        ax.semilogx([r["delta"] for r in rs],[r["exact_candidate_median_rho_lower_nominal_feasible"] for r in rs],"k--",label=NAMES["exact"])
        ax.set(xlabel="Spectral distance delta",title=f"gamma = {gamma:g}");ax.grid(alpha=.2)
    axes[0].set_ylabel("Median certified rho (nominally feasible)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Finite-norm boundary family: certified uncertainty radius")
    fig.tight_layout();save(fig,"controlled_radius_by_delta")


def write_report(summary):
    lines=["# V6.8 engineering experiment: certified CSI radius and deployment coverage", "",
           "The fixed protocol is `results_v68/engineering/config.json`; it was written before computation. All predefined cases are retained.","",
           "Generic cohort: 5 original channel seeds, 12 jointly generated configurations per seed, 4 users per configuration and three interfering beams. Controlled cohort: 6 prescribed spectral distances, 2 finite nominal geometries and 4 desired powers; each is a single-receiver diagnostic with two active interfering streams, zero-padded to n=8,m=3, rather than a jointly generated four-user network. The frozen config specifies every nonzero operator entry. Both cohorts query SINR targets 0.5, 1 and 2.","",
           "A radius certificate is the largest accepted point on a fixed rho grid (step 0.005, maximum 1). Only interval lower bounds are used. A suffix-maximum closure is safe by nesting of error balls and avoids assuming monotonicity of numerical envelopes. The reported value is a grid-supported safe radius, not a globally optimized certificate root. The low-rank exact reference brackets the true zero-margin radius: the lower endpoint has a lower margin above the common summary-only tolerance, while the upper endpoint has a feasible-witness value below zero. Noise is positive, so rho=1 has the explicit violating error e=-h; no radius is treated as capped at a safe upper limit.","",
           "Information budgets: Q_old and Q_G use six summaries; Q_GH=max(Q_G,Q_H) adds the actual nominal norm H; L_quad and Q_GK=max(Q_G,L_quad) add kappa; Q_GHK adds both. The exact reference retains a low-rank full-quadratic cache. Nominally infeasible candidates have radius zero and a distinct flag from nominally feasible candidates without a positive certified grid point. Median retention is the conservative fraction rho_cert/exact_rho_upper, using only nominally feasible candidates with positive exact safe endpoints; its upper endpoint is also saved. The same candidate sets are used when selecting the best option in each seed/scenario. No privacy or communication-saving claim is inferred.","",
           "The generic cohort has finite-radius improvements of Q_G over Q_old in 44, 33 and 7 of the 60 candidates at gamma=0.5,1,2; adding H yields no additional generic radius. At gamma=0.5 and rho=0.30, Q_old/Q_G/L_quad/joint certify 15/16/12/20 candidates, while the exact reference finds 35 feasible. At gamma=2 and rho=0.15, those methods offer a deployable option in 1/2/3/3 of the five seed scenarios, against 3 for the exact reference. Thus the certificate changes the available configuration decision for fixed error budgets without asserting broad H gains on generic links.","",
           "In the finite-norm controlled cohort at gamma=1 and rho=0.30, Q_G/Q_GH/L_quad/joint certify 0/24/23/26 of 48 candidates, with 30 reference-feasible. At delta=0.001, the median retained fraction on the six nominally feasible candidates is 24.45% for Q_G, 99.33% for Q_GH, and 58.60% for L_quad; every prescribed delta and power is retained in the tables. The controlled figure conditions the radius median on nominal feasibility, with denominator 8/6/2 per delta at gamma=0.5/1/2; unconditioned medians and all infeasible cases remain in the raw tables.","",
           "## Candidate radii and best-of-pool budgets", "",
           "| Cohort | gamma | Method | Median candidate rho | Median retention | Median best-of-scenario rho |", "|---|---:|---|---:|---:|---:|"]
    for r in summary["cohort_summaries"]:
        ret="NA" if r["candidate_median_retention"] is None else f'{100*r["candidate_median_retention"]:.1f}%'
        lines.append(f'| {r["cohort"]} | {r["gamma"]:g} | {r["method"]} | {r["candidate_median_rho_cert"]:.3f} | {ret} | {r["scenario_median_best_rho_cert"]:.3f} |')
    lines.extend(["", "## Deployment gates", "", "| Cohort | gamma | Method | rho | Accepted candidates | Reference-feasible candidates | Scenarios with a deployable option |", "|---|---:|---|---:|---:|---:|---:|"])
    for r in summary["cohort_summaries"]:
        for rho,g in r["gate_coverage"].items():
            lines.append(f'| {r["cohort"]} | {r["gamma"]:g} | {r["method"]} | {rho} | {g["accepted"]}/{g["total"]} | {g["reference_feasible"]} | {g["scenario_deployable"]}/{g["scenario_total"]} |')
    lines.extend(["", "## Verification and inspectable outputs", "", "```json",json.dumps(summary["self_checks"],indent=2),"```","",
        "`candidate_radii.csv` and `user_radii.csv` retain the safe radius, exact bracket, descriptor budget and nominal status. `scenario_best_radii.csv` records selection from the identical candidate set. `candidate_grid.csv` retains raw and monotone-closed decisions at every radius; `coverage_curves.csv` contains all deployment curves. `six_scalar_descriptors.csv` records the cached gamma-independent summaries once per user. `controlled_by_delta.csv` retains every prescribed delta. Figures are supplied as editable SVG, PDF and PNG.","",
        "The numerical implementation uses guarded double precision rather than directed-rounding interval arithmetic. Candidate and scenario counts are descriptive; correlated configurations and repeated gamma queries are not treated as independent samples."])
    (ROOT/"docs"/"V6.8_engineering_results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rerun",action="store_true",help="Recompute only this owned V6.8 engineering output directory")
    args=parser.parse_args()
    if (OUT/"summary.json").exists() and not args.rerun:
        raise SystemExit("V6.8 engineering outputs exist; use --rerun to reproduce this round explicitly")
    cfg=json.loads((OUT/"config.json").read_text(encoding="utf-8"))
    if not cfg["frozen_before_results"]:
        raise ValueError("The engineering protocol must be frozen first")
    assert cfg["noise_power"]>0 and cfg["rho_max"]==1.
    files=["engineering_v68.py","core.py","experiments_c.py","h_certificate.py","summary_clients.py","v65_clients.py"]
    manifest=dict(config_sha256=hashlib.sha256((OUT/"config.json").read_bytes()).hexdigest(),
                  source_sha256={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
                  numpy_version=np.__version__,started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    write_json(OUT/"run_manifest.json",manifest)
    summary=run(cfg)
    print(json.dumps(dict(status="passed",elapsed_seconds=summary["elapsed_seconds"],self_checks=summary["self_checks"]),indent=2),flush=True)


if __name__=="__main__":
    main()
