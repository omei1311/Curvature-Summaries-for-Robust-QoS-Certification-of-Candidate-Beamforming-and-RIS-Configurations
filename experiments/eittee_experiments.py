"""Frozen EITEE V6.11 experiments. Historical code and results remain read-only.

Run stages with Python. Each stage checkpoints whole seeds,
and writes explicit partial/complete manifests. Numerical truth checks are
outside timing. The scalar and exact implementations live in certification_v611.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/eittee_v611_protocol.json"
OUT = ROOT / "results_v611"
METHODS = ("Q_old", "Q_G", "Q_GH", "L_quad", "Q_GK", "Q_GHK")
PIPELINES = ("cached_TR", "Lquad_TR", "Lquad_QG_TR")
STAGE_SOURCES = {}
SOURCE_NAMES = ("eittee_experiments.py","certification_v611.py","engineering_v68.py","core.py", 
                "v65_clients.py","summary_clients.py","h_certificate.py","experiments_c.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_cfg():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def freeze(cfg):
    """Check declared historical seed fields, not accidental decimal substrings."""
    frozen = OUT / "protocol_freeze.json"
    if frozen.exists():
        old = json.loads(frozen.read_text(encoding="utf-8"))
        assert old["config_sha256"] == sha(CONFIG), "Frozen numerical protocol changed"
        return old
    archived=ROOT/"results_v611/protocol_freeze.json"
    if archived.exists() and archived.resolve()!=frozen.resolve():
        old=json.loads(archived.read_text(encoding="utf-8"))
        assert old["config_sha256"]==sha(CONFIG),"Archived freeze does not match this protocol"
        result=dict(old,audit_reused_from=str(archived.relative_to(ROOT)),
                    reproduction_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
        dump(frozen,result)
        return result
    targets = set(cfg["seeds"])
    hits, inspected = [], 0
    def walk(obj, path, key=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, path, k.lower())
        elif isinstance(obj, list):
            for v in obj:
                walk(v, path, key)
        elif "seed" in key:
            try:
                value = int(obj)
                if value in targets and float(obj) == value:
                    hits.append({"file": str(path.relative_to(ROOT)), "key": key, "seed": value})
            except (ValueError, TypeError, OverflowError):
                pass
    history_roots=[p for p in ROOT.iterdir() if p.is_dir() and
                   ((p.name.startswith("results") and p.name!="results_v611") or p.name in ("docs","configs"))]
    for path in (p for directory in history_roots for p in directory.rglob("*.json")):
        if path == CONFIG or OUT in path.parents or ".git" in path.parts:
            continue
        try:
            walk(json.loads(path.read_text(encoding="utf-8-sig")), path)
            inspected += 1
        except (ValueError, OSError):
            pass
    for path in (p for directory in history_roots for p in directory.rglob("*.csv")):
        if OUT in path.parents or ".git" in path.parts:
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fields = [k for k in (reader.fieldnames or []) if k.lower() in ("seed", "channel_seed", "primary_seed")]
                if not fields:
                    continue
                inspected += 1
                for row in reader:
                    for key in fields:
                        try:
                            value = int(row[key])
                            if value in targets:
                                hits.append({"file": str(path.relative_to(ROOT)), "key": key, "seed": value})
                        except (ValueError, TypeError):
                            pass
        except (OSError, UnicodeError):
            pass
    assert not hits, hits[:10]
    result = dict(status="frozen_before_new_results", config_sha256=sha(CONFIG),
                  frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  new_seed_range=[min(targets), max(targets)], historical_files_inspected=inspected,
                  historical_seed_field_hits=hits,
                  seed_audit="Declared seed fields in JSON and seed columns in CSV, excluding this new protocol/output directory; source literal search also returned no 8101/8150 declarations before freeze.")
    dump(frozen, result)
    return result


def stage_manifest(stage, cfg, status, completed, expected, **extra):
    sources = SOURCE_NAMES
    dump(OUT / stage / "manifest.json", dict(stage=stage, status=status,
        config_sha256=sha(CONFIG), completed_seeds=completed, expected_seeds=expected,
        updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        python=sys.version, executable=sys.executable, numpy=np.__version__, platform=platform.platform(),
        source_sha256=STAGE_SOURCES.get(stage,{p: sha(ROOT/p) for p in sources if (ROOT/p).exists()}),
        BLAS_environment={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}, **extra))


def cn(rng, shape, variance):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))*math.sqrt(variance/2)


def candidates(seed, network, cfg):
    """All streams share the same jointly generated network and physical state."""
    L, M, K, N, P = (int(network[k]) for k in ("L", "M", "K", "N", "P"))
    assert P % 2 == 0 and P <= 128 and K <= M
    users = L*K
    rng = np.random.default_rng(seed)
    G = [cn(rng, (N, M), 1/M) for _ in range(L)]
    f = [cn(rng, (N,), 1/N) for _ in range(users)]
    direct = [[cn(rng, (M,), 1/M) for _ in range(users)] for _ in range(L)]
    phases_rng = np.random.default_rng(seed+cfg["phase_seed_offset"])
    alphabet = np.array([1, 1j, -1, -1j], complex)
    phases = [np.ones(N, complex)] + [alphabet[phases_rng.integers(0, 4, N)] for _ in range(63)]
    out = []
    for pi, theta in enumerate(phases[:P//2]):
        h = [[None]*users for _ in range(L)]
        for j in range(L):
            for u in range(users):
                hu = direct[j][u]+G[j].conj().T@(theta*f[u])
                h[j][u] = hu if u//K == j else cfg["cross_cell_scale"]*hu
        for beam in cfg["beam_types"]:
            beams = np.zeros((L*M, users), complex)
            for j in range(L):
                Hj = np.column_stack(h[j][j*K:(j+1)*K])
                Wj = Hj if beam == "MRT" else Hj@np.linalg.inv(Hj.conj().T@Hj+cfg["RZF_regularization"]*np.eye(K))
                Wj = Wj/np.linalg.norm(Wj, axis=0)[None, :]*math.sqrt(cfg["per_station_power"]/K)
                beams[j*M:(j+1)*M, j*K:(j+1)*K] = Wj
                assert abs(np.linalg.norm(Wj)**2-cfg["per_station_power"]) < 2e-12
            problems = []
            for u in range(users):
                b = beams[:, [u]]
                hu = np.concatenate([h[j][u] for j in range(L)]).reshape(-1, 1)
                C = beams[:, [v for v in range(users) if v != u]]
                problems.append((b, hu, C))
            out.append(dict(index=len(out), phase=pi, beam=beam, users=problems))
    assert len(out) == P
    return out


def api():
    import certification_v611 as mod
    return mod


def profiles(six, H, kappa, gamma, noise, rhos, cells):
    """Wrapper explicitly handles old profile client's first-element assumption."""
    from engineering_v68 import interval_profiles
    rhos = np.asarray(rhos, float)
    assert rhos.ndim == 1 and np.all(np.diff(rhos) > 0) and np.all(rhos >= 0)
    if rhos[0] != 0:
        raw, closed, qh, tau = interval_profiles(six, H, kappa, gamma, noise, np.r_[0., rhos], cells)
        return ({m: v[1:] for m, v in raw.items()}, {m: v[1:] for m, v in closed.items()}, qh[1:], tau[1:])
    return interval_profiles(six, H, kappa, gamma, noise, rhos, cells)


def root_cfg(cfg):
    return dict(rho_max=1., exact_rho_bracket_tolerance=cfg["confirmation"]["exact_root_bracket"],
                exact_multiplier_relative_tolerance=cfg["numerics"]["TR_value_relative_tolerance"])


def bootstrap(values, cfg, tag=0):
    values = np.asarray(values, float)
    rng = np.random.default_rng(cfg["statistics"]["bootstrap_seed"]+tag)
    ids = rng.integers(0, len(values), (cfg["statistics"]["bootstrap_replicates"], len(values)))
    return list(map(float, np.quantile(values[ids].mean(axis=1), [.025, .975])))


def confirmation_seed(seed, cfg):
    mod = api()
    noise, cells = cfg["noise_power"], cfg["confirmation"]["theta_cells"]
    rhos = np.linspace(0., 1., 201)
    user_rows, candidate_rows, grid_rows, checks = [], [], [], Counter()
    for cand in candidates(seed, cfg["base_network"], cfg):
        prepared = [(b,h,C,mod.fast_six(b,h,C),float(np.linalg.norm(h))) for b,h,C in cand["users"]]
        for gamma in cfg["confirmation"]["gammas"]:
            roots, user_accept = [], []
            for ui, (b,h,C,six,H) in enumerate(prepared):
                kappa = mod.kappa_value(b,h,C,gamma)
                cache = mod.build_lowrank_cache(b,h,C,gamma,noise)
                raw, closed, qh, taus = profiles(six,H,kappa,gamma,noise,rhos,cells)
                root = mod.exact_radius(cache,six,H,gamma,noise,root_cfg(cfg))
                assert root["status"] != "nominal_ambiguous", (seed,cand["index"],gamma,ui)
                if root["status"] == "bracketed":
                    assert root["upper"]-root["lower"] <= 1.001*cfg["confirmation"]["exact_root_bracket"]
                roots.append(root)
                accepted = {m: closed[m] > taus for m in METHODS}
                user_accept.append(accepted)
                for m in METHODS:
                    ids = np.flatnonzero(accepted[m])
                    radius = float(rhos[ids[-1]]) if len(ids) else 0.
                    if len(ids):
                        check = mod.tr_bounds(cache,radius*H)
                        assert check["valid"] and check["lower"] > 0., (seed,cand["index"],gamma,ui,m)
                        assert radius <= root["upper"]+1e-12
                        checks["certified_endpoint_checks"] += 1
                    user_rows.append(dict(seed=seed,candidate=cand["index"],user=ui,gamma=gamma,method=m,
                        rho_cert=radius,any_certified=bool(len(ids)),exact_lower=root["lower"],exact_upper=root["upper"],
                        nominal_status=root["status"],H=H,kappa=kappa))
                # Independent full-dimensional solve for first candidate, all users, all gamma.
                if cand["index"] == 0:
                    import core
                    s = core.spectral_summary(b,h,C,gamma,noise)
                    assert np.allclose(six,[s[k] for k in ("p","a","I0","alpha","beta","beta0")],rtol=2e-11,atol=2e-12)
                    for rho in (0., .15, .30):
                        full = core.q_star_reference(s,rho*H,gamma,noise,mu_rel_tol=1e-12)
                        ref = mod.tr_bounds(cache,rho*H)
                        assert full["reference_valid"] and ref["valid"]
                        assert abs(full["q"]-ref["q"]) < 2e-8*max(1.,abs(full["q"]))
                        checks["independent_full_TR_checks"] += 1
            lo, hi = min(r["lower"] for r in roots), min(r["upper"] for r in roots)
            nominal = all(r["status"] == "bracketed" for r in roots)
            acc = {m: np.all(np.stack([a[m] for a in user_accept]),axis=0) for m in METHODS}
            for m in METHODS:
                ids = np.flatnonzero(acc[m])
                radius = float(rhos[ids[-1]]) if len(ids) else 0.
                assert radius <= hi+1e-12
                candidate_rows.append(dict(seed=seed,candidate=cand["index"],phase=cand["phase"],beam=cand["beam"],
                    gamma=gamma,method=m,rho_cert=radius,any_certified=bool(len(ids)),nominal_feasible=nominal,
                    exact_lower=lo,exact_upper=hi,
                    **{f"accepted_{rho:.2f}":bool(acc[m][int(round(rho/.005))]) for rho in cfg["confirmation"]["gates"]}))
            # Bracket classifies every grid point except at most one narrow root interval.
            truth = np.where(nominal & (rhos <= lo),"safe",np.where(rhos >= hi,"infeasible","ambiguous"))
            for ri in np.flatnonzero(truth == "ambiguous"):
                vals = [mod.tr_bounds(mod.build_lowrank_cache(b,h,C,gamma,noise),float(rhos[ri]*H))
                        for b,h,C,six,H in prepared]
                if all(x["lower"] > 0 for x in vals):
                    truth[ri] = "safe"
                elif any(x["upper"] < 0 for x in vals):
                    truth[ri] = "infeasible"
                checks["ambiguous_grid_direct_checks"] += 1
            for m in METHODS:
                assert not np.any(acc[m] & (truth != "safe")), (seed,cand["index"],gamma,m)
            for ri,rho in enumerate(rhos):
                grid_rows.append(dict(seed=seed,candidate=cand["index"],gamma=gamma,rho=float(rho),
                    reference_status=str(truth[ri]),**{m:bool(acc[m][ri]) for m in METHODS}))
    seed_rows = []
    for gamma in cfg["confirmation"]["gammas"]:
        for m in METHODS:
            rr = [r for r in candidate_rows if r["gamma"] == gamma and r["method"] == m]
            options = [r for r in rr if r["any_certified"]]
            selected = min(options,key=lambda r:(-r["rho_cert"],r["candidate"])) if options else None
            oracle_hi = max(r["exact_upper"] for r in rr)
            oracle_lo = max(r["exact_lower"] for r in rr)
            sr = dict(seed=seed,gamma=gamma,method=m,n_candidates=len(rr),
                best_certified_rho=selected["rho_cert"] if selected else 0.,
                has_selection=selected is not None,selected_candidate=selected["candidate"] if selected else None,
                oracle_lower=oracle_lo,oracle_upper=oracle_hi,
                selected_oracle_retention=selected["exact_lower"]/oracle_hi if selected and oracle_hi>0 else 0.,
                selection_regret_upper=max(0.,oracle_hi-selected["exact_lower"]) if selected else oracle_hi,
                nominal_feasible_candidates=sum(r["nominal_feasible"] for r in rr))
            for rho in cfg["confirmation"]["gates"]:
                key = f"{rho:.2f}"
                sr["accepted_"+key] = sum(r["accepted_"+key] for r in rr)
                sr["deployable_"+key] = any(r["accepted_"+key] for r in rr)
                sr["reference_feasible_"+key] = sum(r["reference_status"] == "safe" and abs(r["rho"]-rho)<1e-12
                    for r in grid_rows if r["gamma"] == gamma)
            seed_rows.append(sr)
    return dict(seed=seed,candidates=candidate_rows,users=user_rows,grid=grid_rows,metrics=seed_rows,checks=dict(checks))


def confirmation_summary(results,cfg):
    metrics = [r for res in results for r in res["metrics"]]
    lookup = {(r["seed"],r["gamma"],r["method"]):r for r in metrics}
    rows = []
    for gamma in cfg["confirmation"]["gammas"]:
        for m in METHODS:
            rr = [r for r in metrics if r["gamma"] == gamma and r["method"] == m]
            values = [r["best_certified_rho"] for r in rr]
            gains = [r["best_certified_rho"]-lookup[r["seed"],gamma,"L_quad"]["best_certified_rho"] for r in rr]
            ci, gi = bootstrap(values,cfg),bootstrap(gains,cfg)
            row = dict(gamma=gamma,method=m,n_seed_clusters=len(rr),n_candidates=sum(r["n_candidates"] for r in rr),
                mean_best_rho=float(np.mean(values)),best_ci_low=ci[0],best_ci_high=ci[1],
                mean_gain_vs_Lquad=float(np.mean(gains)),gain_ci_low=gi[0],gain_ci_high=gi[1],
                seeds_positive_gain=sum(g>1e-12 for g in gains),seeds_negative_gain=sum(g< -1e-12 for g in gains),
                zero_event_probability_upper_95=(1-.05**(1/len(rr))) if not any(abs(g)>1e-12 for g in gains) else None,
                n_selected=sum(r["has_selection"] for r in rr),
                median_selected_oracle_retention=float(np.median([r["selected_oracle_retention"] for r in rr])),
                median_selected_oracle_retention_unconditional=float(np.median([r["selected_oracle_retention"] for r in rr])),
                median_regret_upper=float(np.median([r["selection_regret_upper"] for r in rr])),
                median_regret_upper_unconditional=float(np.median([r["selection_regret_upper"] for r in rr])),
                median_selected_oracle_retention_conditional=(float(np.median([r["selected_oracle_retention"] for r in rr if r["has_selection"]]))
                    if any(r["has_selection"] for r in rr) else None),
                median_regret_upper_conditional=(float(np.median([r["selection_regret_upper"] for r in rr if r["has_selection"]]))
                    if any(r["has_selection"] for r in rr) else None))
            for rho in cfg["confirmation"]["gates"]:
                key=f"{rho:.2f}"
                ns=[r["accepted_"+key] for r in rr]
                diffs=[(r["accepted_"+key]-lookup[r["seed"],gamma,"L_quad"]["accepted_"+key])/r["n_candidates"] for r in rr]
                dc=bootstrap(diffs,cfg)
                row.update({"accepted_"+key:sum(ns),"reference_feasible_"+key:sum(r["reference_feasible_"+key] for r in rr),
                    "deployable_seeds_"+key:sum(r["deployable_"+key] for r in rr),
                    "accepted_fraction_gain_"+key:float(np.mean(diffs)),"gain_ci_low_"+key:dc[0],"gain_ci_high_"+key:dc[1]})
            rows.append(row)
    write_csv(OUT/"confirmation_seed_metrics.csv",metrics)
    write_csv(OUT/"confirmation_summary.csv",rows)
    write_csv(OUT/"confirmation_candidate_radii.csv",(r for res in results for r in res["candidates"]))
    write_csv(OUT/"confirmation_user_endpoints.csv",(r for res in results for r in res["users"]))
    path=OUT/"confirmation_grid.csv.gz"
    with gzip.open(path,"wt",encoding="utf-8",newline="") as f:
        grid=[r for res in results for r in res["grid"]]
        w=csv.DictWriter(f,fieldnames=list(grid[0]));w.writeheader();w.writerows(grid)
    dump(OUT/"confirmation_aggregation.json",dict(config_sha256=sha(CONFIG),aggregator_source_sha256=sha(__file__),
        aggregated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),n_seed_clusters=len(results),
        selection_medians="Conditional columns use has_selection=true and explicitly report n_selected. Original median_selected_oracle_retention/median_regret_upper aliases remain unconditional and have explicit _unconditional copies.",
        numerical_seed_records_unchanged=True))
    return rows


def scale_seed(seed,cfg):
    mod=api();noise=cfg["noise_power"];metrics=[];detail=[];checks=Counter()
    for point in cfg["scale"]["points"]:
        cands=candidates(seed,point,cfg)
        for cand in cands:
            prepared=[(b,h,C,mod.fast_six(b,h,C),float(np.linalg.norm(h))) for b,h,C in cand["users"]]
            for gamma in cfg["scale"]["gammas"]:
                acc={m:[] for m in METHODS};truth=[];payload=[]
                for ui,(b,h,C,six,H) in enumerate(prepared):
                    kappa=mod.kappa_value(b,h,C,gamma)
                    cache=mod.build_lowrank_cache(b,h,C,gamma,noise)
                    payload.append(mod.cache_bytes(cache))
                    raw,closed,_,taus=profiles(six,H,kappa,gamma,noise,np.array(cfg["scale"]["rhos"]),cfg["scale"]["theta_cells"])
                    for m in METHODS:
                        acc[m].append(closed[m]>taus)
                    truth.append([mod.tr_decide(cache,rho*H,float(tau))["decision"] for rho,tau in zip(cfg["scale"]["rhos"],taus)])
                    checks["user_reference_queries"]+=len(taus)
                for ri,rho in enumerate(cfg["scale"]["rhos"]):
                    statuses=[t[ri] for t in truth]
                    ref="rejected" if "rejected" in statuses else ("accepted" if all(t=="accepted" for t in statuses) else "unresolved")
                    for m in METHODS:
                        accepted=bool(np.all([a[ri] for a in acc[m]]))
                        assert not accepted or ref!="rejected",(seed,point["name"],gamma,rho,m)
                        detail.append(dict(seed=seed,point=point["name"],candidate=cand["index"],gamma=gamma,rho=rho,
                            method=m,accepted=accepted,reference_status=ref,lowrank_bytes=max(payload),
                            n_users=len(prepared),**{k:point[k] for k in ("L","M","K","N","P")}))
        for gamma in cfg["scale"]["gammas"]:
            for rho in cfg["scale"]["rhos"]:
                for m in METHODS:
                    rr=[r for r in detail if r["point"]==point["name"] and r["gamma"]==gamma and r["rho"]==rho and r["method"]==m]
                    metrics.append(dict(seed=seed,point=point["name"],gamma=gamma,rho=rho,method=m,
                        accepted=sum(r["accepted"] for r in rr),reference_feasible=sum(r["reference_status"]=="accepted" for r in rr),
                        reference_unresolved=sum(r["reference_status"]=="unresolved" for r in rr),
                        n_candidates=len(rr),lowrank_bytes=rr[0]["lowrank_bytes"]))
    return dict(seed=seed,metrics=metrics,detail=detail,checks=dict(checks))


def scale_summary(results,cfg):
    metrics=[r for res in results for r in res["metrics"]]
    lookup={(r["seed"],r["point"],r["gamma"],r["rho"],r["method"]):r for r in metrics}
    out=[]
    for point in cfg["scale"]["points"]:
        for gamma in cfg["scale"]["gammas"]:
            for rho in cfg["scale"]["rhos"]:
                for m in METHODS:
                    rr=[r for r in metrics if r["point"]==point["name"] and r["gamma"]==gamma and r["rho"]==rho and r["method"]==m]
                    values=[r["accepted"]/r["n_candidates"] for r in rr]
                    gains=[(r["accepted"]-lookup[r["seed"],point["name"],gamma,rho,"L_quad"]["accepted"])/r["n_candidates"] for r in rr]
                    ci,gi=bootstrap(values,cfg),bootstrap(gains,cfg)
                    out.append(dict(point=point["name"],gamma=gamma,rho=rho,method=m,n_seed_clusters=len(rr),
                        n_candidates=sum(r["n_candidates"] for r in rr),accepted=sum(r["accepted"] for r in rr),
                        reference_feasible=sum(r["reference_feasible"] for r in rr),reference_unresolved=sum(r["reference_unresolved"] for r in rr),
                        accepted_fraction=float(np.mean(values)),accepted_fraction_ci_low=ci[0],accepted_fraction_ci_high=ci[1],
                        gain_vs_Lquad=float(np.mean(gains)),gain_ci_low=gi[0],gain_ci_high=gi[1],lowrank_bytes=rr[0]["lowrank_bytes"],
                        **{k:point[k] for k in ("L","M","K","N","P")}))
    write_csv(OUT/"scale_seed_metrics.csv",metrics)
    write_csv(OUT/"scale_summary.csv",out)
    write_csv(OUT/"scale_candidate_decisions.csv",(r for res in results for r in res["detail"]))
    return out


def build_records(cands,pipeline,gamma,cfg):
    mod=api();records=[]
    for cand in cands:
        users=[]
        for b,h,C in cand["users"]:
            if pipeline=="Lquad_QG_TR":
                six=mod.fast_six(b,h,C)
            else:
                p,a,I0,beta0=mod.minimal_threshold(b,h,C)
                six=(p,a,I0,0.,0.,beta0)
            cache=mod.build_lowrank_cache(b,h,C,gamma,cfg["noise_power"])
            kappa=mod.kappa_value(b,h,C,gamma) if pipeline!="cached_TR" else None
            users.append(dict(six=six,kappa=kappa,H=float(np.linalg.norm(h)),cache=cache,
                nominal=six[0]*six[1]**2-gamma*six[2]**2-gamma*cfg["noise_power"]))
        records.append(users)
    return records


def classify_records(records,pipeline,gamma,rhos,cfg):
    from summary_clients import tau_summary
    mod=api();counts=Counter();statuses=[]
    for users in records:
        for rho in rhos:
            status="accepted"
            for user in users:
                counts["visited_users"]+=1
                six,H=user["six"],user["H"];r=float(rho*H)
                tau=tau_summary(six[0],six[1],six[2],six[5],gamma,cfg["noise_power"],r)
                if user["nominal"] < -tau:
                    counts["nominal_witness_rejections"]+=1;status="rejected";break
                lower=-math.inf
                if pipeline!="cached_TR":
                    counts["lquad_calls"]+=1
                    lower=mod.lquad_lb(six,user["kappa"],r,gamma,cfg["noise_power"])
                    if lower>tau:
                        counts["lquad_accepted_users"]+=1;continue
                if pipeline=="Lquad_QG_TR":
                    counts["qg_calls"]+=1
                    lower=max(lower,mod.qg_lb(six,r,gamma,cfg["noise_power"],cfg["timing"]["theta_cells"]))
                    if lower>tau:
                        counts["qg_accepted_users"]+=1;continue
                counts["tr_calls"]+=1
                result=mod.tr_decide(user["cache"],r,tau)
                counts["tr_iterations"]+=result["iterations"]
                decision=result["decision"]
                if decision=="rejected":
                    status="rejected";break
                if decision=="unresolved":
                    status="unresolved"
            statuses.append(status)
            counts["candidate_"+status]+=1
    return statuses,dict(counts)


def timing_seed(seed,cfg):
    mod=api();cands=candidates(seed,cfg["base_network"],cfg);rows=[];checks=Counter()
    tc=cfg["timing"]
    all_rhos=np.linspace(tc["distinct_rhos"]["start"],tc["distinct_rhos"]["stop"],tc["distinct_rhos"]["count"])
    all_rhos=np.random.default_rng(tc["distinct_rhos"]["permutation_seed"]).permutation(all_rhos)
    order_rng=np.random.default_rng(tc["order_seed"]+seed)
    for gamma in tc["gammas"]:
        # Reference and all branch checks occur before any measured repetition.
        refs=build_records(cands,"cached_TR",gamma,cfg)
        expected={}
        for nq in tc["query_counts"]:
            statuses=[]
            from summary_clients import tau_summary
            for users in refs:
                for rho in all_rhos[:nq]:
                    st="accepted"
                    for u in users:
                        six=u["six"];r=float(rho*u["H"])
                        tau=tau_summary(six[0],six[1],six[2],six[5],gamma,cfg["noise_power"],r)
                        result=mod.tr_bounds(u["cache"],r)
                        ds="accepted" if result["lower"]>tau else ("rejected" if result["upper"]< -tau else "unresolved")
                        if ds=="rejected":st=ds;break
                        if ds=="unresolved":st=ds
                    statuses.append(st)
            expected[nq]=statuses
        for pipe in PIPELINES:
            data=build_records(cands,pipe,gamma,cfg)
            for nq in tc["query_counts"]:
                st,cnt=classify_records(data,pipe,gamma,all_rhos[:nq],cfg)
                assert st==expected[nq],(seed,gamma,pipe,nq,"decision mismatch")
                checks["matched_candidate_query_decisions"]+=len(st)
            classify_records(data,pipe,gamma,all_rhos[:10],cfg)  # unmeasured warm-up
        for rep in range(tc["repetitions"]):
            tasks=[(pipe,nq) for pipe in PIPELINES for nq in tc["query_counts"]]
            order_rng.shuffle(tasks)
            for pipe,nq in tasks:
                t0=time.perf_counter();data=build_records(cands,pipe,gamma,cfg);t1=time.perf_counter()
                st,cnt=classify_records(data,pipe,gamma,all_rhos[:nq],cfg);t2=time.perf_counter()
                assert st==expected[nq]
                exact_bytes=sum(mod.cache_bytes(u["cache"]) for users in data for u in users)
                # Actual float64 payload; common threshold/calibration records are explicit.
                extra_per_user={"cached_TR":40,"Lquad_TR":48,"Lquad_QG_TR":64}[pipe]
                rows.append(dict(seed=seed,gamma=gamma,Q=nq,pipeline=pipe,rep=rep,
                    build_ms=1000*(t1-t0),query_ms=1000*(t2-t1),total_ms=1000*(t2-t0),
                    candidate_queries=len(cands)*nq,potential_user_queries=sum(len(u) for u in data)*nq,
                    exact_bytes=exact_bytes,total_payload_bytes=exact_bytes+extra_per_user*sum(len(u) for u in data),**cnt))
    return dict(seed=seed,rows=rows,checks=dict(checks))


def paired_ratio_ci(numerator,denominator,cfg):
    a,b=np.asarray(numerator,float),np.asarray(denominator,float)
    rng=np.random.default_rng(cfg["statistics"]["bootstrap_seed"])
    ids=rng.integers(0,len(a),(cfg["statistics"]["bootstrap_replicates"],len(a)))
    values=a[ids].sum(axis=1)/b[ids].sum(axis=1)
    return float(a.sum()/b.sum()),list(map(float,np.quantile(values,[.025,.975])))


def timing_summary(results,cfg):
    rows=[r for res in results for r in res["rows"]]
    medians=[]
    for seed in [r["seed"] for r in results]:
        for gamma in cfg["timing"]["gammas"]:
            for nq in cfg["timing"]["query_counts"]:
                for pipe in PIPELINES:
                    rr=[r for r in rows if r["seed"]==seed and r["gamma"]==gamma and r["Q"]==nq and r["pipeline"]==pipe]
                    assert len(rr)==cfg["timing"]["repetitions"]
                    numeric=list(dict.fromkeys(k for r in rr for k,v in r.items() if isinstance(v,(int,float))))
                    medians.append(dict(seed=seed,gamma=gamma,Q=nq,pipeline=pipe,
                        **{k:float(np.median([r.get(k,0) for r in rr])) for k in numeric if k not in ("seed","gamma","Q","rep")}))
    look={(r["seed"],r["gamma"],r["Q"],r["pipeline"]):r for r in medians};out=[]
    for gamma in cfg["timing"]["gammas"]:
        for nq in cfg["timing"]["query_counts"]:
            for pipe in PIPELINES:
                rr=[r for r in medians if r["gamma"]==gamma and r["Q"]==nq and r["pipeline"]==pipe]
                times=[r["total_ms"] for r in rr];ci=bootstrap(times,cfg)
                tr=[look[r["seed"],gamma,nq,"cached_TR"]["total_ms"] for r in rr]
                lq=[look[r["seed"],gamma,nq,"Lquad_TR"]["total_ms"] for r in rr]
                speed,sc=paired_ratio_ci(tr,times,cfg);lspeed,lsc=paired_ratio_ci(lq,times,cfg)
                numeric=list(dict.fromkeys(k for r in rr for k,v in r.items() if isinstance(v,(int,float))))
                out.append(dict(gamma=gamma,Q=nq,pipeline=pipe,n_seed_clusters=len(rr),
                    **{k:float(np.mean([r.get(k,0) for r in rr])) for k in numeric if k not in ("seed","gamma","Q")},
                    total_ci_low=ci[0],total_ci_high=ci[1],speedup_vs_TR=speed,speedup_ci_low=sc[0],speedup_ci_high=sc[1],
                    speedup_vs_Lquad_TR=lspeed,speedup_vs_Lquad_ci_low=lsc[0],speedup_vs_Lquad_ci_high=lsc[1]))
    write_csv(OUT/"timing_repetitions.csv",rows);write_csv(OUT/"timing_seed_medians.csv",medians)
    write_csv(OUT/"timing_summary.csv",out)
    return out


def radius_grid(six,H,kappa,gamma,cfg,method):
    rhos=np.linspace(0.,1.,201);r=rhos*H
    from summary_clients import tau_summary
    taus=np.array([tau_summary(six[0],six[1],six[2],six[5],gamma,cfg["noise_power"],float(x)) for x in r])
    p,a,I0,alpha,beta,beta0=six
    cq=p*a*a-gamma*I0*I0-gamma*cfg["noise_power"]
    guard=64*np.finfo(float).eps*np.maximum.reduce([np.ones_like(r),np.full_like(r,abs(cq)),
        2*r*(p*a+gamma*beta0*I0),r*r*(p+gamma*beta0*beta0)])
    lq=cq-2*r*kappa-gamma*beta0*beta0*r*r-guard
    if method=="Lquad_grid":
        vals=lq
    else:
        # Only the two implemented branches; no old/H computation is charged to GK.
        sl,sh,sm,cm,width=radius_theta(cfg["timing"]["theta_cells"])
        rr=r[:,None];xm,ym=rr*sm,rr*cm
        delta=math.sqrt(max(0.,beta0*beta0-alpha*alpha))
        nu=math.sqrt(max(0.,beta0*beta0-beta*beta))
        out1=np.sqrt(np.maximum(0.,alpha*alpha*xm*xm+beta*beta*ym*ym+2*delta*nu*xm*ym))
        out=np.where(delta*xm<=nu*ym,out1,np.where(delta*xm>=alpha*ym,alpha*xm+delta*ym,beta0*rr))
        ru=np.minimum(beta0*rr,out+rr*(alpha+beta)*width/2)
        dist=np.maximum(np.maximum(rr*sl-a,a-rr*sh),0.)
        qg=np.min(p*dist*dist-gamma*(I0+ru)**2-gamma*cfg["noise_power"],axis=1)-guard
        qg[0]=cq-guard[0]
        vals=np.maximum.accumulate(np.maximum(lq,qg)[::-1])[::-1]
    ids=np.flatnonzero(vals>taus)
    return float(rhos[ids[-1]]) if len(ids) else 0.


@lru_cache(maxsize=None)
def radius_theta(cells):
    th=np.linspace(0.,np.pi/2,cells+1)
    return np.sin(th[:-1]),np.sin(th[1:]),np.sin((th[:-1]+th[1:])/2),np.cos((th[:-1]+th[1:])/2),np.diff(th)


def radius_timing_seed(seed,cfg):
    mod=api();cands=candidates(seed,cfg["base_network"],cfg);rows=[];checks=Counter()
    rng=np.random.default_rng(cfg["timing"]["order_seed"]+seed+90000)
    methods=("Q_TR_root","Lquad_grid","GK_grid")
    for gamma in cfg["timing"]["gammas"]:
        validation={}
        # Numerical agreement of the timed vector GK implementation is checked outside the timer.
        for b,h,C in cands[0]["users"]:
            six=mod.fast_six(b,h,C);H=float(np.linalg.norm(h));kap=mod.kappa_value(b,h,C,gamma)
            _,pr,_,tau=mod.interval_profiles(six,H,kap,gamma,cfg["noise_power"],np.linspace(0.,1.,201),cfg["timing"]["theta_cells"])
            ids=np.flatnonzero(pr["Q_GK"]>tau)
            expected=.005*ids[-1] if len(ids) else 0.
            assert abs(radius_grid(six,H,kap,gamma,cfg,"GK_grid")-expected)<1e-12
            checks["GK_vector_profile_agreement"]+=1
        for rep in range(cfg["timing"]["repetitions"]):
            order=list(methods);rng.shuffle(order)
            for method in order:
                t0=time.perf_counter();prepared=[]
                for cand in cands:
                    us=[]
                    for b,h,C in cand["users"]:
                        if method=="GK_grid":
                            six=mod.fast_six(b,h,C)
                        else:
                            p,a,I0,b0=mod.minimal_threshold(b,h,C)
                            six=(p,a,I0,0.,0.,b0)
                        H=float(np.linalg.norm(h))
                        us.append((six,H,mod.build_lowrank_cache(b,h,C,gamma,cfg["noise_power"])) if method=="Q_TR_root"
                                  else (six,H,mod.kappa_value(b,h,C,gamma)))
                    prepared.append(us)
                t1=time.perf_counter();radii=[];root_cache=[];root_calls=0;maxwidth=0.
                nominal_feasible=0
                for users in prepared:
                    if any(six[0]*six[1]**2-gamma*six[2]**2-gamma*cfg["noise_power"]<0
                           for six,H,arg in users):
                        radii.append(0.)
                        continue
                    nominal_feasible+=1
                    user_radii=[]
                    for six,H,arg in users:
                        if method=="Q_TR_root":
                            root=mod.exact_radius(arg,six,H,gamma,cfg["noise_power"],root_cfg(cfg))
                            root_calls+=root["calls"];maxwidth=max(maxwidth,root["upper"]-root["lower"])
                            root_cache.append(root)
                            user_radii.append(root["lower"])
                        else:
                            user_radii.append(radius_grid(six,H,arg,gamma,cfg,method))
                    radii.append(min(user_radii))
                best=max(radii);t2=time.perf_counter()
                # Root-cache lookup serves every radius query without another TR solve.
                if method=="Q_TR_root":
                    grid=np.linspace(0.,1.,201)
                    lookups=[(grid<=r["lower"],grid>=r["upper"]) for r in root_cache]
                    assert len(lookups)==nominal_feasible*len(prepared[0])
                t3=time.perf_counter()
                if method in validation:
                    assert abs(validation[method]-best)<1e-12
                else:validation[method]=best
                rows.append(dict(seed=seed,gamma=gamma,method=method,rep=rep,build_ms=1000*(t1-t0),
                    solve_ms=1000*(t2-t1),lookup_ms=1000*(t3-t2),total_ms=1000*(t3-t0),
                    best_rho=best,root_calls=root_calls,exact_root_width=maxwidth,
                    nominal_feasible_candidates=nominal_feasible,has_selection=bool(nominal_feasible),
                    quality_note="exact safe/infeasible bracket <=1e-5" if method=="Q_TR_root" else "guaranteed endpoint on .005 grid"))
        assert validation["GK_grid"]<=validation["Q_TR_root"]+cfg["confirmation"]["exact_root_bracket"]
        assert validation["Lquad_grid"]<=validation["GK_grid"]+1e-12
        checks["radius_selection_order_checks"]+=1
    return dict(seed=seed,rows=rows,checks=dict(checks))


def radius_timing_summary(results,cfg):
    rows=[r for res in results for r in res["rows"]];medians=[];out=[]
    for seed in [r["seed"] for r in results]:
        for gamma in cfg["timing"]["gammas"]:
            for method in ("Q_TR_root","Lquad_grid","GK_grid"):
                rr=[r for r in rows if r["seed"]==seed and r["gamma"]==gamma and r["method"]==method]
                medians.append(dict(seed=seed,gamma=gamma,method=method,quality_note=rr[0]["quality_note"],
                    **{k:float(np.median([r[k] for r in rr])) for k in ("build_ms","solve_ms","lookup_ms","total_ms","best_rho","root_calls","exact_root_width")}))
    for gamma in cfg["timing"]["gammas"]:
        for method in ("Q_TR_root","Lquad_grid","GK_grid"):
            rr=[r for r in medians if r["gamma"]==gamma and r["method"]==method]
            ci=bootstrap([r["total_ms"] for r in rr],cfg)
            out.append(dict(gamma=gamma,method=method,n_seed_clusters=len(rr),quality_note=rr[0]["quality_note"],
                **{k:float(np.mean([r[k] for r in rr])) for k in ("build_ms","solve_ms","lookup_ms","total_ms","root_calls","exact_root_width")},
                mean_best_rho=float(np.mean([r["best_rho"] for r in rr])),total_ci_low=ci[0],total_ci_high=ci[1]))
    write_csv(OUT/"radius_timing_repetitions.csv",rows);write_csv(OUT/"radius_timing_seed_medians.csv",medians)
    write_csv(OUT/"radius_timing_summary.csv",out)
    return out


def run_checkpointed(stage,cfg,seeds,worker,aggregate):
    freeze(cfg)
    directory=OUT/stage
    directory.mkdir(parents=True,exist_ok=True)
    manifest=directory/"manifest.json"
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("status")=="complete":
            assert previous["config_sha256"]==sha(CONFIG) and previous["expected_seeds"]==seeds
            print(f"{stage}: archived stage already complete; use --output-dir to reproduce independently",flush=True)
            return []
    sources=directory/"source_snapshot"
    sources.mkdir(exist_ok=True)
    names=SOURCE_NAMES
    source_hashes={name:sha(ROOT/name) for name in names}
    for name in names:
        snapshot=sources/name
        if snapshot.exists():
            assert sha(snapshot)==source_hashes[name],f"Source changed after {stage} began: {name}"
        else:
            snapshot.write_bytes((ROOT/name).read_bytes())
    STAGE_SOURCES[stage]=source_hashes
    results=[];start=time.perf_counter()
    stage_manifest(stage,cfg,"running",[],seeds)
    try:
        for seed in seeds:
            path=directory/f"seed_{seed}.json"
            if path.exists():
                result=json.loads(path.read_text(encoding="utf-8"))
                assert result["config_sha256"]==sha(CONFIG)
            else:
                t=time.perf_counter();result=worker(seed,cfg)
                result["elapsed_seconds"]=time.perf_counter()-t
                result["config_sha256"]=sha(CONFIG)
                dump(path,result)
            results.append(result)
            stage_manifest(stage,cfg,"running",[r["seed"] for r in results],seeds,elapsed_seconds=time.perf_counter()-start)
            print(f"{stage}: {len(results)}/{len(seeds)} seed {seed}, seed_seconds={result['elapsed_seconds']:.2f}",flush=True)
        rows=aggregate(results,cfg)
        stage_manifest(stage,cfg,"complete",[r["seed"] for r in results],seeds,elapsed_seconds=time.perf_counter()-start,
                       summary_rows=len(rows),checks=dict(sum((Counter(r.get("checks",{})) for r in results),Counter())))
        return rows
    except BaseException as err:
        stage_manifest(stage,cfg,"partial_failed",[r["seed"] for r in results],seeds,error=repr(err),elapsed_seconds=time.perf_counter()-start)
        raise


def main():
    global CONFIG,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("freeze","confirmation","scale","timing","radius_timing","all"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    args=parser.parse_args();CONFIG=args.config.resolve();OUT=args.output_dir.resolve()
    cfg=load_cfg();freeze(cfg)
    try:
        from threadpoolctl import threadpool_limits,threadpool_info
        limits=threadpool_limits(limits=1)
        dump(OUT/"runtime_threads.json",dict(threadpools=threadpool_info(),requested_threads=1))
    except ImportError:
        limits=None
    if args.stage=="freeze":
        print(json.dumps(json.loads((OUT/"protocol_freeze.json").read_text()),indent=2));return
    if args.stage in ("confirmation","all"):
        run_checkpointed("confirmation",cfg,cfg["seeds"],confirmation_seed,confirmation_summary)
    for stage in ("scale","timing","radius_timing"):
        if args.stage in (stage,"all"):
            function=globals()[stage+"_seed"]; aggregate=globals()[stage+"_summary"]
            run_checkpointed(stage,cfg,cfg["seeds"][:cfg["benchmark_seed_count"]],function,aggregate)


if __name__=="__main__":
    main()
