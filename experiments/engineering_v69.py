"""V6.9 fixed independent-seed confirmation across three communication settings.

Owns only results_v69/engineering and docs/V6.9_engineering_results.md.
Reuses the verified V6.8 interval clients and two-sided radius oracle.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import core
import experiments_c as ec
import h_certificate as hc
from engineering_v68 import interval_profiles, exact_radius, summary_six, write_csv, write_json
from summary_clients import lquad_client
from v65_clients import tr_bounds

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results_v69/engineering'
METHODS=('Q_old','Q_G','Q_GH','L_quad','Q_GK','Q_GHK')
NAMES={'Q_old':'Separate gains','Q_G':'Spectral','Q_GH':'Spectral + H','L_quad':'Quadratic',
       'Q_GK':'Spectral + kappa','Q_GHK':'Joint','exact':'Exact reference'}


def root_corr(n,corr):
    R=corr**np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])
    vals,vecs=np.linalg.eigh(R)
    return (vecs*np.sqrt(np.maximum(vals,0.)))@vecs.T


def steering(n,rng):
    return np.exp(1j*np.pi*np.arange(n)*np.sin(rng.uniform(-np.pi/2,np.pi/2)))


def candidates_for(condition,seed,cfg):
    network = cfg["network"]
    assert network["base_stations"] == 2 and network["users_per_station"] == 2
    n_ant, n_ris = network["antennas_per_station"], network["RIS_elements"]
    G,f,d,thetas=ec.generate_seed(seed, n_ant, n_ris)
    K=condition['rician_K'];corr=condition['spatial_correlation']
    if corr>0 or K>0:
        La,Lr=root_corr(n_ant,corr),root_corr(n_ris,corr)
        angle_rng=np.random.default_rng(seed+cfg['LoS_angle_seed_offset'])
        for j in range(2):
            nlos=Lr@G[j]@La.T
            los=np.outer(steering(n_ris,angle_rng),steering(n_ant,angle_rng).conj())/np.sqrt(n_ant)
            G[j]=np.sqrt(K/(K+1))*los+np.sqrt(1/(K+1))*nlos
        for u in range(4):
            nlos=Lr@f[u]
            los=steering(n_ris,angle_rng)/np.sqrt(n_ris)
            f[u]=np.sqrt(K/(K+1))*los+np.sqrt(1/(K+1))*nlos
        d=[[La@d[j][u] for u in range(4)] for j in range(2)]
    result=[]
    for phase,theta in enumerate(thetas):
        h=[[None]*4 for _ in range(2)]
        for j in range(2):
            for u in range(4):
                base=d[j][u].reshape(-1,1)+G[j].conj().T@(theta*f[u]).reshape(-1,1)
                h[j][u]=base if ec.OWN_BS[u]==j else condition['cross_cell_scale']*base
        for beam in ('MRT','RZF'):
            W=ec.beams_for(h,beam)
            for j in range(2):
                assert abs(sum(float(np.linalg.norm(w)**2) for w in W[j])-1.)<1e-12
            hs,bs,Cs=ec.build_unit(h,W)
            B=np.hstack(bs)
            for u in range(4):
                assert np.allclose(Cs[u],B[:,[v for v in range(4) if v!=u]],atol=1e-14)
                assert np.allclose(hs[u],np.vstack([h[0][u],h[1][u]]),atol=1e-14)
            for j in range(2):
                assert abs(float(np.linalg.norm(B[j*n_ant:(j+1)*n_ant,:])**2)-1.)<1e-12
            idx=len(result)
            result.append(dict(condition=condition['name'],seed=seed,scenario=f'seed_{seed}',
                               candidate=f'{condition["name"]}_s{seed}_c{idx:02d}',candidate_index=idx,
                               phase_index=phase,beam_type=beam,users=list(zip(bs,hs,Cs))))
    assert len(result)==12
    return result


def ratio(a,b):
    return float(a/b) if b>0 else None


def median(values):
    vals=[float(x) for x in values if x is not None]
    return float(np.median(vals)) if vals else None


def ci(values):
    vals=np.asarray(values,dtype=float)
    vals=vals[np.isfinite(vals)]
    return [float(x) for x in np.quantile(vals,[.025,.975])] if len(vals) else [None,None]


def run(cfg):
    start=time.perf_counter();noise=cfg['noise_power']
    rhos=np.linspace(0.,cfg['rho_max'],int(round(cfg['rho_max']/cfg['rho_grid_step']))+1)
    gate_ids=[int(round(x/cfg['rho_grid_step'])) for x in cfg['deployment_gates']]
    rows=[];users=[];descriptors=[];root_rows=[];gate_rows=[];scenario_rows=[]
    stats=dict(physical_candidates_checked=0,endpoint_safety_checks=0,scalar_formula_checks=0,
               full_vs_lowrank_checks=0,max_full_lowrank_gap=0.,max_formula_gap=0.,
               max_exact_bracket_width=0.,root_search_reference_calls=0,
               nominal_infeasible_user_queries=0,nominal_ambiguous_user_queries=0,
               monotone_closure_changes=0,grid_false_accepts=0,grid_ambiguous_reference_queries=0,
               candidate_grid_rows=0,max_endpoint_bound_excess=-1e300)
    curves={};seed_deploy={};candidate_total=len(cfg['conditions'])*len(cfg['seeds'])*12
    fields=['condition','seed','candidate','gamma','rho','reference_status']+[m+'_accepted' for m in METHODS]
    grid_path=OUT/'candidate_grid.csv.gz'
    with gzip.open(grid_path,'wt',encoding='utf-8',newline='') as grid_file:
        grid_writer=csv.DictWriter(grid_file,fieldnames=fields);grid_writer.writeheader()
        ci_global=0
        for condition in cfg['conditions']:
            cond=condition['name']
            for seed in cfg['seeds']:
                for cand in candidates_for(condition,seed,cfg):
                    prepared=[];stats['physical_candidates_checked']+=1
                    for ui,(b,h,C) in enumerate(cand['users']):
                        s=core.spectral_summary(b,h,C,1.,noise);H=float(np.linalg.norm(h));six=summary_six(s)
                        p,a,I0,al,be,b0=six
                        assert b0>=max(al,be)-1e-12 and b0<=np.hypot(al,be)+1e-12
                        descriptors.append(dict(condition=cond,seed=seed,candidate=cand['candidate'],user=ui,H=H,
                            **dict(zip(('p','a','I0','alpha','beta','beta0'),six))))
                        prepared.append((b,h,C,H,six))
                    for gamma in cfg['gammas']:
                        refs=[];caches=[];closed_profiles=[];taus_profiles=[]
                        for ui,(b,h,C,H,six) in enumerate(prepared):
                            A=b@b.conj().T-gamma*(C@C.conj().T);kappa=float(np.linalg.norm(A@h))
                            cache=hc.build_lowrank_cache(b,h,C,gamma,noise);caches.append(cache)
                            raw,closed,qh,taus=interval_profiles(six,H,kappa,gamma,noise,rhos,cfg['theta_cells'])
                            ref=exact_radius(cache,six,H,gamma,noise,cfg);refs.append(ref)
                            stats['root_search_reference_calls']+=ref['calls']
                            if ref['status']=='nominal_infeasible':stats['nominal_infeasible_user_queries']+=1
                            elif ref['status']=='nominal_ambiguous':stats['nominal_ambiguous_user_queries']+=1
                            else:
                                width=ref['upper']-ref['lower'];stats['max_exact_bracket_width']=max(stats['max_exact_bracket_width'],width)
                                assert width<=cfg['exact_rho_bracket_tolerance']*1.001
                                assert ref['lower_margin']>0 and ref['upper_margin']<0
                            root_rows.append(dict(condition=cond,seed=seed,candidate=cand['candidate'],gamma=gamma,user=ui,
                                H=H,kappa=kappa,**ref))
                            for m in METHODS:
                                assert np.all(np.diff(closed[m])<=1e-11*np.maximum(1.,np.abs(closed[m][:-1])))
                                stats['monotone_closure_changes']+=int(np.count_nonzero(closed[m]>raw[m]+1e-12))
                                ids=np.flatnonzero(closed[m]>taus);radius=float(rhos[ids[-1]]) if ids.size else 0.
                                if ids.size:
                                    check=tr_bounds(cache,radius*H)
                                    stats['endpoint_safety_checks']+=1
                                    assert check['valid'] and check['lower']>0.
                                    excess=float(closed[m][ids[-1]]-check['upper'])
                                    stats['max_endpoint_bound_excess']=max(stats['max_endpoint_bound_excess'],excess)
                                    assert excess<=1e-8*max(1.,abs(check['upper'])) and radius<=ref['upper']+1e-12
                                status=('nominal_infeasible' if ref['status']=='nominal_infeasible' else
                                        ('positive_grid_radius' if radius>0 else ('nominal_only' if ids.size else 'uncertified')))
                                users.append(dict(condition=cond,seed=seed,candidate=cand['candidate'],gamma=gamma,user=ui,
                                    method=m,budget=cfg['methods'][m],rho_cert=radius,any_certified=bool(ids.size),
                                    certification_status=status,exact_rho_lower=ref['lower'],exact_rho_upper=ref['upper'],H=H,kappa=kappa))
                            assert np.all(closed['Q_G']>=closed['Q_old']-1e-10)
                            assert np.all(closed['Q_GH']>=closed['Q_G']) and np.all(closed['Q_GHK']>=closed['Q_GH'])
                            assert np.all(closed['Q_GK']>=closed['L_quad']) and np.all(closed['Q_GHK']>=closed['Q_GK'])
                            if cand['candidate_index']==0 and ui==0:
                                scal=dict(zip(('p','a','I0','alpha','beta','beta0'),six))
                                for rho in (0.,.15,.60,1.):
                                    ri=int(round(rho/cfg['rho_grid_step']));radius=rho*H
                                    vals={'Q_old':core.interval_lower_bound(scal,radius,gamma,noise,cfg['theta_cells'],'old'),
                                          'Q_G':core.interval_lower_bound(scal,radius,gamma,noise,cfg['theta_cells'],'G'),
                                          'L_quad':lquad_client(six,kappa,radius,gamma,noise)}
                                    if six[3]>0 and radius>0:vals['H_raw']=hc.q_h_lower_bound(*six,gamma,noise,radius,H,cfg['theta_cells'])
                                    for name,value in vals.items():
                                        got=qh[ri] if name=='H_raw' else raw[name][ri];gap=abs(got-value)
                                        stats['max_formula_gap']=max(stats['max_formula_gap'],float(gap));stats['scalar_formula_checks']+=1
                                        assert gap<=2e-10*max(1.,abs(value))
                                scal_full=core.spectral_summary(b,h,C,gamma,noise)
                                for rho in (0.,.15,1.):
                                    full=core.q_star_reference(scal_full,rho*H,gamma,noise);compact=tr_bounds(cache,rho*H)
                                    gap=max(abs(full['q']-compact['lower']),abs(full['q']-compact['upper']))
                                    assert full['reference_valid'] and compact['valid'] and gap<=2e-8*max(1.,abs(full['q']))
                                    stats['max_full_lowrank_gap']=max(stats['max_full_lowrank_gap'],float(gap));stats['full_vs_lowrank_checks']+=1
                            closed_profiles.append(closed);taus_profiles.append(taus)
                        lo=min(x['lower'] for x in refs);hi=min(x['upper'] for x in refs)
                        nominal=all(x['status']=='bracketed' for x in refs)
                        accepted={m:np.all(np.stack([pr[m]>ta for pr,ta in zip(closed_profiles,taus_profiles)]),axis=0) for m in METHODS}
                        truth=np.where(nominal & (rhos<=lo),'safe',np.where(rhos>=hi,'infeasible','ambiguous'))
                        for ri in np.flatnonzero(truth=='ambiguous'):
                            outs=[tr_bounds(cache,float(rhos[ri]*prep[3])) for cache,prep in zip(caches,prepared)]
                            assert all(o['valid'] for o in outs)
                            if all(o['lower']>0. for o in outs):truth[ri]='safe'
                            elif any(o['upper']<0. for o in outs):truth[ri]='infeasible'
                            stats['grid_ambiguous_reference_queries']+=1
                        shared=dict(condition=cond,seed=seed,candidate=cand['candidate'],candidate_index=cand['candidate_index'],
                            phase_index=cand['phase_index'],beam_type=cand['beam_type'],gamma=gamma,
                            exact_rho_lower=lo,exact_rho_upper=hi,nominal_feasible=nominal,n_users=4)
                        for m in METHODS:
                            ids=np.flatnonzero(accepted[m]);radius=float(rhos[ids[-1]]) if ids.size else 0.
                            assert radius<=hi+1e-12
                            status=('nominal_infeasible' if not nominal else ('positive_grid_radius' if radius>0 else ('nominal_only' if ids.size else 'uncertified')))
                            rows.append(dict(**shared,method=m,budget=cfg['methods'][m],rho_cert=radius,
                                any_certified=bool(ids.size),certification_status=status,
                                retention=ratio(radius,hi) if nominal else None,retention_upper=ratio(radius,lo) if nominal else None))
                            bad=int(np.count_nonzero(accepted[m] & (truth!='safe')))
                            stats['grid_false_accepts']+=bad;assert bad==0
                            key=(cond,gamma,m)
                            curve=curves.setdefault(key,dict(accepted=np.zeros(len(rhos),int),reference=np.zeros(len(rhos),int),total=0))
                            curve['accepted']+=accepted[m];curve['reference']+=(truth=='safe');curve['total']+=1
                            dep=seed_deploy.setdefault((cond,seed,gamma,m),np.zeros(len(rhos),bool));dep|=accepted[m]
                        seed_deploy.setdefault((cond,seed,gamma,'exact'),np.zeros(len(rhos),bool))[:] |= truth=='safe'
                        for ri,rho in enumerate(rhos):
                            grid_writer.writerow(dict(condition=cond,seed=seed,candidate=cand['candidate'],gamma=gamma,rho=float(rho),
                                reference_status=str(truth[ri]),**{m+'_accepted':bool(accepted[m][ri]) for m in METHODS}))
                            stats['candidate_grid_rows']+=1
                        for ri in gate_ids:
                            gate_rows.append(dict(condition=cond,seed=seed,candidate=cand['candidate'],gamma=gamma,rho=float(rhos[ri]),
                                reference_status=str(truth[ri]),**{m+'_accepted':bool(accepted[m][ri]) for m in METHODS}))
                    ci_global+=1
                print(f'V6.9 {cond}: seed {seed}, {ci_global}/{candidate_total} candidates complete',flush=True)
    assert stats['grid_false_accepts']==0 and stats['nominal_ambiguous_user_queries']==0
    lookup={(r['condition'],r['seed'],r['gamma'],r['method']):[] for r in rows}
    for r in rows:lookup[r['condition'],r['seed'],r['gamma'],r['method']].append(r)
    for (cond,seed,gamma,m),items in lookup.items():
        options=[r for r in items if r['any_certified']]
        selected=min(options,key=lambda r:(-r['rho_cert'],r['candidate_index'])) if options else None
        oracle_lo=max(r['exact_rho_lower'] for r in items);oracle_hi=max(r['exact_rho_upper'] for r in items)
        has=selected is not None
        sr=dict(condition=cond,seed=seed,gamma=gamma,method=m,budget=cfg['methods'][m],n_candidates=len(items),
            has_selection=has,selected_candidate=selected['candidate'] if has else None,
            selected_candidate_index=selected['candidate_index'] if has else None,
            rho_cert=selected['rho_cert'] if has else 0.,
            selected_exact_lower=selected['exact_rho_lower'] if has else None,
            selected_exact_upper=selected['exact_rho_upper'] if has else None,
            oracle_exact_lower=oracle_lo,oracle_exact_upper=oracle_hi,
            certified_oracle_retention=ratio(selected['rho_cert'],oracle_hi) if has else None,
            selected_oracle_retention_lower=ratio(selected['exact_rho_lower'],oracle_hi) if has else None,
            selected_oracle_retention_upper=min(1.,ratio(selected['exact_rho_upper'],oracle_lo)) if has and oracle_lo>0 else None,
            selection_regret_lower=max(0.,oracle_lo-selected['exact_rho_upper']) if has else None,
            selection_regret_upper=max(0.,oracle_hi-selected['exact_rho_lower']) if has else None)
        scenario_rows.append(sr)
    coverage=[]
    for (cond,gamma,m),item in curves.items():
        dep=np.stack([seed_deploy[cond,seed,gamma,m] for seed in cfg['seeds']]).sum(axis=0)
        exdep=np.stack([seed_deploy[cond,seed,gamma,'exact'] for seed in cfg['seeds']]).sum(axis=0)
        for ri,rho in enumerate(rhos):
            n=int(item['accepted'][ri]);nf=int(item['reference'][ri])
            coverage.append(dict(condition=cond,gamma=gamma,rho=float(rho),method=m,budget=cfg['methods'][m],
                accepted=n,total=item['total'],reference_feasible=nf,feasible_coverage=ratio(n,nf),
                scenario_deployable=int(dep[ri]),scenario_total=len(cfg['seeds']),reference_scenario_deployable=int(exdep[ri])))
    seed_gates=[]
    for condition in cfg['conditions']:
        cond=condition['name']
        for seed in cfg['seeds']:
            for gamma in cfg['gammas']:
                for rho in cfg['deployment_gates']:
                    rs=[r for r in gate_rows if r['condition']==cond and r['seed']==seed and r['gamma']==gamma and abs(r['rho']-rho)<1e-12]
                    assert len(rs)==12
                    nf=sum(r['reference_status']=='safe' for r in rs)
                    for m in METHODS:
                        n=sum(r[m+'_accepted'] for r in rs)
                        seed_gates.append(dict(condition=cond,seed=seed,gamma=gamma,rho=rho,method=m,
                            accepted=n,total=12,reference_feasible=nf,feasible_coverage=ratio(n,nf),
                            deployable=bool(n),reference_deployable=bool(nf)))
    cohort=[];paired=[]
    rlookup={(r['candidate'],r['gamma'],r['method']):r for r in rows}
    for condition in cfg['conditions']:
        cond=condition['name']
        for gamma in cfg['gammas']:
            for m in METHODS:
                rr=[r for r in rows if r['condition']==cond and r['gamma']==gamma and r['method']==m]
                sr=[r for r in scenario_rows if r['condition']==cond and r['gamma']==gamma and r['method']==m]
                gates={}
                for gate in cfg['deployment_gates']:
                    g=next(r for r in coverage if r['condition']==cond and r['gamma']==gamma and r['method']==m and abs(r['rho']-gate)<1e-12)
                    gates[f'{gate:.2f}']={k:g[k] for k in ('accepted','total','reference_feasible','feasible_coverage','scenario_deployable','scenario_total','reference_scenario_deployable')}
                cohort.append(dict(condition=cond,gamma=gamma,method=m,budget=cfg['methods'][m],n_candidates=len(rr),
                    n_nominal_feasible=sum(r['nominal_feasible'] for r in rr),n_valid_retention=sum(r['retention'] is not None for r in rr),
                    candidate_median_rho_cert=median(r['rho_cert'] for r in rr),candidate_mean_rho_cert=float(np.mean([r['rho_cert'] for r in rr])),
                    candidate_median_rho_cert_nominal_feasible=median(r['rho_cert'] for r in rr if r['nominal_feasible']),
                    candidate_median_retention=median(r['retention'] for r in rr),
                    scenario_median_best_rho_cert=median(r['rho_cert'] for r in sr),scenario_mean_best_rho_cert=float(np.mean([r['rho_cert'] for r in sr])),
                    n_selected=sum(r['has_selection'] for r in sr),
                    selected_oracle_retention_median=median(r['selected_oracle_retention_lower'] for r in sr),
                    selected_regret_upper_median=median(r['selection_regret_upper'] for r in sr),gate_coverage=gates))
            for m,base in cfg['statistics']['comparisons']:
                rr=[r for r in rows if r['condition']==cond and r['gamma']==gamma and r['method']==m]
                ds=[r['rho_cert']-rlookup[r['candidate'],gamma,base]['rho_cert'] for r in rr]
                paired.append(dict(condition=cond,gamma=gamma,method=m,baseline=base,n_pairs=len(ds),
                    n_radius_increased=sum(d>1e-12 for d in ds),n_radius_unchanged=sum(abs(d)<=1e-12 for d in ds),
                    n_radius_decreased=sum(d< -1e-12 for d in ds),mean_radius_difference=float(np.mean(ds)),
                    median_radius_difference=median(ds),max_radius_difference=float(max(ds)),min_radius_difference=float(min(ds))))
    stats_rows,paired_stats=bootstrap(cfg,scenario_rows,seed_gates)
    write_csv(OUT/'candidate_radii.csv',rows);write_csv(OUT/'user_radii.csv',users)
    write_csv(OUT/'user_exact_roots.csv',root_rows);write_csv(OUT/'six_scalar_descriptors.csv',descriptors)
    write_csv(OUT/'scenario_best_radii.csv',scenario_rows);write_csv(OUT/'deployment_gates.csv',gate_rows)
    write_csv(OUT/'coverage_curves.csv',coverage);write_csv(OUT/'seed_gate_metrics.csv',seed_gates)
    write_csv(OUT/'cohort_summary.csv',cohort);write_csv(OUT/'paired_radius_gains.csv',paired)
    write_csv(OUT/'seed_bootstrap_metrics.csv',stats_rows);write_csv(OUT/'paired_seed_bootstrap.csv',paired_stats)
    summary=dict(protocol=cfg,self_checks=stats,cohort_summaries=cohort,paired_radius_gains=paired,
        seed_bootstrap_metrics=stats_rows,paired_seed_bootstrap=paired_stats,
        row_counts=dict(candidate_radii=len(rows),user_radii=len(users),user_exact_roots=len(root_rows),
                        six_scalar_descriptors=len(descriptors),candidate_grid=stats['candidate_grid_rows'],
                        scenario_best_radii=len(scenario_rows),deployment_gates=len(gate_rows)),
        elapsed_seconds=time.perf_counter()-start)
    write_json(OUT/'summary.json',summary);make_figures(cfg,coverage,stats_rows,paired_stats);write_report(summary)
    outputs={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in OUT.rglob('*') if p.is_file() and p.name!='output_manifest.json'}
    write_json(OUT/'output_manifest.json',dict(output_sha256=outputs))
    return summary


def bootstrap(cfg,scenario_rows,seed_gates):
    seeds=cfg['seeds'];B=cfg['statistics']['bootstrap_replicates']
    rng=np.random.default_rng(cfg['statistics']['bootstrap_seed']);indices=rng.integers(0,len(seeds),(B,len(seeds)))
    results=[];paired=[]
    sr={(r['condition'],r['seed'],r['gamma'],r['method']):r for r in scenario_rows}
    sg={(r['condition'],r['seed'],r['gamma'],r['rho'],r['method']):r for r in seed_gates}
    settings=[c['name'] for c in cfg['conditions']]+['pooled_seed_cluster']
    def emit(cond,gamma,rho,m,metric,vec,den=None):
        vec=np.asarray(vec,float)
        if den is None:
            mean=float(vec.mean());boot=vec[indices].mean(axis=1)
        else:
            den=np.asarray(den,float);mean=ratio(vec.sum(),den.sum())
            bd=den[indices].sum(axis=1);bn=vec[indices].sum(axis=1)
            boot=np.divide(bn,bd,out=np.full(B,np.nan),where=bd>0)
        low,high=ci(boot)
        results.append(dict(condition=cond,gamma=gamma,rho=rho,method=m,metric=metric,n_seed_clusters=len(seeds),
            estimate=mean,seed_median=float(np.median(vec)) if den is None else None,
            ci_low=low,ci_high=high,bootstrap_valid_replicates=int(np.count_nonzero(np.isfinite(boot)))))
        return vec,boot
    for cond in settings:
        groups=[c['name'] for c in cfg['conditions']] if cond=='pooled_seed_cluster' else [cond]
        for gamma in cfg['gammas']:
            vectors={};boots={}
            for m in METHODS:
                vec=np.array([np.mean([sr[c,seed,gamma,m]['rho_cert'] for c in groups]) for seed in seeds])
                vectors[m],boots[m]=emit(cond,gamma,None,m,'best_certified_radius',vec)
            for m,base in cfg['statistics']['comparisons']:
                diff=vectors[m]-vectors[base];low,high=ci(boots[m]-boots[base])
                paired.append(dict(condition=cond,gamma=gamma,rho=None,method=m,baseline=base,metric='best_certified_radius_difference',
                    n_seed_clusters=len(seeds),estimate=float(diff.mean()),seed_median=float(np.median(diff)),ci_low=low,ci_high=high))
            for gate in cfg['deployment_gates']:
                vect={};boot={}
                for m in METHODS:
                    accepted=np.array([sum(sg[c,seed,gamma,gate,m]['accepted'] for c in groups) for seed in seeds],float)
                    refs=np.array([sum(sg[c,seed,gamma,gate,m]['reference_feasible'] for c in groups) for seed in seeds],float)
                    vect[m],boot[m]=emit(cond,gamma,gate,m,'accepted_fraction_all_candidates',accepted/(12*len(groups)))
                    emit(cond,gamma,gate,m,'coverage_reference_feasible',accepted,refs)
                    deploy=np.array([np.mean([sg[c,seed,gamma,gate,m]['deployable'] for c in groups]) for seed in seeds],float)
                    emit(cond,gamma,gate,m,'deployable_scenario_fraction',deploy)
                for m,base in cfg['statistics']['comparisons']:
                    diff=vect[m]-vect[base];low,high=ci(boot[m]-boot[base])
                    paired.append(dict(condition=cond,gamma=gamma,rho=gate,method=m,baseline=base,
                        metric='accepted_fraction_difference',n_seed_clusters=len(seeds),estimate=float(diff.mean()),
                        seed_median=float(np.median(diff)),ci_low=low,ci_high=high))
    return results,paired


def make_figures(cfg,coverage,stats,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    colors={'Q_old':'#929292','Q_G':'#2359A0','Q_GH':'#1B9E77','L_quad':'#D88718','Q_GK':'#8A53A1','Q_GHK':'#C54343'}
    def save(fig,name):
        for ext in ('png','svg','pdf'):fig.savefig(figdir/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    # Matched rows and scales across all conditions and SINR targets; full rho range retained.
    fig,axes=plt.subplots(3,3,figsize=(11.2,9.0),sharex=True,sharey=True)
    for i,c in enumerate(cfg['conditions']):
        for j,gamma in enumerate(cfg['gammas']):
            ax=axes[i,j]
            for m in ('Q_old','Q_G','L_quad','Q_GHK'):
                rs=[r for r in coverage if r['condition']==c['name'] and r['gamma']==gamma and r['method']==m]
                ax.step([r['rho'] for r in rs],[r['accepted']/r['total'] for r in rs],where='post',label=NAMES[m],color=colors[m],lw=1.4)
            rs=[r for r in coverage if r['condition']==c['name'] and r['gamma']==gamma and r['method']=='Q_G']
            ax.step([r['rho'] for r in rs],[r['reference_feasible']/r['total'] for r in rs],where='post',label='Exact reference',color='black',ls='--',lw=1.2)
            ax.set(xlim=(0,1),ylim=(-.02,1.02),title=f"{c['label']} | gamma={gamma:g}");ax.grid(alpha=.2)
            if i==2:ax.set_xlabel('Relative error budget rho')
            if j==0:ax.set_ylabel('Accepted fraction of 240 candidates')
    axes[0,0].legend(fontsize=8,loc='upper right')
    fig.tight_layout();save(fig,'confirmation_deployment_curves')
    # Independent-seed mean and percentile CI; exact best is available in CSV, no false exact CI.
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.5),sharey=True)
    shown=('Q_old','Q_G','L_quad','Q_GHK')
    for ax,c in zip(axes,cfg['conditions']):
        for k,m in enumerate(shown):
            rr=[next(r for r in stats if r['condition']==c['name'] and r['gamma']==g and r['method']==m and r['metric']=='best_certified_radius') for g in cfg['gammas']]
            xs=np.arange(3)+(k-1.5)*.12;ys=np.array([r['estimate'] for r in rr])
            err=np.array([[y-r['ci_low'] for y,r in zip(ys,rr)],[r['ci_high']-y for y,r in zip(ys,rr)]])
            ax.errorbar(xs,ys,yerr=err,fmt='o',capsize=3,color=colors[m],label=NAMES[m],ms=4)
        ax.set(xticks=np.arange(3),xticklabels=['0.5','1','2'],xlabel='SINR target gamma',title=c['label']);ax.grid(alpha=.2,axis='y')
    axes[0].set_ylabel('Mean best certified rho across 20 seeds')
    axes[-1].legend(fontsize=8)
    fig.tight_layout();save(fig,'confirmation_best_radius_ci')
    # Paired gains from the same bootstrap resamples, showing complete presets.
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.5),sharey=True)
    pairs=(('Q_G','Q_old'),('Q_GK','L_quad'),('Q_GHK','L_quad'))
    pc=['#2359A0','#8A53A1','#C54343']
    for ax,c in zip(axes,cfg['conditions']):
        for k,(m,base) in enumerate(pairs):
            rr=[next(r for r in paired if r['condition']==c['name'] and r['gamma']==g and r['method']==m and r['baseline']==base and r['metric']=='best_certified_radius_difference') for g in cfg['gammas']]
            xs=np.arange(3)+(k-1)*.14;ys=np.array([r['estimate'] for r in rr])
            err=np.array([[y-r['ci_low'] for y,r in zip(ys,rr)],[r['ci_high']-y for y,r in zip(ys,rr)]])
            ax.errorbar(xs,ys,yerr=err,fmt='o',capsize=3,color=pc[k],label=f'{NAMES[m]} minus {NAMES[base]}',ms=4)
        ax.axhline(0,color='black',lw=.7);ax.set(xticks=np.arange(3),xticklabels=['0.5','1','2'],xlabel='SINR target gamma',title=c['label']);ax.grid(alpha=.2,axis='y')
    axes[0].set_ylabel('Paired mean increase in best certified rho')
    axes[-1].legend(fontsize=7.5)
    fig.tight_layout();save(fig,'confirmation_paired_radius_gains')


def write_report(summary):
    cfg=summary['protocol']
    lines=['# V6.9 independent-seed communication confirmation','','The frozen protocol is results_v69/engineering/config.json. '
        'Three prescribed conditions share 20 new channel seeds 6101–6120. Every condition retains all 12 jointly generated '
        'four-user candidates per seed, all three SINR targets and the full 201-point relative-error grid. '
        'The 20 seeds are the independent statistical units; shared-seed conditions, candidates and repeated operating points remain clustered.','',
        'Normalized Rayleigh balanced/cross-link .9 and correlated Rician K3/rho-correlation .7 are sensitivity settings with '
        'explicit channel laws. They are not a calibrated geographic or hardware model. Per-station power is one and each stream power is .5.','',
        'Candidate selection maximizes the certified grid radius with ties broken by candidate index alone. '
        'The selected candidate exact bracket and same-pool oracle bracket support conservative selection retention and regret intervals. '
        'An uncertified pool has a separate no-selection flag. Nominally infeasible and nominal-only states are distinguished.','',
        'All confidence intervals use 4000 fixed-seed paired percentile bootstrap resamples of entire channel seeds. '
        'Feasible-candidate coverage uses a ratio of cluster sums, not an average of ratios with zero-denominator seeds dropped. '
        'The pooled result keeps the three conditions of each seed together, so it still has 20 seed clusters.','',
        '## Radius and deployment summary','','|Condition|gamma|Method|Median candidate rho|Mean best rho|Median best rho|Nominal feasible / 240|',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in summary['cohort_summaries']:
        lines.append(f"|{r['condition']}|{r['gamma']:g}|{r['method']}|{r['candidate_median_rho_cert']:.4f}|{r['scenario_mean_best_rho_cert']:.4f}|{r['scenario_median_best_rho_cert']:.4f}|{r['n_nominal_feasible']}|")
    lines.extend(['','## All deployment gates','','|Condition|gamma|rho|Method|Accepted / 240|Reference feasible|Deployable seeds / 20|','|---|---:|---:|---|---:|---:|---:|'])
    for r in summary['cohort_summaries']:
        for rho,g in r['gate_coverage'].items():
            lines.append(f"|{r['condition']}|{r['gamma']:g}|{rho}|{r['method']}|{g['accepted']}|{g['reference_feasible']}|{g['scenario_deployable']}|")
    lines.extend(['','## Paired best-radius differences','','|Condition|gamma|Method − baseline|Mean difference|95% CI|','|---|---:|---|---:|---|'])
    for r in summary['paired_seed_bootstrap']:
        if r['metric']=='best_certified_radius_difference':
            lines.append(f"|{r['condition']}|{r['gamma']:g}|{r['method']} − {r['baseline']}|{r['estimate']:.5f}|[{r['ci_low']:.5f}, {r['ci_high']:.5f}]|")
    lines.extend(['','## Verification','','```json',json.dumps(summary['self_checks'],indent=2),'```','',
        'CSV files preserve candidate/user radii, exact root brackets, gamma-independent descriptors, selected-candidate/oracle brackets, '
        'all gates and curves, seed metrics and paired bootstrap intervals. candidate_grid.csv.gz stores every candidate-grid method decision '
        'with exact-bracket reference status. output_manifest.json hashes all fixed outputs. Figures are PNG/SVG/PDF.',
        'Floating computations retain the guarded double precision and residual validation of V6.8; no directed-rounding claim is made.'])
    (ROOT/'docs/V6.9_engineering_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--rerun',action='store_true');args=parser.parse_args()
    if (OUT/'summary.json').exists() and not args.rerun:raise SystemExit('Outputs exist; use --rerun explicitly')
    cfg=json.loads((OUT/'config.json').read_text(encoding='utf-8'))
    assert cfg['frozen_before_results'] and len(cfg['seeds'])>=20
    files=['engineering_v69.py','engineering_v68.py','core.py','experiments_c.py','h_certificate.py','summary_clients.py','v65_clients.py']
    write_json(OUT/'run_manifest.json',dict(config_sha256=hashlib.sha256((OUT/'config.json').read_bytes()).hexdigest(),
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
        numpy_version=np.__version__,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    summary=run(cfg)
    print(json.dumps(dict(status='passed',elapsed_seconds=summary['elapsed_seconds'],row_counts=summary['row_counts'],self_checks=summary['self_checks']),indent=2),flush=True)


if __name__=='__main__':main()
