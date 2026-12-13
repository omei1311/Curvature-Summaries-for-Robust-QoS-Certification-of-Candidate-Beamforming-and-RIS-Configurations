"""Change only the interference envelope in the GK-D directional component."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATIC = ROOT / 'results_v633_fresh_validation/static/user_endpoints.csv'
sys.path.insert(0, str(ROOT / 'results_v633_fresh_validation'))
import run_static as baseline


def directional_cap(context, rules):
    rules._ensure_ldir_joint(context)
    lo, _, sin_mid, cos_mid, width = rules.theta_tables()
    alpha, beta, beta0 = (context[key] for key in ('alpha', 'beta', 'beta0'))
    delta = np.sqrt(max(0.0, beta0**2 - alpha**2))
    weber = np.where(delta * sin_mid >= alpha * cos_mid,
                     alpha * sin_mid + delta * cos_mid, beta0)
    cap = np.minimum(beta0, weber + (alpha + beta) * width / 2.0)
    assert np.all(cap + 8 * np.finfo(float).eps * max(1.0, beta0)
                  >= context['joint_unit'])
    original = context['ldir_joint']
    context['ldir_joint'] = dict(original, a_L=context['p'] * lo**2 - context['gamma'] * cap**2)


def run(out, static=DEFAULT_STATIC):
    cfg = json.loads((ROOT / baseline.CONFIG).read_text(encoding='utf-8'))
    with static.open(newline='') as handle:
        frozen = {(int(r['seed']), int(r['candidate']), int(r['user'])):
                  (int(r['GK_dir']), int(r['EXACT_TR_FAST']))
                  for r in csv.DictReader(handle) if float(r['gamma']) == 0.5}
    methods, generator = baseline.benchmark.load_methods(ROOT, baselines_only=False, fast_exact=True)
    import fair_rules as rules

    out.mkdir(parents=True, exist_ok=False)
    gamma, noise = 0.5, cfg['noise_power']
    gk = methods['GK_dir']
    seed_rows, user_rows, candidate_rows = [], [], []
    with threadpool_limits(limits=1, user_api='blas'):
        for seed in baseline.SEEDS:
            pairs = []
            for ci, candidate in enumerate(generator.candidates(seed, cfg['base_network'], cfg)):
                user_pairs = []
                for ui, (b, h, C) in enumerate(candidate['users']):
                    ctx = gk.prepare_warm(b, h, C, gamma, noise)
                    joint = baseline.endpoint(gk.accepted, ctx)
                    archived_joint, exact = frozen[seed, ci, ui]
                    assert joint == archived_joint and joint <= exact
                    directional_cap(ctx, rules)
                    weber = baseline.endpoint(gk.accepted, ctx)
                    for level in {0, 60, max(0, weber), min(200, weber + 1)}:
                        assert gk.accepted(ctx, float(baseline.GRID[level])) == (level <= weber)
                    assert -1 <= weber <= joint
                    row = {'seed': seed, 'candidate': ci, 'user': ui,
                           'weber_endpoint': weber, 'joint_endpoint': joint, 'reference_endpoint': exact}
                    user_rows.append(row)
                    user_pairs.append((weber, joint))
                pairs.append(tuple(min(values) for values in zip(*user_pairs)))
                candidate_rows.append(dict(seed=seed, candidate=ci, weber_endpoint=pairs[-1][0],
                                           joint_endpoint=pairs[-1][1]))
            weber, joint = zip(*pairs)
            seed_rows.append(dict(seed=seed, weber_endpoint=max(weber), joint_endpoint=max(joint),
                                  weber_candidates=sum(x >= 60 for x in weber),
                                  joint_candidates=sum(x >= 60 for x in joint)))
    diffs = np.array([(max(0, x['joint_endpoint']) - max(0, x['weber_endpoint'])) * 0.005
                      for x in seed_rows])
    stat = cfg['statistics']
    draws = np.random.default_rng(stat['bootstrap_seed']).integers(
        len(diffs), size=(stat['bootstrap_replicates'], len(diffs)))
    report = dict(
        gamma=gamma, gate=0.3, seeds=[8301, 8400], archived_gk_d_endpoint_matches=len(user_rows),
        improved_user_endpoints=sum(x['joint_endpoint'] > x['weber_endpoint'] for x in user_rows),
        improved_candidate_endpoints=sum(x['joint_endpoint'] > x['weber_endpoint'] for x in candidate_rows),
        improved_pool_endpoints=int(np.count_nonzero(diffs)),
        mean_delta=float(diffs.mean()), ci95=np.quantile(diffs[draws].mean(axis=1), [0.025, 0.975]).tolist(),
        **{method: dict(mean_pool_best_rho=float(np.mean([max(0, x[method + '_endpoint']) * 0.005
                                                         for x in seed_rows])),
                        gate_candidates=sum(x[method + '_candidates'] for x in seed_rows),
                        gate_pools=sum(x[method + '_candidates'] > 0 for x in seed_rows))
           for method in ('weber', 'joint')},
    )
    for name, rows in (('users', user_rows), ('candidates', candidate_rows), ('pools', seed_rows)):
        with (out / f'{name}.csv').open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--static-endpoints', type=Path, default=DEFAULT_STATIC)
    args = parser.parse_args()
    run(args.out, args.static_endpoints)
