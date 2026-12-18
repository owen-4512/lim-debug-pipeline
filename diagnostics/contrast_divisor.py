"""Tests of the divisor check (make_divisor_check_inputs.py), with the statistics of contrast_conditions.py.

2 x 2 design, V10 length control throughout:

                    V10 pieces   V11 pieces
  V10 sum           V10          div_only
  V11 sum           num_only     v10len

  numerator = effect of the new sum, averaged over both divisors
  divisor   = effect of the new piece counts, averaged over both sums
  numerator + divisor = total = v10len - V10;  numerator - divisor = num_only - div_only

Primary tests, fixed before the run (2026-12-11): numerator and divisor for MT surprisal (xent), log_TrtT,
pooled scope, segment level, paired and full = 4 two-sided tests, Holm-adjusted (p_holm_primary). Only the
segment level is primary, because only there the V10 -> V11 drop passed correction. The rest is exploratory;
q_bh adjusts over all rows of the same sample.

Writes OUT/contrasts.tsv, OUT/conditions.tsv (gain of each condition against the controls, with the shared
slope) and OUT/by_language.tsv (contributions by target language; they add up to the pooled gain).

Usage: python diagnostics/contrast_divisor.py --translog translog.json --out DIR --run NAME/SAMPLE=RUN_DIR:FEATURES_DIR ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'checks'))  # compare_runs
import compare_runs as cr
import contrast_conditions as cc

NAMES = ('V10', 'num_only', 'div_only', 'v10len')
CONTRASTS = {
    'total': {'V10': -1, 'v10len': 1},
    'numerator': {'V10': -.5, 'num_only': .5, 'div_only': -.5, 'v10len': .5},
    'divisor': {'V10': -.5, 'num_only': -.5, 'div_only': .5, 'v10len': .5},
    'numerator_minus_divisor': {'num_only': 1, 'div_only': -1},
    'interaction': {'V10': 1, 'num_only': -1, 'div_only': -1, 'v10len': 1},
    'numerator_at_V10_pieces': {'V10': -1, 'num_only': 1},
    'divisor_at_V10_sum': {'V10': -1, 'div_only': 1},
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', required=True)
    p.add_argument('--translog', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = {f'{n}/{s}' for n in NAMES for s in ('paired', 'full')}
    if {spec.split('=', 1)[0] for spec in a.run} != expected:
        raise SystemExit(f'--run must name exactly {sorted(expected)}')

    cc.CONTRASTS = CONTRASTS
    sys.argv = ['contrast_conditions.py', '--translog', a.translog, '--out', str(out / 'contrasts.tsv'), '--scopes', 'all',
                *[x for spec in a.run for x in ('--run', spec)]]
    cc.main()
    t = pd.read_csv(out / 'contrasts.tsv', sep='\t')
    if len(t) != 2 * len(cc.CASES) * 2 * len(CONTRASTS) or t.n_dropped.ne(0).any():
        raise SystemExit('contrasts incomplete, or the conditions scored different rows')
    t['primary'] = (t.contrast.isin(['numerator', 'divisor']) & t.model.eq('xent') & t.label.eq('log_TrtT') & t.level.eq('segment'))
    if t.primary.sum() != 4:
        raise SystemExit('expected four primary tests')
    t.loc[t.primary, 'p_holm_primary'] = multipletests(t.loc[t.primary, 'p_two_sided'], method='holm')[1]
    key = ['sample', 'level', 'label', 'model']
    d = t.pivot(index=key, columns='contrast', values='difference')
    if not (np.allclose(d.numerator + d.divisor, d.total, atol=1e-12)
            and np.allclose(d.numerator - d.divisor, d.numerator_minus_divisor, atol=1e-12)):
        raise SystemExit('numerator and divisor do not add up')
    t.to_csv(out / 'contrasts.tsv', sep='\t', index=False)

    translog = {}
    for items in json.loads(Path(a.translog).read_text(encoding='utf-8')).values():
        for s in items:
            translog[s['study'], s['session_id']] = s
    conditions, parts = [], []
    for spec in a.run:
        name, rest = spec.split('=', 1)
        condition, sample = name.split('/')
        run = cr.Run(name, *rest.rsplit(':', 1), translog)
        for case in cc.CASES:
            side, level, label = case
            keys, canon = run.rows(cr.GRAIN[side, level])
            for model in ('xent', 'tgt_surp'):
                s, converged = cc.gains(run, 'all', case, model)
                at = s.index.to_numpy()
                slopes = [run.task('all', case, fold)[side][level][label][f'control+{model}'][0]['params'][model] for fold in range(10)]
                ids = dict(condition=condition, sample=sample, level=level, label=label, model=model)
                conditions.append(dict(ids, n=len(s), gain=float(s.mean()), converged=converged, **cr.cluster(s.to_numpy(), canon[at]),
                                       slope=float(np.mean(slopes)), slope_min=float(min(slopes)), slope_max=float(max(slopes))))
                lang = [k.split('\x1f', 2)[1] for k in keys[at]]
                g = pd.DataFrame({'d': s.to_numpy(), 'tgt_lang': lang}).groupby('tgt_lang').d.agg(['size', 'mean', 'sum'])
                parts += [dict(ids, tgt_lang=l, n=int(r['size']), gain=r['mean'], contribution=r['sum'] / len(s)) for l, r in g.iterrows()]
        print(name, 'done', flush=True)
    pd.DataFrame(conditions).to_csv(out / 'conditions.tsv', sep='\t', index=False)
    pd.DataFrame(parts).to_csv(out / 'by_language.tsv', sep='\t', index=False)
    show = ['sample', 'contrast', 'difference', 'ci_low', 'ci_high', 'p_two_sided', 'p_holm_primary']
    print(t[t.model.eq('xent') & t.label.eq('log_TrtT') & t.level.eq('segment')][show].to_string(index=False))


if __name__ == '__main__':
    main()
