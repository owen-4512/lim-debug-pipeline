"""Test differences between diagnostic conditions on identical held-out rows.

For a comparison 'surprisal vs control', every run gives each test row a gain (delta LLH). Two runs are
compared by the difference of these gains on the rows both scored. Unit of inference: the source sentence
(two-sided sign flip, 19,999 draws, seed 44, plus-one corrected; 1,999 bootstrap draws for the interval),
as in compare_runs.py.

Primary tests, fixed before the run (2026-12-11): contrast sum_vs_mean_drop, MT surprisal (xent), log_TrtT,
pooled scope, token and segment level, paired and full sample = 4 tests, Holm-adjusted (p_holm_primary).
Everything else is exploratory; q_bh adjusts over all rows of the output table with the same sample.

A contrast is a weighted sum of runs. 'sum_vs_mean_drop' asks the question of the sum check directly:
(v11sum - v10sum) - (V11 - V10) > 0 means that the V10 -> V11 drop is smaller with sums than with means.

Usage: python diagnostics/contrast_conditions.py --translog translog.json --out FILE.tsv --run NAME/SAMPLE=RUN_DIR:FEATURES_DIR ...
Contrasts whose runs are not all given are skipped and listed.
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

CONTRASTS = {
    'E11_mean': {'V11': 1, 'V10': -1},
    'E11_zh_only': {'zh_only': 1, 'V10': -1},
    'E11_ja_only': {'ja_only': 1, 'V10': -1},
    'length_control_mean': {'V11': 1, 'v10len': -1},
    'E11_sum': {'v11sum': 1, 'v10sum': -1},
    'E11_sum_v10len': {'v11sum_v10len': 1, 'v10sum': -1},
    'sum_vs_mean_V10': {'v10sum': 1, 'V10': -1},
    'sum_vs_mean_V11': {'v11sum': 1, 'V11': -1},
    'sum_vs_mean_drop': {'v11sum': 1, 'v10sum': -1, 'V11': -1, 'V10': 1},
}
CASES = [c for c in cr.CASES if c[0] == 'tgt']


def two_sided(sums):
    values = np.asarray(sums, float)
    target = abs(values.sum())
    tol = 100 * np.finfo(float).eps * target
    rng, hits = np.random.default_rng(cr.SEED), 0
    for start in range(0, cr.DRAWS, 64):
        signs = 2 * rng.integers(0, 2, size=(min(64, cr.DRAWS - start), len(values)), dtype=np.int8) - 1
        hits += np.count_nonzero(np.abs(signs @ values) >= target - tol)
    return float((hits + 1) / (cr.DRAWS + 1))


def gains(run, scope, case, model):
    """Gain per row position of one single-predictor model against the control, over the ten folds."""
    side, level, label = case
    index, delta, converged = [], [], True
    for fold in range(10):
        task = run.task('all' if scope == 'all' else 'lpair', case, fold)
        if scope != 'all' and scope not in task:
            return None
        r, = (task if scope == 'all' else task[scope])[side][level][label][f'control+{model}']
        index += list(r['test_index'])
        delta += list(r['test_llh_delta'])
        converged &= bool(r['converged'])
    s = pd.Series(np.asarray(delta, float), index=index)
    if s.index.has_duplicates or not np.isfinite(s).all():
        raise SystemExit(f'{run.name} {scope} {case} {model}: duplicate rows or missing gains')
    return s, converged


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', required=True)
    p.add_argument('--translog', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--scopes', nargs='*', default=['all', 'en-da', 'en-de', 'en-es', 'en-hi', 'en-zh', 'da-en'])
    a = p.parse_args()
    translog = {}
    for items in json.loads(Path(a.translog).read_text(encoding='utf-8')).values():
        for s in items:
            translog[s['study'], s['session_id']] = s
    runs = {}
    for spec in a.run:
        name, rest = spec.split('=', 1)
        directory, features = rest.rsplit(':', 1)
        runs[name] = cr.Run(name, directory, features, translog)
    records, skipped = [], set()
    for sample in ('paired', 'full'):
        for case in CASES:
            side, level, label = case
            for model in ('xent', 'tgt_surp'):
                for scope in a.scopes:
                    cache = {}

                    def get(condition):
                        if condition not in cache:
                            run = runs.get(f'{condition}/{sample}')
                            # the ja/zh diagnostic refitted the pooled models only
                            has = run is not None and (scope == 'all' or (run.dir / 'tasks/lpair').is_dir())
                            cache[condition] = gains(run, scope, case, model) if has else None
                        return cache[condition]

                    for name, weights in CONTRASTS.items():
                        parts = {c: get(c) for c in weights}
                        if any(v is None for v in parts.values()):
                            skipped.add((name, sample, scope))
                            continue
                        common = None
                        for s, _ in parts.values():
                            common = s.index if common is None else common.intersection(s.index)
                        diff = sum(w * parts[c][0].loc[common].to_numpy() for c, w in weights.items())
                        first = runs[f'{next(iter(weights))}/{sample}']
                        groups = first.rows(cr.GRAIN[side, level])[1][np.asarray(common)]
                        stats = cr.cluster(diff, groups)
                        sums = pd.DataFrame({'d': diff, 'g': groups}).groupby('g').d.sum().to_numpy()
                        records.append(dict(sample=sample, contrast=name, scope=scope, level=level, label=label, model=model,
                                            n=len(common), n_dropped=max(len(s) for s, _ in parts.values()) - len(common),
                                            difference=float(diff.mean()), ci_low=stats['ci_low'], ci_high=stats['ci_high'],
                                            p_two_sided=two_sided(sums), n_source_groups=stats['n_source_groups'],
                                            converged=all(c for _, c in parts.values()),
                                            **{f'mean_{c}': float(parts[c][0].loc[common].mean()) for c in weights}))
        print(sample, 'done', flush=True)
    t = pd.DataFrame(records)
    for _, ix in t.groupby('sample').groups.items():
        t.loc[ix, 'q_bh'] = multipletests(t.loc[ix, 'p_two_sided'], method='fdr_bh')[1]
    t['primary'] = (t.contrast.eq('sum_vs_mean_drop') & t.model.eq('xent') & t.label.eq('log_TrtT') & t.scope.eq('all'))
    t['p_holm_primary'] = np.nan
    if t.primary.any():
        t.loc[t.primary, 'p_holm_primary'] = multipletests(t.loc[t.primary, 'p_two_sided'], method='holm')[1]
    fixed = ['sample', 'contrast', 'scope', 'level', 'label', 'model', 'n', 'n_dropped', 'difference', 'ci_low', 'ci_high',
             'p_two_sided', 'primary', 'p_holm_primary', 'q_bh', 'n_source_groups', 'converged']
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t[fixed + [c for c in t.columns if c not in fixed]].to_csv(a.out, sep='\t', index=False)
    if skipped:
        print('skipped (runs not given or without language-pair fits):', sorted({(n, 'all' if s == 'all' else 'pairs') for n, _, s in skipped}))
    print(len(t), 'contrasts written to', a.out)


if __name__ == '__main__':
    main()
