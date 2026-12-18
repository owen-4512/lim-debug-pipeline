"""Split the pooled ('all') comparisons of notebook runs by target language.

The pooled models share one slope per predictor over all languages, so a change in one language's
features can change the pooled effect in two ways: through the scores of its own test rows, and
through the shared coefficients that score all other rows. This script reads the per-row CV outputs
(tasks/all, tasks/surp) and writes, per run and comparison:

  by_language.tsv   per target language: rows, mean delta LLH, and contribution = sum of its deltas /
                    all rows (the contributions of a comparison add up to its pooled mean)
  drop_language.tsv the pooled mean and the source-group sign test without one language's test rows
                    (the models are still trained on all languages)
  slopes.tsv        mean and range over folds of the predictor's fixed coefficient

Usage: python diagnostics/split_by_language.py --translog translog.json --out DIR --run NAME=RUN_DIR:FEATURES_DIR ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'checks'))  # compare_runs
import compare_runs as cr


def read_run(name, directory, features, translog):
    run = cr.Run(name, directory, features, translog)
    if not run.debug:
        raise SystemExit(f'{name}: only debug runs are supported')
    return run


def slopes(run, case):
    side, level, label = case
    out = {}
    for result_set, prefix in (('all', ''), ('surp', cr.SURP[side] + '+')):
        for fold in range(10):
            for gp, (r,) in run.task(result_set, case, fold)[side][level][label].items():
                if gp != 'control':
                    out.setdefault((prefix + gp[8:], gp[8:]), []).append(float(r['params'][gp[8:]]))
                    if prefix:
                        out.setdefault((prefix + gp[8:], cr.SURP[side]), []).append(float(r['params'][cr.SURP[side]]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', required=True)
    p.add_argument('--translog', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--drop', nargs='*', default=['ja', 'zh'])
    p.add_argument('--side', choices=('src', 'tgt'), help='only the cases of this side')
    a = p.parse_args()
    translog = {}
    for items in json.loads(Path(a.translog).read_text(encoding='utf-8')).values():
        for s in items:
            translog[s['study'], s['session_id']] = s
    parts, drops, coefs = [], [], []
    for spec in a.run:
        name, rest = spec.split('=', 1)
        directory, features = rest.rsplit(':', 1)
        run = read_run(name, directory, features, translog)
        for case in [c for c in cr.CASES if a.side in (None, c[0])]:
            side, level, label = case
            keys, canon = run.rows(cr.GRAIN[side, level])
            lang = np.asarray([k.split('\x1f', 2)[1] for k in keys])
            for (model, reference), (idx, delta, conv) in run.comparisons('all', case).items():
                idx, delta = np.asarray(idx), np.asarray(delta, float)
                ids = dict(run=name, side=side, level=level, label=label, model=model, reference=reference)
                row_lang = lang[idx]
                g = pd.DataFrame({'d': delta, 'l': row_lang}).groupby('l').d.agg(['size', 'mean', 'sum'])
                for l, r in g.iterrows():
                    parts.append(dict(ids, tgt_lang=l, n=int(r['size']), mean=r['mean'], contribution=r['sum'] / len(delta)))
                for l in [None, *a.drop]:
                    keep = row_lang != l if l else np.ones(len(delta), bool)
                    drops.append(dict(ids, dropped=l or '-', n=int(keep.sum()), mean=float(delta[keep].mean()),
                                      converged=all(conv), **cr.cluster(delta[keep], canon[idx[keep]])))
            for (model, term), v in slopes(run, case).items():
                coefs.append(dict(run=name, side=side, level=level, label=label, model=model, term=term, folds=len(v),
                                  mean=np.mean(v), min=min(v), max=max(v)))
        print(f'{name}: done', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for fn, rows in (('by_language', parts), ('drop_language', drops), ('slopes', coefs)):
        pd.DataFrame(rows).to_csv(out / f'{fn}.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
