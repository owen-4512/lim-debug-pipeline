"""Exercise compare_runs.Run on real task pickles of one case and fold (local smoke runs).

The fold-0 task of every result set stands in for all ten folds, so the pooled numbers are not
results; the test checks that every comparison of the case is found, that row identities, deltas
and convergence flags line up, and that the source-group test runs.
Usage: python tests/test_compare_smoke.py RUN_DIR FEATURES TRANSLOG [case_index]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'checks'))
import compare_runs as cr  # noqa: E402


def main(run_dir, features, translog, case_index=0):
    case = cr.CASES[int(case_index)]
    tl = {}
    for _, items in json.loads(Path(translog).read_text(encoding='utf-8')).items():
        for s in items:
            tl[s['study'], s['session_id']] = s
    run = cr.Run('smoke', run_dir, features, tl)
    original = run.task
    run.task = lambda result_set, c, fold: original(result_set, c, 0)
    grain = cr.GRAIN[case[0], case[1]]
    key, canon = run.rows(grain)
    lpairs = sorted(run.task('lpair', case, 0))
    total = 0
    for scope in ['all'] + lpairs:
        comps = run.comparisons(scope, case)
        for (model, reference), (idx, delta, conv) in comps.items():
            idx, delta = np.asarray(idx), np.asarray(delta, float)
            assert len(idx) == len(delta) == 10 * len(set(idx)), (scope, model, reference)
            assert np.isfinite(delta).all(), (scope, model, reference)
            assert len(conv) == 10
            if scope != 'all':
                langs = {k.split('\x1f')[0] + '-' + k.split('\x1f')[1] for k in key[idx]}
                assert langs == {scope}, (scope, langs)
        refs = sorted({r for _, r in comps})
        print(f'{scope}: {len(comps)} comparisons, references {refs}, '
              f'all converged {all(all(c) for _, _, c in comps.values())}')
        total += len(comps)
        model, reference = next(iter(comps))
        idx, delta, _ = comps[model, reference]
        res = cr.cluster(np.asarray(delta, float), canon[np.asarray(idx)])
        print(f'   e.g. {model} vs {reference}: n={len(delta)}, mean={np.mean(delta):.5f}, {res}')
    print(f'PASS {total} comparisons for case {case} (per case: 530 / 6 on average)')


if __name__ == '__main__':
    main(*sys.argv[1:])
