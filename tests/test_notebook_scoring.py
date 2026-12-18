"""Per-row held-out scores of the debug notebook (N1, N4, N5) against lim_final.

Runs the notebook's own cross_validate on one fold of lim_final's frozen DEBUG input table and
compares every test-row log density of the feature model and of its matched reference model.
Usage: python tests/test_notebook_scoring.py RUN_DIR [case] [fold] [features...]
"""
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src_debug'))
import run_notebook  # noqa: E402


def main(run, case='tgt_segment_TrtT', fold=1, *features):
    features = list(features) or ['y2y', 'y_ent']
    side, level, outcome = case.split('_')
    label = 'log_' + outcome
    stub = types.ModuleType('wordfreq')
    stub.word_frequency = lambda word, lang: 1e-4
    sys.modules['wordfreq'] = stub
    run_notebook.train_util_shim(HERE / 'author' / 'src' / 'train_util.py')
    cases = [('src', 'token', 'log_TrtS'), ('src', 'segment', 'log_TrtS'), ('tgt', 'token', 'log_TrtT'),
             ('tgt', 'segment', 'log_TrtT'), ('tgt', 'token', 'log_Dur'), ('tgt', 'segment', 'log_Dur')]
    task = cases.index((side, level, label)) * 10 + int(fold) - 1          # result set 'all'
    os.environ.update(LIM_MODE='cv', LIM_TASK=str(task), LIM_OUT='.', LIM_SAMPLE='full', LIM_MGPT_EOS='0')
    nb = json.loads((HERE / 'src_debug' / 'result-analysis_debug.ipynb').read_text(encoding='utf-8'))
    ns = {'__name__': '__main__'}
    for cell in (0, 9, 10, 14, 15):
        exec(compile(''.join(nb['cells'][cell]['source']), f'cell{cell}', 'exec'), ns)
    cell16 = ''.join(nb['cells'][16]['source']).split("if LIM['mode'] == 'cv':")[0]
    exec(compile(cell16, 'cell16', 'exec'), ns)

    run = Path(run)
    d = pd.read_csv(run / 'inputs' / 'DEBUG' / 'full' / f'{case}.tsv', sep='\t')
    d = d.rename(columns={'y': label, 'seg_len': f'{side}_seg_len', 'freq': f'{side}_freq', 'posq': f'{side}_posq',
                          'mgpt_lim': f'{side}_surp', 'nllb_lim': 'xent'})
    train, test = d[d.fold != int(fold)], d[d.fold == int(fold)]
    trains, tests = [None] * 10, [None] * 10
    trains[int(fold) - 1], tests[int(fold) - 1] = {side: {level: train}}, {side: {level: test}}
    ns['trains'], ns['tests'] = trains, tests
    rename = {'tgt_surp': 'mgpt_lim', 'src_surp': 'mgpt_lim', 'xent': 'nllb_lim'}
    start = time.time()
    results = ns['cross_validate'](trains, tests, ns['control_features'], {side: features})
    print(f'fits took {time.time() - start:.0f}s')
    scores = pd.read_csv(run / 'fits' / 'DEBUG' / 'full' / f'{case}.all' / f'{int(fold):02d}.scores.tsv.gz', sep='\t')
    scores = scores.set_index('published_line')
    worst = 0.0
    for ft in features:
        r = results[side][level][label][f'control+{ft}'][0]
        lines = d.loc[r['test_index'], 'published_line'].to_numpy()
        model = rename.get(ft, ft)
        ours = np.asarray(r['test_llh'])
        ref = ours - np.asarray(r['test_llh_delta'])
        theirs, theirs_ref = scores.loc[lines, model].to_numpy(), scores.loc[lines, f'control__on__{model}'].to_numpy()
        expected = int(scores[f'usable__{model}'].sum())
        assert len(lines) == expected, (ft, len(lines), expected)
        assert list(r['test_groups']) == list(d.loc[r['test_index'], 'canonical_src_seq_id'])
        diff = max(np.max(np.abs(ours - theirs)), np.max(np.abs(ref - theirs_ref)))
        worst = max(worst, diff)
        print(f'{ft}: {len(lines)} rows, converged={r["converged"]}, max |difference| = {diff:.2e}, '
              f'mean delta ours {np.mean(r["test_llh_delta"]):.6f} lim_final {np.mean(theirs - theirs_ref):.6f}')
    assert worst < 1e-4, worst
    print('PASS per-row scores match lim_final')


if __name__ == '__main__':
    main(*sys.argv[1:])
