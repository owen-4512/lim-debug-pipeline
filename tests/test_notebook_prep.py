"""Data preparation of the debug notebook against the lim_final run (V09 features).

Checks N2 (canonical source ids), N3 (folds) and the paired/full samples by executing the
notebook's own cells 0, 7, 11 and 12. wordfreq is replaced by a constant stub: frequencies do
not enter ids, folds or sample sizes.
Usage: python tests/test_notebook_prep.py RUN_DIR FEATURES REFERENCE TRANSLOG
  RUN_DIR = .../final_debug_20261203_SsnDzG0J (audit/final_folds.tsv, audit/sample_counts.tsv)
  Also runs the full sample without REFERENCE, as the Mogon full runs do.
"""
import json
import os
import sys
import types
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src_debug'))
import run_notebook  # noqa: E402

CASES = {'src_token_TrtS': ('src', 'token', 'log_TrtS'), 'src_segment_TrtS': ('src', 'segment', 'log_TrtS'),
         'tgt_token_TrtT': ('tgt', 'token', 'log_TrtT'), 'tgt_segment_TrtT': ('tgt', 'segment', 'log_TrtT'),
         'tgt_token_Dur': ('tgt', 'token', 'log_Dur'), 'tgt_segment_Dur': ('tgt', 'segment', 'log_Dur')}


def prepare(sample, features, reference, translog):
    stub = types.ModuleType('wordfreq')
    stub.word_frequency = lambda word, lang: 1e-4
    sys.modules['wordfreq'] = stub
    run_notebook.train_util_shim(HERE / 'author' / 'src' / 'train_util.py')
    os.environ.update(LIM_FEATURES=str(features), LIM_OUT='.', LIM_MODE='summary', LIM_TASK='-1',
                      LIM_TRANSLOG=str(translog), LIM_REFERENCE=str(reference), LIM_SAMPLE=sample, LIM_MGPT_EOS='0')
    nb = json.loads((HERE / 'src_debug' / 'result-analysis_debug.ipynb').read_text(encoding='utf-8'))
    ns = {'__name__': '__main__'}
    for cell in (0, 7, 11, 12):
        exec(compile(''.join(nb['cells'][cell]['source']), f'cell{cell}', 'exec'), ns)
    return ns


def sizes(data):
    return {(side, level): len(df) for side, by_level in data.items() for level, df in by_level.items()}


def main(run, features, reference, translog):
    run = Path(run)
    expected_folds = pd.read_csv(run / 'audit' / 'final_folds.tsv', sep='\t').set_index('canonical_src_seq_id').fold
    counts = pd.read_csv(run / 'audit' / 'sample_counts.tsv', sep='\t')
    for sample in ('full', 'paired'):
        ns = prepare(sample, features, reference, translog)
        folds = {g: k + 1 for k, fold in enumerate(ns['tests']) for g in fold['src']['token']['canonical_src_seq_id']}
        seqs = list(ns['random_seqs'])
        assert len(seqs) == len(expected_folds), (len(seqs), len(expected_folds))
        mine = {g: k + 1 for k, chunk in enumerate(__import__('numpy').array_split(seqs, 10)) for g in chunk}
        assert mine == expected_folds.to_dict(), 'fold assignment differs from lim_final'
        assert all(folds[g] == mine[g] for g in folds), 'test split differs from fold assignment'
        for case, (side, level, label) in CASES.items():
            frame = ns['data'][side][level]
            n = int(frame[label].notnull().sum())
            ref = counts[(counts.pipeline == 'DEBUG') & (counts['sample'] == sample) & (counts['case'] == case)]
            groups = frame.loc[frame[label].notnull(), 'canonical_src_seq_id'].nunique()
            assert n == int(ref.rows.iloc[0]), (sample, case, n, int(ref.rows.iloc[0]))
            assert groups == int(ref.source_groups.iloc[0]), (sample, case, groups)
            tr = sum(int(t[side][level][label].notnull().sum()) for t in ns['trains'])
            te = sum(int(t[side][level][label].notnull().sum()) for t in ns['tests'])
            assert te == n and tr == 9 * n, (case, tr, te, n)
        print('PASS', sample, 'folds and', len(CASES), 'case sizes match lim_final')
        if sample == 'full':
            full_sizes = sizes(ns['data'])
    # Mogon's full runs pass no reference; the TSV may contain blank lines (empty sessions).
    noref = sizes(prepare('full', features, '', translog)['data'])
    assert noref == full_sizes, (noref, full_sizes)
    print('PASS full without reference (as on Mogon): same sizes')


if __name__ == '__main__':
    main(*sys.argv[1:5])
