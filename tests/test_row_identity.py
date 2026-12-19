"""compare_runs.py maps test_index to rows of the grain TSV by position and recomputes the
canonical source id from translog. Check both against the notebooks' own data frames, and check
that the debug notebook's paired sample holds every row of its reference.
Usage: python tests/test_row_identity.py FEATURES AUTHOR_REFERENCE DEBUG_REFERENCE TRANSLOG
  buggy notebook on AUTHOR_REFERENCE (author/reference); debug notebook on FEATURES, paired sample,
  with DEBUG_REFERENCE = the output of src_debug/make_paired_reference.py for FEATURES (E11 changes
  tgt_token_ids, so author/reference would silently leave the zh/ja rows out of the sample)
"""
import json
import os
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'checks'))
sys.path.insert(0, str(HERE / 'src_debug'))
import compare_runs  # noqa: E402
import run_notebook  # noqa: E402


def frames(variant, features, reference, translog, cells):
    stub = types.ModuleType('wordfreq')
    stub.word_frequency = lambda word, lang: 1e-4
    sys.modules['wordfreq'] = stub
    run_notebook.train_util_shim(HERE / 'author' / 'src' / 'train_util.py')
    os.environ.update(LIM_FEATURES=str(features), LIM_OUT='.', LIM_MODE='summary', LIM_TASK='-1',
                      LIM_TRANSLOG=str(translog), LIM_REFERENCE=str(reference), LIM_SAMPLE='paired',
                      LIM_MGPT_EOS='0', LIM_TABLES='')
    notebook = 'src_debug/result-analysis_debug.ipynb' if variant == 'debug' else 'notebooks/result-analysis.buggy.ipynb'
    nb = json.loads((HERE / notebook).read_text(encoding='utf-8'))
    ns = {'__name__': '__main__'}
    for cell in cells:
        exec(compile(''.join(nb['cells'][cell]['source']), f'cell{cell}', 'exec'), ns)
    return ns['data']


def check(variant, features, reference, translog, cells):
    data = frames(variant, features, reference, translog, cells)
    tl = {}
    for _, items in json.loads(Path(translog).read_text(encoding='utf-8')).items():
        for s in items:
            tl[s['study'], s['session_id']] = s
    run = compare_runs.Run.__new__(compare_runs.Run)
    run.features, run.translog, run._rows, run._canon = Path(features), tl, {}, {}
    for (side, level), grain in compare_runs.GRAIN.items():
        frame = data[side][level]
        key, canon = run.rows(grain)
        idx = frame.index.to_numpy()
        assert idx.max() < len(key), (side, level)
        cols = [c for c in compare_runs.META if c in frame.columns]
        mine = frame[cols].astype(str).agg('\x1f'.join, axis=1).to_numpy()
        theirs = np.array(['\x1f'.join(k.split('\x1f')[compare_runs.META.index(c)] for c in cols) for k in key[idx]])
        bad = int((mine != theirs).sum())
        line = f'{variant} {side}/{level} ({grain}): {len(frame)} rows, META columns compared {len(cols)}, mismatches {bad}'
        if 'canonical_src_seq_id' in frame.columns:
            cbad = int((frame['canonical_src_seq_id'].to_numpy() != canon[idx]).sum())
            line += f', canonical id mismatches {cbad}'
            assert cbad == 0, line
        print(line)
        assert bad == 0 and len(cols) >= 6, line
        assert frame.index.is_unique, line
        if variant == 'debug' and level == 'token':
            # coverage: at the word level every row of the reference is one row of the sample
            with open(Path(reference) / f'nllb-features-{grain}.tsv', encoding='utf-8') as f:
                expected = sum(1 for row in f if row.strip()) - 1
            assert len(frame) == expected, f'{line}; reference has {expected} rows'


def main(features, author_reference, debug_reference, translog):
    check('buggy', author_reference, author_reference, translog, (0, 7))
    check('debug', features, debug_reference, translog, (0, 7, 11))
    print('PASS test_index is the grain-TSV row position; canonical ids agree; the paired sample is complete')


if __name__ == '__main__':
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:5])
