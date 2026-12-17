"""Regression gate: E11 extraction (V11) against the frozen V10 features.

E11 changes how zh/ja target words are encoded (no artificial word-start marker in NLLB, no space
in mGPT, WT without a boundary term). Gated:
  - every row: same identity and order (tgt_token_ids may differ only in zh/ja rows: they are
    subword positions), same behavioural labels and posq;
  - other target languages: every numeric column unchanged (rtol 1e-5);
  - zh/ja rows: source-side columns unchanged (encoder attention, mGPT source surprisal);
    WT = raw for the target side (xent = xent_raw, tgt_surp = tgt_surp_eos = tgt_surp_raw,
    xmi = xmi_eos = xmi_raw, to float32 precision: atol 1e-5); no more missing target surprisals than V10.
Reported: for zh/ja, NLLB pieces per row and the change of every target-side column.
Usage: python check_extraction.py V11_DIR V10_DIR OUT_JSON [LANGS...]   (default zh ja)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
META = ['src_lang', 'tgt_lang', 'study', 'session_id', 'src_tokens', 'tgt_tokens', 'src_segid', 'tgt_segid',
        'src_token_ids', 'tgt_token_ids']
LABELS = ['Dur', 'FixS', 'FixT', 'TrtS', 'TrtT', 'src_posq', 'tgt_posq']
SOURCE_SIDE = ['x2cont', 'cont2x', 'x_ent', 'x2x', 'x2eos', 'src_surp', 'src_surp_raw', 'src_surp_eos']
TARGET_SIDE = ['xent', 'xent_raw', 'xmi', 'xmi_raw', 'tgt_surp', 'tgt_surp_raw', 'tgt_surp_eos', 'xmi_eos',
               'tgtseq2x', 'y2srcseq_ent', 'eos_xatt', 'y2cont', 'y2y', 'y_ent']
WT_IS_RAW = [('xent', 'xent_raw'), ('tgt_surp', 'tgt_surp_raw'), ('tgt_surp_eos', 'tgt_surp_raw'),
             ('xmi', 'xmi_raw'), ('xmi_eos', 'xmi_raw')]
# WT and raw are the same sum computed by two float32 GPU paths (CrossEntropyLoss vs logsumexp - gather):
# on Mogon (job 934840) they differed by at most 5.8e-6 (xmi; 3.9e-6 xent), so an absolute 1e-5 is allowed.
WT_TOL = dict(rtol=1e-6, atol=1e-5)


def read(path):
    # same parser as the notebook's get_data: blank lines (sessions without rows) are skipped
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def num(s):
    return pd.to_numeric(s.replace({'nan': None, 'NaN': None, '': None}), errors='raise').to_numpy(float)


def close(a, b, rtol=1e-5, atol=1e-6):
    ok = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=rtol, atol=atol)
    diff = np.abs(a - b)
    return int((~ok).sum()), float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0


def main(new_dir, old_dir, out, *langs):
    langs = set(langs or ('zh', 'ja'))
    report, failures = {'languages': sorted(langs)}, []
    for grain in GRAINS:
        new, old = read(Path(new_dir) / f'nllb-features-{grain}.tsv'), read(Path(old_dir) / f'nllb-features-{grain}.tsv')
        r = dict(rows_new=len(new), rows_old=len(old))
        report[grain] = r
        if list(new.columns) != list(old.columns):
            failures.append(f'{grain}: columns differ')
            continue
        same = [c for c in META if c != 'tgt_token_ids']
        if len(new) != len(old) or not new[same].equals(old[same]):
            failures.append(f'{grain}: row identity or order differs')
            continue
        sel = old['tgt_lang'].isin(langs).to_numpy()
        r['rows_changed_language'] = int(sel.sum())
        if not new.loc[~sel, 'tgt_token_ids'].equals(old.loc[~sel, 'tgt_token_ids']):
            failures.append(f'{grain}: tgt_token_ids differ outside {sorted(langs)}')
        for col in LABELS:
            if not new[col].equals(old[col]):
                failures.append(f'{grain}: {col} differs')
        numeric = [c for c in new.columns if c not in META]
        for col in numeric:
            bad, worst = close(num(new.loc[~sel, col]), num(old.loc[~sel, col]))
            if bad:
                failures.append(f'{grain}: {col} differs in {bad} rows of other languages (max {worst:.3g})')
        for col in SOURCE_SIDE:
            bad, worst = close(num(new.loc[sel, col]), num(old.loc[sel, col]))
            if bad:
                failures.append(f'{grain}: source-side {col} differs in {bad} zh/ja rows (max {worst:.3g})')
        for wt, raw in WT_IS_RAW:
            bad, worst = close(num(new.loc[sel, wt]), num(new.loc[sel, raw]), **WT_TOL)
            r[f'{wt}_vs_{raw}_max_abs_diff_zhja'] = worst
            if bad:
                failures.append(f'{grain}: {wt} != {raw} in {bad} zh/ja rows (max {worst:.3g})')
        for col in ('xent', 'tgt_surp'):
            n_new, n_old = int(np.isnan(num(new.loc[sel, col])).sum()), int(np.isnan(num(old.loc[sel, col + '_raw'])).sum())
            r[f'{col}_nan_zhja_new'], r[f'{col}_raw_nan_zhja_V10'] = n_new, n_old
            if n_new > n_old:
                failures.append(f'{grain}: {col} missing in {n_new} zh/ja rows, V10 raw in {n_old}')
        # Reported, not gated: the effect of E11 on zh/ja rows.
        for lang in sorted(langs):
            m = (old['tgt_lang'] == lang).to_numpy()
            if not m.any():
                continue
            pieces = lambda d: d.loc[m, 'tgt_token_ids'].map(lambda s: 0 if s == 'nan' else len(s.split('+')))
            e = dict(rows=int(m.sum()), nllb_pieces_per_row_V10=float(pieces(old).mean()),
                     nllb_pieces_per_row_V11=float(pieces(new).mean()))
            for col in TARGET_SIDE:
                a, b = num(new.loc[m, col]), num(old.loc[m, col])
                ok = np.isfinite(a) & np.isfinite(b)
                e[col] = dict(mean_V10=float(b[ok].mean()) if ok.any() else None,
                              mean_V11=float(a[ok].mean()) if ok.any() else None,
                              corr=float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() and b[ok].std() else None,
                              nan_V10=int(np.isnan(b).sum()), nan_V11=int(np.isnan(a).sum()))
            r[lang] = e
    report['failures'] = failures
    report['passed'] = not failures
    Path(out).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit('REGRESSION GATE FAILED')
    print('REGRESSION GATE PASSED')


if __name__ == '__main__':
    main(*sys.argv[1:])
