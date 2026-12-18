"""Independent check of the V10 WT surprisal against the WT tables of the 2026-12-02 finish run.

The finish run scored WT with separate scripts (run_lim_nllb_wt_full.py, run_lim_mgpt_wt_full.py), on a
copy of V09, with the same definitions as E10:
  NLLB  boundary set = lexical '▁' pieces + EOS, first left cost 0, mean over subwords   -> wt_mean_nats
  mGPT  boundary set = 'Ġ' pieces (no EOS), BOS prefix, one space between CRITT tokens   -> {src,tgt}_wt_mean_nats
It also stored the matching non-WT values (NLLB lim_mean_nats, mGPT spaced {src,tgt}_wl_mean_nats).
V10 has the same rows in the same order as V09 (regression gate), so row i of V10 is published_line i + 2.
The DEBUG-EOS columns (*_eos) have no independent counterpart and are not checked.

Read-only; CPU; a few minutes.
  python checks/check_wt_independent.py --v10 RUNS/V10 --finish FINISH_RUN --out RUNS/wt_check
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
IDENTITY = ['study', 'session_id', 'src_lang', 'tgt_lang', 'src_segid', 'tgt_segid',
            'src_tokens', 'tgt_tokens', 'src_token_ids', 'tgt_token_ids']
PAIRS = [  # (V10 column, finish table, finish column, what)
    ('xent', 'nllb', 'wt_mean_nats', 'NLLB WT'),
    ('xent_raw', 'nllb', 'lim_mean_nats', 'NLLB raw (Lim WL)'),
    ('src_surp', 'mgpt', 'src_wt_mean_nats', 'mGPT source WT'),
    ('tgt_surp', 'mgpt', 'tgt_wt_mean_nats', 'mGPT target WT'),
    ('src_surp_raw', 'mgpt', 'src_wl_mean_nats', 'mGPT source raw, spaced (WL)'),
    ('tgt_surp_raw', 'mgpt', 'tgt_wl_mean_nats', 'mGPT target raw, spaced (WL)'),
]
TOL = 0.005   # the finish run's own reproduction tolerance for NLLB xent


def number(s):
    s = s.astype(str).str.strip()
    missing = s.isin(['', 'nan', 'NaN', 'None', 'NA'])
    x = pd.to_numeric(s.where(~missing), errors='coerce')
    bad = int((x.isna() & ~missing).sum())
    if bad:
        raise ValueError(f'{bad} unparsable numbers')
    return x.to_numpy(float)


def finish_table(path, n_rows):
    t = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    line = t.published_line.astype(int)
    if line.duplicated().any() or set(line) != set(range(2, 2 + n_rows)):
        raise ValueError(f'{path}: published_line does not cover lines 2..{n_rows + 1} exactly once')
    t.index = line - 2
    return t.sort_index()


def stats(a, b):
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    d = np.abs(a[both] - b[both])
    out = dict(rows=len(a), both_finite=int(both.sum()), nan_only_v10=int((~fa & fb).sum()),
               nan_only_finish=int((fa & ~fb).sum()), nan_both=int((~fa & ~fb).sum()))
    if both.any():
        out.update(max_abs_diff=float(d.max()), p99_abs_diff=float(np.quantile(d, .99)), mean_abs_diff=float(d.mean()),
                   share_within_1e3=float((d <= 1e-3).mean()), share_within_tol=float((d <= TOL).mean()),
                   pearson=float(np.corrcoef(a[both], b[both])[0, 1]) if both.sum() > 2 else np.nan,
                   mean_v10=float(a[both].mean()), mean_finish=float(b[both].mean()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v10', required=True, type=Path)
    ap.add_argument('--finish', required=True, type=Path, help='finish_20261202_pdw7lh7s run directory')
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wt = a.finish / 'wt'
    if not (wt / 'DONE').is_file():
        raise FileNotFoundError(wt / 'DONE')
    rows, by_pair, worst = [], [], []
    for grain in GRAINS:
        v10 = pd.read_csv(a.v10 / f'nllb-features-{grain}.tsv', sep='\t', dtype=str, keep_default_na=False,
                          quoting=csv.QUOTE_NONE)
        n = len(v10)
        tables = {'nllb': finish_table(wt / f'{grain}_nllb.tsv.gz', n),
                  'mgpt': finish_table(wt / 'mgpt_tables' / f'{grain}_mgpt_wt.tsv.gz', n)}
        # row identity: the NLLB table carries the released fields of every line
        nl = tables['nllb']
        mismatch = {c: int((nl[c].to_numpy() != v10[c].to_numpy()).sum()) for c in IDENTITY}
        if any(mismatch.values()):
            raise ValueError(f'{grain}: row identity differs from the finish table: {mismatch}')
        pairs = v10.src_lang + '-' + v10.tgt_lang
        for col, source, other, what in PAIRS:
            x, y = number(v10[col]), number(tables[source][other])
            rows.append(dict(grain=grain, check=what, v10=col, finish=other, **stats(x, y)))
            for lp in sorted(pairs.unique()):
                m = (pairs == lp).to_numpy()
                by_pair.append(dict(grain=grain, check=what, lang_pair=lp, **stats(x[m], y[m])))
            d = np.abs(x - y)
            d[~np.isfinite(d)] = -1
            top = np.argsort(-d)[:15]
            w = v10.iloc[top][['study', 'session_id', 'src_lang', 'tgt_lang', 'src_segid', 'tgt_segid',
                               'src_tokens', 'tgt_tokens']].copy()
            w.insert(0, 'check', what)
            w.insert(0, 'grain', grain)
            w['v10'], w['finish'], w['abs_diff'] = x[top], y[top], np.where(d[top] < 0, np.nan, d[top])
            worst.append(w)
        print(f'{grain}: {n} rows, identity verified', flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(a.out / 'wt_check_summary.tsv', sep='\t', index=False)
    pd.DataFrame(by_pair).to_csv(a.out / 'wt_check_by_language_pair.tsv', sep='\t', index=False)
    pd.concat(worst).to_csv(a.out / 'wt_check_largest_differences.tsv', sep='\t', index=False)
    summary['verdict'] = np.where((summary.nan_only_v10 + summary.nan_only_finish == 0) &
                                  (summary.share_within_tol >= .999), 'AGREE', 'CHECK')
    (a.out / 'wt_check_verdict.json').write_text(json.dumps(
        summary[['grain', 'check', 'verdict', 'max_abs_diff', 'share_within_tol', 'pearson']].to_dict('records'), indent=1))
    pd.set_option('display.width', 250)
    print(summary[['grain', 'check', 'both_finite', 'nan_only_v10', 'nan_only_finish', 'max_abs_diff', 'p99_abs_diff',
                   'share_within_tol', 'pearson', 'verdict']].to_string(index=False))
    print(f"\nAGREE = identical missing pattern and >= 99.9% of rows within {TOL} nats. Results in {a.out}")


if __name__ == '__main__':
    main()
