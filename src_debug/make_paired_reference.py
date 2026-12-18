"""Paired sample: the rows of the debug extraction that the authors also published.

The debug notebook keeps a row in the paired sample if its ten identity columns also occur in the
TSV directory given as LIM_REFERENCE. E11 changes one of them, tgt_token_ids, in the rows with a zh/ja
target, so matched directly against the published TSVs those rows would drop out of the sample. They
are therefore matched on the other nine columns. A few published zh/ja rows share those nine columns;
then all rows with them are members. (2026-12-17: the same rows as with the identities from before E11,
88,156 / 88,079 / 4,630.)

OUT_DIR holds, per grain, the ten identity columns of every member row. The notebook is unchanged and
reads OUT_DIR as its reference.

Usage: python src_debug/make_paired_reference.py FEATURES_DIR PUBLISHED_DIR OUT_DIR
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
META = ['src_lang', 'tgt_lang', 'study', 'session_id', 'src_tokens', 'tgt_tokens', 'src_segid', 'tgt_segid',
        'src_token_ids', 'tgt_token_ids']
E11_LANGS = ('zh', 'ja')


def read(directory, grain):   # same parser and columns as the notebook's lim_in_reference
    return pd.read_csv(Path(directory) / f'nllb-features-{grain}.tsv', sep='\t', dtype=str, keep_default_na=False,
                       quoting=csv.QUOTE_NONE, usecols=META)[META]


def rows(path):   # raw lines, blank ones (sessions without output rows) included
    with open(path, encoding='utf-8', newline='') as f:
        lines = f.read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    return lines


def members(new, published):
    def found(columns):
        return pd.MultiIndex.from_frame(new[columns]).isin(pd.MultiIndex.from_frame(published[columns]))
    e11 = new['tgt_lang'].isin(E11_LANGS).to_numpy()
    return (found(META[:-1]) & e11) | (found(META) & ~e11)


def main(features_dir, published_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for grain in GRAINS:
        new, published = read(features_dir, grain), read(published_dir, grain)
        key = pd.MultiIndex.from_frame(new)
        if not key.is_unique:
            raise SystemExit(f'{grain}: duplicate row identity')
        member = members(new, published)
        path = out_dir / f'nllb-features-{grain}.tsv'
        new[member].to_csv(path, sep='\t', index=False, quoting=csv.QUOTE_NONE, lineterminator='\n')
        back = pd.MultiIndex.from_frame(read(out_dir, grain))
        if not (key.isin(back) == member).all() or len(back) != member.sum():
            raise SystemExit(f'{grain}: membership not reproduced from {path}')
        report[grain] = dict(rows=len(new), published=len(published), paired=int(member.sum()),
                             paired_by_tgt_lang=new['tgt_lang'][member].value_counts().to_dict())
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
