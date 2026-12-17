"""Paired-sample membership for features whose token positions changed (E11).

The debug notebook keeps a row in the paired sample if its ten identity columns also occur in the
published TSV (LIM_REFERENCE). E11 changes one of them, tgt_token_ids, in the zh/ja rows of V11, so
matched directly against the published TSVs those rows drop out of the sample (first Mogon run of
2026-12-10: DEBUG/paired lost en-zh, 636 instead of 742 comparisons).

Membership is therefore decided with the V10 identities (V10 and V11 have the same rows in the same
order; the gate checks this) and written with the V11 identities: OUT_DIR holds, per grain, the ten
identity columns of every V11 row whose V10 counterpart is published. The notebook is unchanged and
reads OUT_DIR as its reference. Rows of other languages are unaffected.

Usage: python make_paired_reference.py V11_DIR V10_DIR PUBLISHED_DIR OUT_DIR
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
META = ['src_lang', 'tgt_lang', 'study', 'session_id', 'src_tokens', 'tgt_tokens', 'src_segid', 'tgt_segid',
        'src_token_ids', 'tgt_token_ids']


def read(directory, grain):   # same parser and columns as the notebook's lim_in_reference
    return pd.read_csv(Path(directory) / f'nllb-features-{grain}.tsv', sep='\t', dtype=str, keep_default_na=False,
                       quoting=csv.QUOTE_NONE, usecols=META)[META]


def main(new_dir, old_dir, published_dir, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for grain in GRAINS:
        new, old, published = read(new_dir, grain), read(old_dir, grain), read(published_dir, grain)
        same = META[:-1]
        if len(new) != len(old) or not new[same].equals(old[same]):
            raise SystemExit(f'{grain}: rows of {new_dir} and {old_dir} differ')
        keys = {name: pd.MultiIndex.from_frame(d) for name, d in (('new', new), ('old', old), ('published', published))}
        for name, key in keys.items():
            if not key.is_unique:
                raise SystemExit(f'{grain}: duplicate row identity ({name})')
        member = keys['old'].isin(keys['published'])
        direct = keys['new'].isin(keys['published'])
        path = out_dir / f'nllb-features-{grain}.tsv'
        new[member].to_csv(path, sep='\t', index=False, quoting=csv.QUOTE_NONE, lineterminator='\n')
        back = pd.MultiIndex.from_frame(read(out_dir, grain))
        if not (keys['new'].isin(back) == member).all() or len(back) != member.sum():
            raise SystemExit(f'{grain}: membership not reproduced from {path}')
        lang = new['tgt_lang']
        report[grain] = dict(rows=len(new), paired=int(member.sum()), paired_by_tgt_lang=lang[member].value_counts().to_dict(),
                             direct_match_by_tgt_lang=lang[direct].value_counts().to_dict())
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
