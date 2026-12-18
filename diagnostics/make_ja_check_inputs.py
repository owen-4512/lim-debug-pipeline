"""Inputs of the ja/zh diagnostic refits: which part of E11 changes the pooled target-side effects?

V10 and V11 have the same rows in the same order; E11 changed only zh/ja rows (features and
tgt_token_ids; the notebook counts tgt_token_ids for its length control tgt_seg_len).
Conditions (OUT/features/<condition>, OUT/reference/<condition>_<sample>):

  ja_only    V10 with the ja rows of V11
  zh_only    V10 with the zh rows of V11
  v10len     V11 features, but tgt_token_ids (hence tgt_seg_len) of V10
  v10_noja   V10, ja rows left out of training and test
  v11_noja   V11, ja rows left out of training and test

Samples: 'paired' = rows whose V10 identity is published, 'full' = all rows. Both are passed to the
unchanged notebook as a reference list (--sample paired); fold groups are fixed from all rows before
the sample is applied, so all conditions use the folds of the main runs.
OUT/surprisal_shift.tsv gives NLLB/mGPT surprisal per row as mean per subword and as sum.

Usage: python diagnostics/make_ja_check_inputs.py V10_DIR V11_DIR PUBLISHED_DIR OUT_DIR
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_debug'))  # make_paired_reference
from make_paired_reference import GRAINS, META, read, rows

ID = META.index('tgt_token_ids')
LANG = META.index('tgt_lang')
CONDITIONS = ('ja_only', 'zh_only', 'v10len', 'v10_noja', 'v11_noja')


def build(condition, old, new):
    """Lines of the condition's TSV (blank lines kept, so row positions match V10 and V11)."""
    if condition == 'v10_noja':
        return old
    if condition == 'v11_noja':
        return new
    out = [old[0]]
    for a, b in zip(old[1:], new[1:]):
        if not a:
            out.append(a)
            continue
        f, g = a.split('\t'), b.split('\t')
        if condition == 'v10len':
            g[ID] = f[ID]
            out.append('\t'.join(g))
        else:
            out.append(b if f[LANG] == condition[:2] else a)
    return out


def main(v10, v11, published, out):
    out = Path(out)
    shifts = []
    for grain in GRAINS:
        name = f'nllb-features-{grain}.tsv'
        old, new = rows(Path(v10) / name), rows(Path(v11) / name)
        if len(old) != len(new) or old[0] != new[0] or old[0].split('\t')[:len(META)] != META:
            raise SystemExit(f'{grain}: V10 and V11 differ in length or header')
        for i, (a, b) in enumerate(zip(old[1:], new[1:]), 2):
            if bool(a) != bool(b) or a.split('\t')[:ID] != b.split('\t')[:ID]:
                raise SystemExit(f'{grain}: row identity differs at line {i}')
        base, pub = read(v10, grain), read(published, grain)
        member = pd.MultiIndex.from_frame(base).isin(pd.MultiIndex.from_frame(pub))
        ja = (base.tgt_lang == 'ja').to_numpy()
        for condition in CONDITIONS:
            features = out / 'features' / condition
            features.mkdir(parents=True, exist_ok=True)
            (features / name).write_text('\n'.join(build(condition, old, new)) + '\n', encoding='utf-8', newline='')
            ids = read(features, grain)
            if len(ids) != len(base):
                raise SystemExit(f'{grain}/{condition}: {len(ids)} rows, expected {len(base)}')
            for sample in ('paired', 'full'):
                keep = member.copy() if sample == 'paired' else pd.Series(True, index=base.index).to_numpy()
                if condition.endswith('noja'):
                    keep &= ~ja
                ref = out / 'reference' / f'{condition}_{sample}'
                ref.mkdir(parents=True, exist_ok=True)
                ids[keep].to_csv(ref / name, sep='\t', index=False, quoting=3, lineterminator='\n')
                print(grain, condition, sample, int(keep.sum()), flush=True)
        for version, directory in (('V10', v10), ('V11', v11)):
            d = pd.read_csv(Path(directory) / name, sep='\t', dtype={'tgt_token_ids': str},
                            usecols=['tgt_lang', 'tgt_token_ids', 'xent_raw', 'tgt_surp_raw'])
            d = d[d.tgt_lang.isin(['ja', 'zh'])]
            n = d.tgt_token_ids.str.split('+').str.len()
            for lang, g in d.groupby('tgt_lang'):
                shifts.append(dict(grain=grain, version=version, tgt_lang=lang, rows=len(g), subwords=n[g.index].mean(),
                                   xent_mean_per_subword=g.xent_raw.mean(), xent_sum=(g.xent_raw * n[g.index]).mean(),
                                   corr_xent_length=g.xent_raw.corr(n[g.index].astype(float)),
                                   tgt_surp_mean_per_subword=g.tgt_surp_raw.mean()))
    pd.DataFrame(shifts).to_csv(out / 'surprisal_shift.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
