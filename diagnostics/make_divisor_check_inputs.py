"""Inputs of the divisor check: does the V10 -> V11 drop come from the surprisal sum or from its divisor?

xent and tgt_surp are a word's surprisal sum divided by its number of NLLB / mGPT pieces. E11 changed both
parts for zh/ja words. This script changes one part at a time, starting from V10:

  num_only   V11 sum / V10 pieces   (only the numerator is new)
  div_only   V10 sum / V11 pieces   (only the divisor is new)

Together with two finished runs they form a 2 x 2 design with the V10 length control throughout:
V10 (both old) and v10len of the ja/zh diagnostic (both new). All other columns, including tgt_token_ids
(hence tgt_seg_len), are those of V10. Lines of other languages are copied unchanged.

Piece counts and samples are derived as in make_sum_check_inputs.py and make_ja_check_inputs.py.
OUT/divisor_by_language.tsv lists the means of the four versions; checks stop the script on any mismatch.

Usage: python diagnostics/make_divisor_check_inputs.py V10_DIR V11_DIR PUBLISHED_DIR OUT_DIR
"""
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_debug'))  # make_paired_reference
from make_ja_check_inputs import ID, LANG
from make_paired_reference import GRAINS, META, read, rows
from make_sum_check_inputs import sums

CONDITIONS = ('num_only', 'div_only')
CHANGED = ('ja', 'zh')


def ratio(total, pieces):
    return total / pieces if pieces else float('nan')


def close(a, b):
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def build(old, new):
    """{condition: lines} and one record per zh/ja row with the four versions of both columns."""
    col = {name: i for i, name in enumerate(old[0].split('\t'))}
    out = {c: [old[0]] for c in CONDITIONS}
    records = []
    for i, (a, b) in enumerate(zip(old[1:], new[1:]), 2):
        f, g = a.split('\t'), b.split('\t')
        if not a or f[LANG] not in CHANGED:
            if a != b:
                raise SystemExit(f'line {i}: V10 and V11 differ outside zh/ja')
            for c in CONDITIONS:
                out[c].append(a)
            continue
        if (f[ID] == 'nan') != (g[ID] == 'nan'):
            raise SystemExit(f'line {i}: target pieces missing in only one version')
        (x0, s0, m0), (x1, s1, m1) = sums(f, col), sums(g, col)
        n0, n1 = (0 if z[ID] == 'nan' else len(z[ID].split('+')) for z in (f, g))
        # the two finished corners must come back from sum / pieces
        for value, want in ((ratio(x0, n0), f[col['xent']]), (ratio(x1, n1), g[col['xent']]),
                            (ratio(s0, m0), f[col['tgt_surp']]), (ratio(s1, m1), g[col['tgt_surp']])):
            if not close(value, float(want)):
                raise SystemExit(f'line {i}: sum / pieces = {value}, table has {want}')
        values = dict(num_only=(ratio(x1, n0), ratio(s1, m0)), div_only=(ratio(x0, n1), ratio(s0, m1)))
        for c, (xent, surp) in values.items():
            h = list(f)
            h[col['xent']], h[col['tgt_surp']] = str(xent), str(surp)
            out[c].append('\t'.join(h))
        records.append((f[LANG], n0, n1, m0, m1, ratio(x0, n0), *(values[c][0] for c in CONDITIONS), ratio(x1, n1),
                        ratio(s0, m0), *(values[c][1] for c in CONDITIONS), ratio(s1, m1)))
    names = ['tgt_lang', 'nllb_pieces_v10', 'nllb_pieces_v11', 'mgpt_pieces_v10', 'mgpt_pieces_v11']
    names += [f'{column}_{v}' for column in ('xent', 'tgt_surp') for v in ('v10', *CONDITIONS, 'v11')]
    return out, pd.DataFrame(records, columns=names)


def main(v10, v11, published, out):
    out, report = Path(out), []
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
        lines, table = build(old, new)
        for condition in CONDITIONS:
            features = out / 'features' / condition
            features.mkdir(parents=True, exist_ok=True)
            (features / name).write_text('\n'.join(lines[condition]) + '\n', encoding='utf-8', newline='')
            if not read(features, grain).equals(base):
                raise SystemExit(f'{grain}/{condition}: row identities differ from V10')
            for sample in ('paired', 'full'):
                ref = out / 'reference' / f'{condition}_{sample}'
                ref.mkdir(parents=True, exist_ok=True)
                kept = base[member] if sample == 'paired' else base
                kept.to_csv(ref / name, sep='\t', index=False, quoting=3, lineterminator='\n')
                print(grain, condition, sample, len(kept), flush=True)
        means = table.groupby('tgt_lang').mean()
        means.insert(0, 'rows', table.groupby('tgt_lang').size())
        report.append(means.reset_index().assign(grain=grain))
    pd.concat(report).to_csv(out / 'divisor_by_language.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
