"""Inputs of the sum check: is the weaker pooled surprisal effect after E11 due to averaging per subword?

xent and tgt_surp are the word's surprisal divided by its number of NLLB / mGPT pieces. E11 gives zh/ja
words fewer pieces, so it changes the divisor as well as the surprisal. Here both columns are replaced by
the word's sum (divisor removed), in all languages. No other column changes.

  v10sum         V10 with sums
  v11sum         V11 with sums
  v11sum_v10len  V11 with sums, but tgt_token_ids (hence the length control tgt_seg_len) of V10

xent sum = xent * NLLB pieces (entries of tgt_token_ids). The mGPT piece count is not stored; it follows
from the raw columns, because xmi_raw = (mGPT sum - NLLB sum) / NLLB pieces:
m = (xent_raw + xmi_raw) * NLLB pieces / tgt_surp_raw. The script stops if m is not a whole number.
Samples, folds and row order are those of the ja/zh diagnostic (make_ja_check_inputs.py).

Usage: python diagnostics/make_sum_check_inputs.py V10_DIR V11_DIR PUBLISHED_DIR OUT_DIR
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_debug'))  # make_paired_reference
from make_ja_check_inputs import ID
from make_paired_reference import GRAINS, META, read, rows

CONDITIONS = ('v10sum', 'v11sum', 'v11sum_v10len')


def sums(fields, col):
    """(xent sum, tgt_surp sum, mGPT pieces) of one row; nan where the mean is nan."""
    value = lambda name: float(fields[col[name]])
    if fields[ID] == 'nan':
        return float('nan'), float('nan'), 0
    n = len(fields[ID].split('+'))
    m = (value('xent_raw') + value('xmi_raw')) * n / value('tgt_surp_raw')
    if not m >= .5 or abs(m - round(m)) > 1e-3:
        raise SystemExit(f'mGPT piece count is not a whole number ({m}): {fields[:10]}')
    return value('xent') * n, value('tgt_surp') * round(m), round(m)


def to_sums(lines, ids=None):
    """Lines with xent/tgt_surp as sums. ids: lines whose tgt_token_ids are written instead (after summing)."""
    col = {name: i for i, name in enumerate(lines[0].split('\t'))}
    out, pieces = [lines[0]], []
    for i, line in enumerate(lines[1:], 1):
        if not line:
            out.append(line)
            continue
        f = line.split('\t')
        n = 0 if f[ID] == 'nan' else len(f[ID].split('+'))
        xent, surp, m = sums(f, col)
        f[col['xent']], f[col['tgt_surp']] = str(xent), str(surp)
        if ids is not None:
            f[ID] = ids[i].split('\t')[ID]
        out.append('\t'.join(f))
        pieces.append((f[1], n, m, xent, surp))
    return out, pieces


def main(v10, v11, published, out):
    out = Path(out)
    report = []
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
        for condition, (lines, ids) in {'v10sum': (old, None), 'v11sum': (new, None), 'v11sum_v10len': (new, old)}.items():
            text, pieces = to_sums(lines, ids)
            features = out / 'features' / condition
            features.mkdir(parents=True, exist_ok=True)
            (features / name).write_text('\n'.join(text) + '\n', encoding='utf-8', newline='')
            own = read(features, grain)
            if len(own) != len(base):
                raise SystemExit(f'{grain}/{condition}: {len(own)} rows, expected {len(base)}')
            for sample in ('paired', 'full'):
                ref = out / 'reference' / f'{condition}_{sample}'
                ref.mkdir(parents=True, exist_ok=True)
                kept = own[member] if sample == 'paired' else own
                kept.to_csv(ref / name, sep='\t', index=False, quoting=3, lineterminator='\n')
                print(grain, condition, sample, len(kept), flush=True)
            if condition != 'v11sum_v10len':
                d = pd.DataFrame(pieces, columns=['tgt_lang', 'nllb_pieces', 'mgpt_pieces', 'xent_sum', 'tgt_surp_sum'])
                d = d.groupby('tgt_lang').agg(rows=('nllb_pieces', 'size'), **{c: (c, 'mean') for c in d.columns[1:]})
                report.append(d.reset_index().assign(grain=grain, version=condition[:3].upper()))
    pd.concat(report).to_csv(out / 'sum_by_language.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
