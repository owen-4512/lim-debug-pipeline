"""Acceptance check of a finished run against a reference run: comparisons.tsv, row by row.

Required: the same comparisons in the same order, equal text and whole-number columns, the other numbers equal
up to rtol 1e-6 / atol 1e-9, and the same side of .05 for every p value.

Usage: python checks/check_results.py RUN_DIR REFERENCE_RUN_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(run, reference):
    new, ref = (pd.read_csv(Path(d) / 'comparisons.tsv', sep='\t') for d in (run, reference))
    if list(new.columns) != list(ref.columns) or len(new) != len(ref):
        raise SystemExit(f'FAILED columns or number of comparisons differ: {new.shape} and {ref.shape}')
    failures, worst = [], (0.0, '')
    for col in new.columns:
        if pd.api.types.is_float_dtype(ref[col]):
            a, b = new[col].to_numpy(float), ref[col].to_numpy(float)
            ok = np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
            diff = np.abs(a - b)
            if np.isfinite(diff).any():
                worst = max(worst, (float(np.nanmax(diff)), col))
            if b[np.isfinite(b)].min(initial=0) >= 0 and b[np.isfinite(b)].max(initial=0) <= 1:   # p values and other shares
                ok &= (a < .05) == (b < .05)
        else:
            ok = (new[col] == ref[col]).to_numpy() | (new[col].isna() & ref[col].isna()).to_numpy()
        if not ok.all():
            failures.append(f'{col}: {int((~ok).sum())} rows differ')
    print(f'{run}: {len(new)} comparisons, {len(new.columns)} columns, largest difference {worst[0]:.3g} ({worst[1]})')
    if failures:
        raise SystemExit('FAILED\n' + '\n'.join(failures))
    print('PASS results equal the reference')


if __name__ == '__main__':
    main(*sys.argv[1:])
