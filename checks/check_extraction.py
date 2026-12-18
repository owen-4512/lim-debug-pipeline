"""Acceptance check of a full extraction against reference features of the same code version.

Reference: V11, the features behind the reported DEBUG results (2026-12-10). They were built in two
steps (all sessions, then the zh/ja targets again with E11); src_debug does it in one.
Required, per grain: the same rows in the same order (all ten identity columns), the same labels and
position quantiles, and every model feature equal up to rtol 1e-5 / atol 1e-6. Whether the files are
byte-identical is reported; on the same cluster they were in the earlier re-extraction (V10 vs V09).

Usage: python checks/check_extraction.py FEATURES_DIR REFERENCE_DIR OUT_JSON
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src_debug'))  # make_paired_reference
from make_paired_reference import GRAINS, META

EXACT = META + ['Dur', 'FixS', 'FixT', 'TrtS', 'TrtT', 'src_posq', 'tgt_posq']


def read(path):
    # same parser as the notebook's get_data: blank lines (sessions without rows) are skipped
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)


def num(s):
    return pd.to_numeric(s.replace({'nan': None, 'NaN': None, '': None}), errors='raise').to_numpy(float)


def main(new_dir, ref_dir, out):
    report, failures = {}, []
    for grain in GRAINS:
        paths = [Path(d) / f'nllb-features-{grain}.tsv' for d in (new_dir, ref_dir)]
        new, ref = map(read, paths)
        r = report[grain] = dict(rows=len(new), rows_reference=len(ref),
                                 byte_identical=len({hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}) == 1)
        if list(new.columns) != list(ref.columns) or len(new) != len(ref):
            failures.append(f'{grain}: columns or number of rows differ')
            continue
        for col in new.columns:
            if col in EXACT:
                bad = int((new[col] != ref[col]).sum())
            else:
                a, b = num(new[col]), num(ref[col])
                bad = int((~np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)).sum())
                diff = np.abs(a - b)
                r[f'{col}_max_abs_diff'] = float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0
            if bad:
                failures.append(f'{grain}: {col} differs in {bad} rows')
    report['failures'] = failures
    Path(out).write_text(json.dumps(report, indent=2) + '\n')
    for grain in GRAINS:
        worst = max((v for k, v in report[grain].items() if k.endswith('_max_abs_diff')), default=None)
        print(f"{grain}: {report[grain]['rows']} rows, byte-identical {report[grain]['byte_identical']}, largest difference {worst}")
    if failures:
        raise SystemExit('FAILED\n' + '\n'.join(failures))
    print('PASS features equal the reference')


if __name__ == '__main__':
    main(*sys.argv[1:])
