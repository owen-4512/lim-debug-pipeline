"""Compare notebook runs: buggy (AUTHOR) against debug, the mGPT EOS sensitivity path, and the
cross-check of the debug notebook on V09 against lim_final.

Every comparison is recomputed from the per-row CV outputs (tasks/*.pkl) with one set of rules,
so all runs are judged alike: source-sentence sign test (19,999 draws, seed 44), BH and Holm over
the comparisons of a run (106 per scope: all + each language pair; 530 with four language pairs),
eligibility = every contributing fit converged in all ten folds.

--row-keys NAME=DIR takes the row identities of run NAME from another feature directory with the same
rows in the same order (E11 changes tgt_token_ids of zh/ja rows, which are subword positions).
--versus NEW=BASE writes the per-comparison change from run BASE to run NEW.
The run's own notebook decision (column `significant_notebook`) is kept next to it.

Usage:
  python checks/compare_runs.py --out DIR --translog translog.json \
      --run AUTHOR/paired=RUN/buggy:REFERENCE_DIR \
      --run DEBUG/paired=RUN/debug_paired:V10_DIR --run DEBUG/full=RUN/debug_full:V10_DIR \
      [--run DEBUG-EOS/full=...] [--run XCHECK-V09/full=RUN/xcheck_full:V09_DIR] \
      [--lim-final FINAL_RUN/summary/comparisons.tsv] [--row-keys DEBUG/full=V10_DIR] [--versus DEBUG/full=DEBUG-V10/full]
"""
import argparse
import csv
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SETS = ('all', 'surp', 'lpair', 'lpair_surp')
CASES = [('src', 'token', 'log_TrtS'), ('src', 'segment', 'log_TrtS'), ('tgt', 'token', 'log_TrtT'),
         ('tgt', 'segment', 'log_TrtT'), ('tgt', 'token', 'log_Dur'), ('tgt', 'segment', 'log_Dur')]
GRAIN = {('src', 'token'): 'token-segment', ('src', 'segment'): 'segment-token',
         ('tgt', 'token'): 'segment-token', ('tgt', 'segment'): 'token-segment'}
SURP = {'src': 'src_surp', 'tgt': 'xent'}
META = ['src_lang', 'tgt_lang', 'study', 'session_id', 'src_tokens', 'tgt_tokens', 'src_segid', 'tgt_segid',
        'src_token_ids', 'tgt_token_ids']
LIM_FINAL_NAME = {'src_surp': 'mgpt_lim', 'tgt_surp': 'mgpt_lim', 'xent': 'nllb_lim'}
DRAWS, SEED, BOOT = 19999, 44, 1999


def sign_p(sums):
    values = np.asarray(sums, float)
    target = values.sum()
    tol = 100 * np.finfo(float).eps * abs(target)
    rng, hits = np.random.default_rng(SEED), 0
    for start in range(0, DRAWS, 64):
        signs = 2 * rng.integers(0, 2, size=(min(64, DRAWS - start), len(values)), dtype=np.int8) - 1
        hits += np.count_nonzero(signs @ values >= target - tol)
    return float((hits + 1) / (DRAWS + 1))


def cluster(delta, groups):
    g = pd.DataFrame({'d': delta, 'g': groups}).groupby('g').d.agg(['sum', 'count'])
    sums, counts = g['sum'].to_numpy(), g['count'].to_numpy()
    rng, values = np.random.default_rng(SEED), []
    for start in range(0, BOOT, 64):
        ix = rng.integers(0, len(g), size=(min(64, BOOT - start), len(g)))
        values.extend(sums[ix].sum(1) / counts[ix].sum(1))
    low, high = np.quantile(values, [.025, .975])
    return dict(p_source=sign_p(sums), ci_low=float(low), ci_high=float(high), n_source_groups=len(g))


class Run:
    def __init__(self, name, directory, features, translog, key_features=None):
        self.name, self.dir, self.features = name, Path(directory), Path(features)
        self.key_features = Path(key_features) if key_features else None
        self.manifest = json.loads((self.dir / 'run_manifest.json').read_text())
        self.debug = 'debug' in Path(self.manifest['notebook']).name
        self.translog, self._rows, self._canon = translog, {}, {}

    def task(self, result_set, case, fold):
        index = SETS.index(result_set) * 60 + CASES.index(case) * 10 + fold
        with open(self.dir / 'tasks' / result_set / f'{index:03d}.pkl', 'rb') as f:
            return pickle.load(f)

    def rows(self, grain):
        """Identity key and canonical source id of every row of the run's grain TSV, by position."""
        if grain not in self._rows:
            read = lambda base: pd.read_csv(base / f'nllb-features-{grain}.tsv', sep='\t', dtype=str,
                                            keep_default_na=False, quoting=csv.QUOTE_NONE, usecols=META)
            d = read(self.features)
            if getattr(self, "key_features", None) is not None:
                k = read(self.key_features)
                same = [c for c in META if c != 'tgt_token_ids']
                if len(k) != len(d) or not k[same].equals(d[same]):
                    raise ValueError(f'{self.name}: --row-keys rows differ from the run features ({grain})')
                d = k
            key = d[META].agg('\x1f'.join, axis=1).to_numpy()
            canon = [self.canonical(st, se, int(g), lang) for st, se, g, lang in
                     zip(d.study, d.session_id, d.src_segid, d.src_lang)]
            self._rows[grain] = (key, np.asarray(canon))
        return self._rows[grain]

    def canonical(self, study, session, segid, lang):
        k = (study, session, segid)
        if k not in self._canon:
            text = '_'.join(self.translog[(study, session)]['source_tokens'][segid])
            self._canon[k] = 'src_' + hashlib.sha256(json.dumps([lang, text], ensure_ascii=False,
                                                                separators=(',', ':')).encode()).hexdigest()
        return self._canon[k]

    def comparisons(self, scope, case):
        """{(model, reference): (row index, delta, converged)} pooled over the ten folds."""
        side, level, label = case
        sets = ('all', 'surp') if scope == 'all' else ('lpair', 'lpair_surp')
        out = {}
        for fold in range(10):
            pick = lambda s: (self.task(s, case, fold) if scope == 'all' else self.task(s, case, fold)[scope])[side][level][label]
            base, surp = pick(sets[0]), pick(sets[1])
            control = base.get('control', [None])[0]
            for gp, (r,) in base.items():
                if gp == 'control':
                    continue
                conv = r.get('converged', True) and (control is None or control.get('converged', True))
                self._add(out, (gp[8:], 'control'), r['test_index'], r['test_llh_delta'], conv)
            surp_control = surp.get('control', [None])[0]
            for gp, (r,) in surp.items():
                if gp == 'control':
                    continue
                model = f'{SURP[side]}+{gp[8:]}'
                if self.debug:   # flags as saved by cross_validate, before the cell-18 swap
                    vs_control, conv_c = r['test_llh_delta_base'], r.get('converged_base', True)
                    conv_s = r['converged']
                else:   # the authors' cell 18 / 44: same rows, plain control of the first result set
                    if len(control['test_llh']) != len(r['test_llh']):
                        raise ValueError('cell-18 rows differ')
                    vs_control = np.asarray(r['test_llh']) - np.asarray(control['test_llh'])
                    conv_c = r.get('converged', True) and control.get('converged', True)
                    conv_s = r.get('converged', True) and surp_control.get('converged', True)
                self._add(out, (model, 'control'), r['test_index'], vs_control, conv_c)
                self._add(out, (model, SURP[side]), r['test_index'], r['test_llh_delta'], conv_s)
        return out

    @staticmethod
    def _add(out, key, index, delta, converged):
        idx, d, c = out.get(key, ([], [], []))
        out[key] = (idx + list(index), d + list(delta), c + [bool(converged)])


def summarize(run, records, per_row):
    for scope in ['all'] + LANG_PAIRS:
        for case in CASES:
            side, level, label = case
            key_rows, canon = run.rows(GRAIN[side, level])
            for (model, reference), (idx, delta, conv) in run.comparisons(scope, case).items():
                idx, delta = np.asarray(idx), np.asarray(delta, float)
                row = dict(run=run.name, scope=scope, side=side, level=level, label=label, model=model,
                           reference=reference, n_test=len(delta), mean_delta_llh=float(np.mean(delta)),
                           eligible=bool(len(conv) == 10 and all(conv) and np.isfinite(delta).all()))
                if row['eligible']:
                    row.update(cluster(delta, canon[idx]))
                records.append(row)
                per_row[run.name, scope, case, model, reference] = pd.Series(delta, index=key_rows[idx])


def adjust(table):
    for _, ix in table.groupby('run').groups.items():
        sub = table.loc[ix]
        if len(sub) != 106 * sub.scope.nunique():
            raise ValueError(f'{sub.run.iloc[0]}: {len(sub)} comparisons for {sub.scope.nunique()} scopes')
        good = sub.eligible & np.isfinite(sub.p_source)
        p = sub.p_source.where(good, 1.)
        table.loc[ix, 'q_bh_source'] = np.where(good, multipletests(p, method='fdr_bh')[1], np.nan)
        table.loc[ix, 'p_holm_source'] = np.where(good, multipletests(p, method='holm')[1], np.nan)
    table['significant_source_bh'] = table.eligible & (table.mean_delta_llh > 0) & (table.q_bh_source < .05)
    return table


def main():
    global LANG_PAIRS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='NAME=RUN_DIR:FEATURES_DIR')
    ap.add_argument('--translog', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lim-final', help="lim_final summary/comparisons.tsv for the V09 cross-check")
    ap.add_argument('--row-keys', action='append', default=[], help='NAME=FEATURES_DIR (row identities)')
    ap.add_argument('--versus', action='append', default=[], help='NEW=BASE: change from run BASE to run NEW')
    a = ap.parse_args()
    row_keys = dict(spec.split('=', 1) for spec in a.row_keys)
    translog = {}
    for corpus, items in json.loads(Path(a.translog).read_text(encoding='utf-8')).items():
        for s in items:
            translog[s['study'], s['session_id']] = s
    runs = []
    for spec in a.run:
        name, rest = spec.split('=', 1)
        directory, features = rest.rsplit(':', 1) if ':' in rest[2:] else (rest, '')
        runs.append(Run(name, directory, features, translog, row_keys.pop(name, None)))
    if row_keys:
        raise SystemExit(f'--row-keys for unknown runs: {sorted(row_keys)}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    records, per_row = [], {}
    for run in runs:
        own = pd.read_csv(run.dir / 'comparisons.tsv', sep='\t')
        LANG_PAIRS = sorted(set(own.scope) - {'all'})
        if not LANG_PAIRS or len(own) != 106 * (1 + len(LANG_PAIRS)):
            raise ValueError(f'{run.name}: {len(own)} comparisons for language pairs {LANG_PAIRS}')
        summarize(run, records, per_row)
        mine = pd.DataFrame([r for r in records if r['run'] == run.name])
        merged = mine.merge(own, on=['scope', 'side', 'level', 'label', 'model', 'reference'], suffixes=('', '_nb'),
                            validate='one_to_one')
        if len(merged) != len(own) or not np.allclose(merged.mean_delta_llh, merged.mean_delta_llh_nb, rtol=1e-9, atol=1e-12):
            raise ValueError(f'{run.name}: per-row outputs disagree with the notebook table')
        for r in records:
            if r['run'] == run.name:
                m = merged[(merged.scope == r['scope']) & (merged.side == r['side']) & (merged.level == r['level'])
                           & (merged.label == r['label']) & (merged.model == r['model']) & (merged.reference == r['reference'])].iloc[0]
                r['p_notebook'], r['significant_notebook'] = float(m.pvalue), bool(m.significant)
    table = adjust(pd.DataFrame(records))
    table.to_csv(out / 'comparisons_all_runs.tsv', sep='\t', index=False)
    counts = table.groupby('run').agg(comparisons=('model', 'size'), eligible=('eligible', 'sum'),
                                      significant_notebook=('significant_notebook', 'sum'),
                                      significant_source_bh=('significant_source_bh', 'sum'))
    counts.to_csv(out / 'counts.tsv', sep='\t')
    print(counts.to_string())

    keys = ['scope', 'side', 'level', 'label', 'model', 'reference']
    author = [r.name for r in runs if not r.debug]
    if author:
        a0 = author[0]
        base = table[table.run == a0].set_index(keys)
        rows, joint = [], []
        for run in runs:
            if run.name == a0:
                continue
            other = table[table.run == run.name].set_index(keys)
            both = base.eligible & other.eligible
            joint.append(dict(run=run.name, both_eligible=int(both.sum()),
                              author_significant=int((base.significant_source_bh & both).sum()),
                              run_significant=int((other.significant_source_bh & both).sum())))
            for k in base.index:
                da, dd = per_row[(a0,) + (k[0], k[1:4]) + k[4:]], per_row[(run.name,) + (k[0], k[1:4]) + k[4:]]
                common = da.index.intersection(dd.index)
                diff = dd.loc[common] - da.loc[common]
                row = dict(run=run.name, **dict(zip(keys, k)), n_matched=len(common),
                           author_matched=float(da.loc[common].mean()), run_matched=float(dd.loc[common].mean()),
                           change_matched=float(diff.mean()))
                rows.append(row)
        pd.DataFrame(joint).to_csv(out / 'like_for_like_vs_author.tsv', sep='\t', index=False)
        pd.DataFrame(rows).to_csv(out / 'common_rows_vs_author.tsv', sep='\t', index=False)
        print(pd.DataFrame(joint).to_string(index=False))

    names = {r.name for r in runs}
    for spec in a.versus:
        new, old = spec.split('=', 1)
        if new not in names or old not in names:
            print(f'skipping --versus {spec}: run missing', flush=True)
            continue
        x, y = table[table.run == old].set_index(keys), table[table.run == new].set_index(keys)
        common = x.index.intersection(y.index)
        rows = []
        for k in common:
            dx, dy = per_row[(old,) + (k[0], k[1:4]) + k[4:]], per_row[(new,) + (k[0], k[1:4]) + k[4:]]
            both = dx.index.intersection(dy.index)
            rows.append(dict(zip(keys, k), mean_base=x.at[k, 'mean_delta_llh'], mean_new=y.at[k, 'mean_delta_llh'],
                             significant_base=bool(x.at[k, 'significant_source_bh']),
                             significant_new=bool(y.at[k, 'significant_source_bh']),
                             q_base=x.at[k, 'q_bh_source'], q_new=y.at[k, 'q_bh_source'],
                             n_base=len(dx), n_new=len(dy), n_matched=len(both),
                             change_matched=float((dy.loc[both] - dx.loc[both]).mean()) if len(both) else np.nan))
        v = pd.DataFrame(rows)
        tag = f'{new}_vs_{old}'.replace('/', '_')
        v.to_csv(out / f'versus_{tag}.tsv', sep='\t', index=False)
        only_new = y.index.difference(x.index)
        print(f'{new} vs {old}: {len(common)} common comparisons, significant {int(v.significant_base.sum())} -> '
              f'{int(v.significant_new.sum())}, flips {int((v.significant_base != v.significant_new).sum())}; '
              f'{len(only_new)} comparisons only in {new} '
              f"({int(y.loc[only_new, 'significant_source_bh'].sum())} significant)", flush=True)

    for name in table.run.unique():
        if name.startswith('DEBUG-EOS/'):
            primary = name.replace('DEBUG-EOS/', 'DEBUG/')
            if primary in set(table.run):
                x = table[table.run == primary].set_index(keys)
                y = table[table.run == name].set_index(keys)
                eos = pd.DataFrame({'mean_no_eos': x.mean_delta_llh, 'mean_eos': y.mean_delta_llh,
                                    'significant_no_eos': x.significant_source_bh, 'significant_eos': y.significant_source_bh})
                eos = eos[eos.mean_no_eos != eos.mean_eos]
                eos.to_csv(out / f"eos_sensitivity_{name.split('/')[1]}.tsv", sep='\t')
                print(name, 'comparisons changed by EOS:', len(eos),
                      'significance flips:', int((eos.significant_no_eos != eos.significant_eos).sum()))

    if a.lim_final:
        lf_all = pd.read_csv(a.lim_final, sep='\t')
        rows = []
        for name in table.run.unique():
            # XCHECK-V09 (debug notebook, V09) <-> lim_final DEBUG; AUTHOR (buggy notebook) <-> lim_final AUTHOR
            pipeline = {'XCHECK-V09': 'DEBUG', 'AUTHOR': 'AUTHOR'}.get(name.split('/')[0])
            if pipeline is None:
                continue
            lf = lf_all[lf_all.pipeline == pipeline]
            sample = name.split('/')[1]
            mine = table[table.run == name].copy()
            mine['case'] = mine.side + '_' + mine.level + '_' + mine.label.str.replace('log_', '')
            mine['model_lf'] = mine.model.apply(lambda m: '+'.join(LIM_FINAL_NAME.get(t, t) for t in m.split('+')))
            mine['reference_lf'] = mine.reference.map(lambda r: LIM_FINAL_NAME.get(r, r))
            m = mine.merge(lf[lf['sample'] == sample], left_on=['case', 'scope', 'model_lf', 'reference_lf'],
                           right_on=['case', 'scope', 'model', 'reference'], suffixes=('', '_lf'), validate='one_to_one')
            rows.append(dict(run=name, lim_final=f'{pipeline}/{sample}', matched=len(m),
                             max_abs_mean_diff=float((m.mean_delta_llh - m.mean_delta_llh_lf).abs().max()),
                             significant_here=int(m.significant_source_bh.sum()), significant_lim_final=int(m.significant_positive.sum()),
                             disagreements=int((m.significant_source_bh != m.significant_positive).sum()),
                             # author-style test (row permutation, p < .05, uncorrected) as reported by each
                             author_style_here=int(m.significant_notebook.sum()),
                             author_style_lim_final=int(((m.p_author < .05) & (m.mean_delta_llh_lf > 0)).sum())))
        pd.DataFrame(rows).to_csv(out / 'crosscheck_vs_lim_final.tsv', sep='\t', index=False)
        print(pd.DataFrame(rows).to_string(index=False))


LANG_PAIRS = []

if __name__ == '__main__':
    main()
