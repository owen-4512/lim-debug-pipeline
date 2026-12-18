"""Build the two analysis notebooks from the authors' result-analysis.ipynb.

    notebooks/result-analysis.buggy.ipynb  = author notebook + N0 + N11  (execution only)
    src_debug/result-analysis_debug.ipynb  = author notebook + N0-N11    (all analysis fixes)

2026-12-09: N3 applies a pooled sample-size filter instead of fixing the four scopes of the paper;
the debug notebook then has 106 x (1 + number of language pairs) comparisons. The buggy notebook
is unchanged.

Every patch replaces text inside one existing cell and must match exactly once.
Two cells are appended (54: multiple-testing adjustment, 55: comparison table),
so the authors' cell numbers stay valid. Patch ids follow PATCHES.md.
Usage: python tools/build_notebooks.py
"""
import copy
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]   # repository root
AUTHOR = HERE / 'author' / 'result-analysis.ipynb'
AUTHOR_SHA = '3c7e1fcf542826dc96ddde18a698cb2577c9584136afc48632f51c33b7691013'
BOTH, DEBUG = ('buggy', 'debug'), ('debug',)

# --------------------------------------------------------------------------------------
# N0: configuration, task selection, saving and loading of CV results (both notebooks)
# --------------------------------------------------------------------------------------
N0_HEADER = r'''# ---- N0: run configuration, set by run_notebook.py through environment variables ----
import os, pickle, json
LIM = dict(features=os.environ.get('LIM_FEATURES', 'attention-norm'), out=os.environ.get('LIM_OUT', '.'),
           mode=os.environ.get('LIM_MODE', 'summary'), task=int(os.environ.get('LIM_TASK', '-1')),
           translog=os.environ.get('LIM_TRANSLOG', ''), tables=os.environ.get('LIM_TABLES', ''),
           reference=os.environ.get('LIM_REFERENCE', ''), sample=os.environ.get('LIM_SAMPLE', 'full'),
           mgpt_eos=os.environ.get('LIM_MGPT_EOS', '0') == '1')
LIM_SETS = ('all', 'surp', 'lpair', 'lpair_surp')
LIM_CASES = [('src', 'token', 'log_TrtS'), ('src', 'segment', 'log_TrtS'), ('tgt', 'token', 'log_TrtT'),
             ('tgt', 'segment', 'log_TrtT'), ('tgt', 'token', 'log_Dur'), ('tgt', 'segment', 'log_Dur')]
# One CV task = one result set x one side/level/label case x one fold (240 tasks).
# Sentence-level fits are skipped: no figure or test of the notebook uses them.
LIM_TASKS = [(s, c, f) for s in LIM_SETS for c in LIM_CASES for f in range(10)]

def lim_selected(result_set, side, level, label, fold):
    return LIM['mode'] == 'cv' and LIM_TASKS[LIM['task']] == (result_set, (side, level, label), fold)

LIM_DROP = ('md', 'summary', 'prediction', 'resid', 'random_effects', 'pearson', 'spearman', 'conf_int', 'pvalues', 'tvalues')

def lim_strip(x):
    # Keep scores, row identities and coefficients; drop fitted model objects.
    if isinstance(x, dict):
        return {k: lim_strip(v) for k, v in x.items() if not ('test_llh' in x and k in LIM_DROP)}
    if isinstance(x, list):
        return [lim_strip(v) for v in x]
    return x

def lim_save(result_set, results):
    if LIM['mode'] != 'cv' or LIM_TASKS[LIM['task']][0] != result_set:
        return
    path = os.path.join(LIM['out'], 'tasks', result_set, f"{LIM['task']:03d}.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.part', 'wb') as f:
        pickle.dump(lim_strip(results), f)
    os.replace(path + '.part', path)

def lim_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict):
            lim_merge(a.setdefault(k, {}), v)
        else:
            a.setdefault(k, []).extend(v)
    return a

def lim_load(result_set):
    merged = {}
    if result_set in ('all', 'surp'):
        merged = {side: {level: {label: {} for label in side2labels[side]} for level in levels} for side in sides}
    for i, task in enumerate(LIM_TASKS):
        if task[0] == result_set:
            with open(os.path.join(LIM['out'], 'tasks', result_set, f'{i:03d}.pkl'), 'rb') as f:
                lim_merge(merged, pickle.load(f))
    def order(x):
        for v in x.values():
            if isinstance(v, dict):
                order(v)
            else:
                v.sort(key=lambda r: r['fold'])
                assert [r['fold'] for r in v] == list(range(10)), 'incomplete CV results'
    order(merged)
    return merged

LIM_SESSIONS = None
def lim_sessions():
    """Frozen Translog sessions keyed by (study, session_id), with their corpus."""
    global LIM_SESSIONS
    if LIM_SESSIONS is None:
        with open(LIM['translog'], encoding='utf-8') as f:
            translog = json.load(f)
        LIM_SESSIONS = {}
        for corpus, items in translog.items():
            for s in items:
                key = (s['study'], s['session_id'])
                if key in LIM_SESSIONS and LIM_SESSIONS[key]['source_tokens'] != s['source_tokens']:
                    raise ValueError(f'Conflicting Translog sessions: {key}')
                LIM_SESSIONS[key] = dict(s, corpus=corpus)
    return LIM_SESSIONS
# ---- end N0 ----

'''

# --------------------------------------------------------------------------------------
# Debug helpers (N1-N8), ported from lim_final.py
# --------------------------------------------------------------------------------------
DEBUG_HELPERS = r'''# ---- debug helpers (N1-N8); same rules as lim_final.py ----
import csv, hashlib
import warnings as lim_warnings
from types import SimpleNamespace

LIM_META = ['src_lang', 'tgt_lang', 'study', 'session_id', 'src_tokens', 'tgt_tokens',
            'src_segid', 'tgt_segid', 'src_token_ids', 'tgt_token_ids']

def lim_canonical_ids(df):
    """N2: a source sentence is its language plus its full token sequence, read from Translog."""
    sessions, cache, out = lim_sessions(), {}, []
    for study, session, segid, lang in zip(df['study'], df['session_id'], df['src_segid'], df['src_lang']):
        key = (study, session, int(segid))
        if key not in cache:
            s = sessions[(study, session)]
            if s['source'] != lang:
                raise ValueError(f'Translog source language differs: {key}')
            text = '_'.join(s['source_tokens'][int(segid)])
            cache[key] = 'src_' + hashlib.sha256(json.dumps([lang, text], ensure_ascii=False,
                                                            separators=(',', ':')).encode()).hexdigest()
        out.append(cache[key])
    return out

def lim_in_reference(path):
    """Rows whose ten identity columns also occur in the published TSV of the same grain."""
    if not LIM['reference']:
        return np.ones(len(pd.read_csv(path, sep='\t', usecols=[0])), dtype=bool)  # same parser as get_data (skips blank lines)
    read = lambda p: pd.read_csv(p, sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE, usecols=LIM_META)
    own = pd.MultiIndex.from_frame(read(path)[LIM_META])
    ref = pd.MultiIndex.from_frame(read(os.path.join(LIM['reference'], os.path.basename(path)))[LIM_META])
    if not own.is_unique or not ref.is_unique:
        raise ValueError('Duplicate row identity')
    return np.asarray(own.isin(ref))

def lim_sample(data):
    """Paired sample: keep rows also present in the published TSVs (fold groups use all rows)."""
    if LIM['sample'] == 'full':
        return data
    if LIM['sample'] != 'paired' or not LIM['reference']:
        raise ValueError('paired sample needs LIM_REFERENCE')
    return {side: {level: df[df['in_reference']] for level, df in by_level.items()} for side, by_level in data.items()}

def lim_fit_mixed(md, maxiter=2000):
    """N4: L-BFGS first; if it fails or does not converge, BFGS and Powell are tried and a fit is
    accepted only if it converged, is finite, has a positive-definite information matrix, raised no
    Hessian warning and does not lower the training likelihood. Returns (fit, acceptable)."""
    def attempt(method, **options):
        info = dict(ok=False, converged=False, usable=False, information_positive=False)
        fit = None
        with lim_warnings.catch_warnings(record=True) as caught:
            lim_warnings.simplefilter('always')
            try:
                fit = md.fit(reml=True, method=[method], full_output=True, **options)
                sigma = float(np.std(fit.resid))
                info.update(ok=True, converged=bool(fit.converged), llf=float(fit.llf),
                            usable=bool(np.isfinite(fit.params).all() and np.isfinite(fit.llf) and np.isfinite(sigma) and sigma > 0))
                try:
                    h, singular = md.hessian(fit.params_object)
                    eigen = np.linalg.eigvalsh(-h)
                    info['information_positive'] = bool(np.isfinite(eigen).all() and eigen.min() > 0 and not singular)
                except Exception:
                    pass
            except Exception as exc:
                info['error'] = repr(exc)
        info['hessian_warning'] = any('Hessian' in str(w.message) for w in caught)
        return fit, info
    fit, info = attempt('lbfgs')
    if info['ok'] and info['converged'] and info['usable']:
        return fit, True
    choices = []
    for method in ('bfgs', 'powell'):
        candidate, ci = attempt(method, maxiter=maxiter)
        if (ci['ok'] and ci['converged'] and ci['usable'] and ci['information_positive'] and not ci['hessian_warning']
                and ('llf' not in info or ci['llf'] >= info['llf'] - 1e-4)):
            choices.append((candidate, ci))
    if choices:
        return max(choices, key=lambda c: c[1]['llf'])[0], True
    if fit is None:
        raise ValueError('MixedLM failed with every optimizer: ' + info.get('error', ''))
    return fit, False   # kept for the record; every comparison using it is ineligible

def lim_conditional(fitted, data):
    """N5: add training BLUPs for observed language pairs and translators; unseen levels get mean 0
    and contribute their random-intercept variance to the predictive variance."""
    model = fitted.model
    train = model.data.frame
    if model.k_re != 1 or model.k_vc != 1 or model.exog_vc.names != ['translator_id']:
        raise ValueError('Unexpected MixedLM random effects')
    lp, tr = {}, {}
    for gi, g in enumerate(model.group_labels):
        matrix = np.asarray(model.exog_vc.mats[0][gi])
        v = np.asarray(fitted.random_effects[g])
        if len(v) != 1 + matrix.shape[1] or not np.all(matrix.sum(1) == 1):
            raise ValueError('Unexpected VC design')
        lp[g] = float(v[0])
        values = matrix @ v[1:]
        labels = train.iloc[model.row_indices[g]]['translator_id'].to_numpy()
        for t in pd.unique(labels):
            z = values[labels == t]
            if not np.allclose(z, z[0], rtol=0, atol=1e-12):
                raise ValueError('Ambiguous translator BLUP')
            tr[g, t] = float(z[0])
    pairs, translators = data['lang_pair'].to_numpy(), data['translator_id'].to_numpy()
    mean = np.asarray(fitted.predict(data)) + np.array([lp.get(g, 0.) + tr.get((g, t), 0.) for g, t in zip(pairs, translators)])
    unknown_lp = np.array([g not in lp for g in pairs])
    unknown_tr = np.array([(g, t) not in tr for g, t in zip(pairs, translators)])
    variance = unknown_lp * float(fitted.cov_re.iloc[0, 0]) + unknown_tr * float(fitted.vcomp[0])
    return mean, variance

def lim_sign_p(sums, draws=19999, seed=44):
    """N6: one-sided sign-flip test on source-sentence sums, plus-one corrected."""
    values = np.asarray(sums, float)
    if len(values) == 0 or not np.isfinite(values).all():
        return np.nan
    target = values.sum()
    tol = 100 * np.finfo(float).eps * abs(target)
    rng_s, hits = np.random.default_rng(seed), 0
    for start in range(0, draws, 64):
        signs = 2 * rng_s.integers(0, 2, size=(min(64, draws - start), len(values)), dtype=np.int8) - 1
        hits += np.count_nonzero(signs @ values >= target - tol)
    return float((hits + 1) / (draws + 1))

def lim_group_sums(delta, groups):
    g = pd.DataFrame({'d': np.asarray(delta, float), 'g': np.asarray(groups)}).groupby('g').d.agg(['sum', 'count'])
    return g['sum'].to_numpy(), g['count'].to_numpy()

def lim_group_ci(delta, groups, seed=44, bootstrap=1999):
    """N8: resample whole source sentences; interval of total gain / total rows."""
    sums, counts = lim_group_sums(delta, groups)
    rng_b, values = np.random.default_rng(seed), []
    for start in range(0, bootstrap, 64):
        ix = rng_b.integers(0, len(sums), size=(min(64, bootstrap - start), len(sums)))
        values.extend(sums[ix].sum(1) / counts[ix].sum(1))
    return np.quantile(values, [.025, .975])

def lim_source_test(delta, groups, eligible):
    if len(delta) != len(groups):
        raise ValueError('scores and source groups differ in length')
    sums, _ = lim_group_sums(delta, groups)
    low, high = lim_group_ci(delta, groups)
    p = lim_sign_p(sums)
    return SimpleNamespace(pvalue=p, p_source=p, mean=float(np.mean(delta)), n=len(delta),
                           n_source_groups=len(sums), ci_low=float(low), ci_high=float(high), eligible=bool(eligible))

def lim_extra(results, flag='converged'):
    """Row source groups and convergence flags of the fits behind the tested delta, laid out as get_metric_vals."""
    return get_metric_vals(results, 'test_groups'), get_metric_vals(results, flag)

def lim_intervals(ax, df, x_order, hue_col, hue_order, colors):
    """N8: draw source-sentence bootstrap intervals at the plotted point positions."""
    for collection, hue, hue_colors in zip(ax.collections, hue_order, colors):
        for (x, _), ft, color in zip(collection.get_offsets(), x_order, hue_colors):
            rows = df[(df['feature'] == ft) & (df[hue_col] == hue)]
            if len(rows):
                low, high = lim_group_ci(rows['metric'], rows['group'])
                ax.vlines(x, low, high, color=color, lw=1.5, zorder=150)
# ---- end debug helpers ----

'''

# --------------------------------------------------------------------------------------
# Appended cells
# --------------------------------------------------------------------------------------
CELL54_BUGGY = '# Cell 54 (N7) is only active in the debug notebook: the authors use uncorrected p < .05.\n'
CELL54_DEBUG = r'''# N7: Benjamini-Hochberg and Holm over the planned comparisons (106 per scope: all + each language pair).
# Ineligible comparisons enter the adjustment with p = 1. Afterwards `.pvalue` holds the BH q
# for an eligible comparison with a positive mean gain and 1 otherwise, so every `.pvalue < .05`
# below reads "BH q < .05 and positive gain".
from statsmodels.stats.multitest import multipletests
lim_grid = []
for lim_family in [[sigfig, surp_sigfig_control, surp_sigfig_surp]] + \
        [[lpair_sigfig[lp], lpair_sigfig_control[lp], lpair_sigfig_surp[lp]] for lp in sorted(lang_pairs)]:
    for sig in lim_family:
        for side in sides:
            for level in ['token', 'segment']:
                for label in side2labels[side]:
                    lim_grid.extend(sig[side][level][label].values())
lim_n = 106 * (1 + len(lang_pairs))
assert len(lim_grid) == lim_n and len({id(x) for x in lim_grid}) == lim_n, (len(lim_grid), lim_n)
lim_good = np.array([x.eligible and np.isfinite(x.p_source) for x in lim_grid])
lim_p = np.where(lim_good, [x.p_source for x in lim_grid], 1.)
for method, name in [('fdr_bh', 'q_bh'), ('holm', 'p_holm')]:
    for x, ok, value in zip(lim_grid, lim_good, multipletests(lim_p, method=method)[1]):
        setattr(x, name, value if ok else np.nan)
for x, ok in zip(lim_grid, lim_good):
    x.pvalue = x.q_bh if (ok and x.mean > 0) else 1.0
print('eligible', int(lim_good.sum()), 'of', lim_n, '; BH q < .05 with positive gain:', sum(x.pvalue < .05 for x in lim_grid))
'''
CELL55 = r'''# N0: comparison table of this run, one row per planned comparison (530).
lim_surp = {'src': 'src_surp', 'tgt': 'xent'}
lim_rows = []
def lim_export(scope, results, sig, metric, combo, reference):
    vals = get_metric_vals(results, metric, concat_values=True)
    for side in sides:
        for level in ['token', 'segment']:
            for label in side2labels[side]:
                df = vals[side][level][label]
                for ft, s in sig[side][level][label].items():
                    d = np.asarray(df[df['predictor'] == f'control+{ft}']['metric'], float)
                    lim_rows.append(dict(scope=scope, side=side, level=level, label=label,
                                         model=f'{lim_surp[side]}+{ft}' if combo else ft,
                                         reference=lim_surp[side] if reference == 'surp' else 'control',
                                         mean_delta_llh=float(np.mean(d)), n_test=len(d), pvalue=float(s.pvalue),
                                         **{k: getattr(s, k, np.nan) for k in ('p_source', 'q_bh', 'p_holm', 'ci_low', 'ci_high',
                                                                                'n_source_groups', 'eligible')}))
lim_export('all', all_results, sigfig, 'test_llh_delta', False, 'control')
lim_export('all', surp_control_results, surp_sigfig_control, 'test_llh_delta', True, 'control')
lim_export('all', surp_control_results, surp_sigfig_surp, 'test_llh_delta_surp', True, 'surp')
for lp in sorted(lang_pairs):
    lim_export(lp, lpair_results[lp], lpair_sigfig[lp], 'test_llh_delta', False, 'control')
    lim_export(lp, lpair_surp_results[lp], lpair_sigfig_control[lp], 'test_llh_delta', True, 'control')
    lim_export(lp, lpair_surp_results[lp], lpair_sigfig_surp[lp], 'test_llh_delta_surp', True, 'surp')
lim_table = pd.DataFrame(lim_rows)
assert len(lim_table) == 530, len(lim_table)
lim_table['significant'] = (lim_table['pvalue'] < .05) & (lim_table['mean_delta_llh'] > 0)
lim_table.to_csv(os.path.join(LIM['out'], 'comparisons.tsv'), sep='\t', index=False)
print('significant comparisons:', int(lim_table['significant'].sum()), 'of', len(lim_table))
'''

N11_POS = r'''# N11: the authors' TPR-DB/multiLing-src/T*.src XML files are not available. Part of speech
# comes from the frozen CRITT source-text (ST) tables: UPoS column (any capitalisation), CSV
# quoting, joined per session on (zero-based segment, word); ambiguous or missing keys stay NaN.
LIM_UPOS = {'ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM', 'PART', 'PRON', 'PROPN',
            'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X'}

def lim_st_pos(study, session):
    s = lim_sessions()[(study, session)]
    path = os.path.join(LIM['tables'], s['corpus'], f'{study}-tables', f'{session}.st')
    if not os.path.isfile(path):
        return {}
    st = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    cols = {c.strip().lstrip('\ufeff').casefold(): c for c in st.columns}
    if not all(k in cols for k in ('stseg', 'stoken', 'upos')):
        return {}
    tags = {}
    for seg, word, tag in st[[cols['stseg'], cols['stoken'], cols['upos']]].itertuples(index=False, name=None):
        try:
            key = (int(seg) - 1, word)
        except ValueError:
            continue
        if tag in LIM_UPOS:
            tags.setdefault(key, set()).add(tag)
    return {k: next(iter(v)) for k, v in tags.items() if len(v) == 1}
'''
N11_POS_APPLY = r'''lim_pos = {key: lim_st_pos(*key) for key in set(zip(multiLing_token['study'], multiLing_token['session_id']))}
multiLing_token['POS'] = [lim_pos[(st, se)].get((int(g), w)) for st, se, g, w in zip(
    multiLing_token['study'], multiLing_token['session_id'], multiLing_token['src_segid'], multiLing_token['src_tokens'])]
print('POS matched', int(multiLing_token['POS'].notnull().sum()), 'of', len(multiLing_token))
'''


CELL55_DEBUG = CELL55.replace('one row per planned comparison (530).', 'one row per planned comparison (106 per scope).').replace(
    'assert len(lim_table) == 530, len(lim_table)', 'assert len(lim_table) == 106 * (1 + len(lang_pairs)), len(lim_table)')
assert CELL55_DEBUG.count('106 * (1 + len(lang_pairs))') == 1 and '(106 per scope)' in CELL55_DEBUG


def uncomment(text):
    return '\n'.join(line[2:] if line.startswith('# ') else line for line in text.split('\n'))


N3_POOLED = r'''lim_passing = set(filter(lambda x: filter_lpair(x, threshold=100), lang_pairs))
print("language pairs passing the authors' per-fold filter on these folds:", sorted(lim_passing))

# N3: the per-fold rule depends on the fold draw (under the complete folds en-de has a fold with 82
# test rows). The source-group test pools the ten folds, so the test rows are pooled as well: a
# language pair is analysed if, with the authors' row filter, it has more than kfold x threshold test
# rows in total and more than 5 x threshold training rows in every fold.
def lim_filter_pooled(lpair, threshold=100):
    n_test = []
    for train, test in zip(trains, tests):
        train = train['src']['token']
        test = test['src']['token']
        train = train[train['lang_pair'] == lpair]
        test = test[test['lang_pair'] == lpair]
        for side in sides:
            for level in ['token', 'segment']:
                for label in side2labels[side]:
                    train = train[train[label].notnull()]
                    test = test[test[label].notnull()]
        if len(train) <= 5*threshold:
            return False
        n_test.append(len(test))
    print('  ', lpair, 'test rows per fold:', n_test, 'total:', sum(n_test))
    return sum(n_test) > len(tests)*threshold

lang_pairs = set(filter(lambda x: lim_filter_pooled(x, threshold=100), sorted(lang_pairs)))
print('language pairs analysed (N3, pooled filter):', sorted(lang_pairs))'''

CELL44 = ("# for lpair in lang_pairs:\n#     for side in sides:\n#         for level in ['token', 'segment']:\n"
          "#             for label in side2labels[side]:\n#                 for gp, ress in lpair_surp_results[lpair][side][level][label].items():\n"
          "#                     if gp != 'control':\n#                         for i in range(len(ress)):\n"
          "#                             if 'test_llh_delta_surp' not in lpair_surp_results[lpair][side][level][label][gp][i]:\n"
          "#                                 lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta_surp'] = lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta']\n"
          "#                                 lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta'] =  [llh-ctrl_llh for llh, ctrl_llh in zip(\n"
          "#                                     lpair_surp_results[lpair][side][level][label][gp][i]['test_llh'], lpair_results[lpair][side][level][label]['control'][i]['test_llh'])]")

# (patch id, variants, cell, old, new); applied in this order
PATCHES = [
    # ---------------- N0: execute the analysis from frozen inputs (both) ----------------
    ('N0', BOTH, 0, 'from wordfreq import word_frequency\n', N0_HEADER + 'from wordfreq import word_frequency\n'),
    ('N0', BOTH, 7, "data = get_data('attention-norm', standardize=False)", "data = get_data(LIM['features'], standardize=False)  # N0"),
    ('N0', BOTH, 10, "                'conf_int': mdf.conf_int()}",
     "                'conf_int': mdf.conf_int(), 'converged': bool(mdf.converged)}  # N0: convergence recorded"),
    ('N0', BOTH, 14, "                for k, v in res[side][level][label].items():",
     "                for k, v in res[side][level].get(label, {}).items():  # N0: cases of other tasks are absent"),
    ('N0', BOTH, 15, "    return llh_delta, llh, control_llh",
     "    res['test_index'] = list(test_lb.index)  # N0: row identity of the scores\n    return llh_delta, llh, control_llh"),
    ('N0', BOTH, 16, 'def cross_validate(trains, tests, control_features, features):',
     "def cross_validate(trains, tests, control_features, features, result_set='all'):"),
    ('N0', BOTH, 16, '    for train, test in zip(trains, tests):', '    for fold_i, (train, test) in enumerate(zip(trains, tests)):'),
    ('N0', BOTH, 16, '                for label in side2labels[side]:\n',
     '                for label in side2labels[side]:\n'
     '                    if not lim_selected(result_set, side, level, label, fold_i):  # N0: one task per run\n'
     '                        continue\n'),
    ('N0', BOTH, 16, '                    results[side][level][label] = gp_result\n',
     "                    for res in gp_result.values():\n                        res['fold'] = fold_i\n"
     '                    results[side][level][label] = gp_result\n'),
    ('N0', BOTH, 16, '# all_results = cross_validate(trains, tests, control_features, features)',
     "if LIM['mode'] == 'cv':  # N0: the CV call the authors left commented out\n"
     "    all_results = cross_validate(trains, tests, control_features, features)\n"
     "    lim_save('all', all_results)"),
    ('N0', BOTH, 17, '# surp_control_results = cross_validate(trains, tests, surp_control_features, att_features)',
     "if LIM['mode'] == 'cv':  # N0\n"
     "    surp_control_results = cross_validate(trains, tests, surp_control_features, att_features, result_set='surp')\n"
     "    lim_save('surp', surp_control_results)"),
    ('N0', BOTH, 21, 'import json, pickle, cloudpickle\n', 'import json, pickle\n'),
    ('N0', BOTH, 21, "with open('mixed_models/all-results.pkl', 'rb') as f:\n    all_results = pickle.load(f)\n    \n"
                     "with open('mixed_models/surp-control-results.pkl', 'rb') as f:\n    surp_control_results = pickle.load(f)\n    \n"
                     "with open('mixed_models/lpair-results.pkl', 'rb') as f:\n    lpair_results = pickle.load(f)\n    \n"
                     "with open('mixed_models/lpair-surp-results.pkl', 'rb') as f:\n    lpair_surp_results = pickle.load(f)",
     "# N0: results of this run, merged from the per-task CV outputs (not the authors' pickles)\n"
     "all_results = lim_load('all')\nsurp_control_results = lim_load('surp')\n"
     "lpair_results = lim_load('lpair')\nlpair_surp_results = lim_load('lpair_surp')"),
    ('N0', BOTH, 33, "yerr=sem_coef,", "yerr=ci_coef,"),
    ('N0', BOTH, 33, "# fig, axes = plt.subplots(30,1, figsize=(2, 45), sharey=False, sharex=False)\n",
     "# fig, axes = plt.subplots(30,1, figsize=(2, 45), sharey=False, sharex=False)\n"
     "from matplotlib.patches import Patch  # N0: used below but never imported\n"),
    ('N0', BOTH, 41, "    return {'test_llh': llh, 'params': dict(zip(features, reg.coef_)), 'md': reg}",
     "    return {'test_llh': llh, 'params': dict(zip(features, reg.coef_)), 'md': reg, 'test_index': list(test.index)}  # N0"),
    ('N0', BOTH, 42, 'def cross_validate_by_langpairs(lang_pairs, trains, tests, control_features, features):',
     "def cross_validate_by_langpairs(lang_pairs, trains, tests, control_features, features, result_set='lpair'):"),
    ('N0', BOTH, 42, '        for train, test in zip(trains, tests):', '        for fold_i, (train, test) in enumerate(zip(trains, tests)):'),
    ('N0', BOTH, 42, '                    for label in side2labels[side]:\n',
     '                    for label in side2labels[side]:\n'
     '                        if not lim_selected(result_set, side, level, label, fold_i):  # N0\n'
     '                            continue\n'),
    ('N0', BOTH, 42, '                        results[side][level][label] = gp_result\n',
     "                        for res in gp_result.values():\n                            res['fold'] = fold_i\n"
     '                        results[side][level][label] = gp_result\n'),
    ('N0', BOTH, 42, '# lpair_results = cross_validate_by_langpairs(lang_pairs, trains, tests, control_features, features)',
     "if LIM['mode'] == 'cv':  # N0\n"
     "    lpair_results = cross_validate_by_langpairs(lang_pairs, trains, tests, control_features, features)\n"
     "    lim_save('lpair', lpair_results)"),
    ('N0', BOTH, 43, '# lpair_surp_results = cross_validate_by_langpairs(lang_pairs, trains, tests, surp_control_features, att_features)',
     "if LIM['mode'] == 'cv':  # N0\n"
     "    lpair_surp_results = cross_validate_by_langpairs(lang_pairs, trains, tests, surp_control_features, att_features, result_set='lpair_surp')\n"
     "    lim_save('lpair_surp', lpair_surp_results)"),
    ('N0', BOTH, 44, CELL44, '# N0: un-commented; the results loaded in cell 21 need this step\n' + uncomment(CELL44)),

    # ---------------- N11: POS source (both; the authors' XML is unavailable) ----------------
    ('N11', BOTH, 49, "from lxml import etree\npenn2uni", N11_POS + "penn2uni"),
    ('N11', BOTH, 49, "for textid in range(1, 7):\n    tree = etree.parse(f'TPR-DB/multiLing-src/T{textid}.src')",
     "for textid in []:  # N11: XML source unavailable (see lim_st_pos above)\n    tree = etree.parse(f'TPR-DB/multiLing-src/T{textid}.src')"),
    ('N11', BOTH, 49, "multiLing_token['POS'] = multiLing_token[['text', 'src_tokens', 'src_segid']].apply(lambda x: text_token_pos[int(x[0][-1])][f'{x[1]}_{int(x[2]+1)}'], axis=1)\n",
     N11_POS_APPLY + "multiLing_token = multiLing_token[multiLing_token['POS'].notnull()]  # rows without a POS cannot be plotted\n"),

    # ---------------- N1 (B5): missing values and matched reference models ----------------
    ('N1', DEBUG, 0, "    df['y_ent'] = df['y_ent'].fillna(0) # first token entropy always 0 because attention can only be on itself",
     "    # N1: undefined y_ent stays NaN (was fillna(0)); each model uses only rows where its variables are defined"),
    ('N1', DEBUG, 16, "def cross_validate(trains, tests, control_features, features, result_set='all'):",
     "def cross_validate(trains, tests, control_features, features, result_set='all', base_features=None):"),
    ('N1', DEBUG, 16,
     "                    gp_result = {}\n"
     "                    gp_result['control'] = mixed_model(control_features[side][level], ['translator_id'], 'lang_pair', train[side][level], label)\n"
     "                    for gp in features[side]:\n"
     "                        currset = f'control+{gp}'\n"
     "                        gp_result[currset] = mixed_model(control_features[side][level] + [gp], ['translator_id'], 'lang_pair', \n"
     "                                                           train[side][level], label)\n"
     "                        \n"
     "                        test_llh_delta, test_llh, control_llh = get_test_llh(gp_result[currset], gp_result['control'], test[side][level], label)\n"
     "                        gp_result[currset]['test_llh_delta'] = test_llh_delta\n"
     "                        gp_result[currset]['test_llh'] = test_llh\n"
     "                        gp_result['control']['test_llh'] = control_llh\n",
     "                    gp_result, fits = {}, {}\n"
     "                    def fit(fts, rows):  # one fit per feature set and training-row set\n"
     "                        key = (tuple(fts), tuple(rows.index))\n"
     "                        if key not in fits:\n"
     "                            fits[key] = mixed_model(fts, ['translator_id'], 'lang_pair', rows, label)\n"
     "                        return fits[key]\n"
     "                    for gp in features[side]:\n"
     "                        currset = f'control+{gp}'\n"
     "                        # N1: the feature model and its reference(s) are fitted on the same training rows\n"
     "                        # and scored on the same test rows: those where all their variables are defined.\n"
     "                        needed = [label] + control_features[side][level] + [gp]\n"
     "                        train_m = train[side][level].dropna(subset=needed)\n"
     "                        test_m = test[side][level].dropna(subset=needed)\n"
     "                        gp_result[currset] = dict(fit(control_features[side][level] + [gp], train_m))\n"
     "                        reference = fit(control_features[side][level], train_m)\n"
     "                        test_llh_delta, test_llh, control_llh = get_test_llh(gp_result[currset], reference, test_m, label)\n"
     "                        gp_result[currset]['test_llh_delta'] = test_llh_delta\n"
     "                        gp_result[currset]['test_llh'] = test_llh\n"
     "                        own = gp_result[currset]['converged']\n"
     "                        gp_result[currset]['converged'] = own and reference['converged']  # fits behind test_llh_delta\n"
     "                        if base_features is not None:  # plain controls, same rows (replaces the cell-18 recomputation)\n"
     "                            base = fit(base_features[side][level], train_m)\n"
     "                            gp_result[currset]['test_llh_delta_base'] = get_test_llh(gp_result[currset], base, test_m, label)[0]\n"
     "                            gp_result[currset]['converged_base'] = own and base['converged']\n"),
    ('N1', DEBUG, 17, "att_features, result_set='surp')", "att_features, result_set='surp',\n"
                                                         "                                          base_features=control_features)  # N1"),
    ('N1', DEBUG, 18,
     "surp_control_results[side][level][label][gp][i]['test_llh_delta'] =  [llh-ctrl_llh for llh, ctrl_llh in zip(\n"
     "                                surp_control_results[side][level][label][gp][i]['test_llh'], all_results[side][level][label]['control'][i]['test_llh'])]",
     "surp_control_results[side][level][label][gp][i]['test_llh_delta'] = surp_control_results[side][level][label][gp][i]['test_llh_delta_base']  # N1\n"
     "                            r = surp_control_results[side][level][label][gp][i]  # convergence flags follow their deltas\n"
     "                            r['converged_surp'], r['converged'] = r['converged'], r['converged_base']"),
    ('N1', DEBUG, 41, "def linear_regression(train, test, features, label):\n    train = train[train[label].notnull()]\n    test = test[test[label].notnull()]\n",
     "def linear_regression(train, test, features, label, required=None):\n"
     "    # N1: drop rows with any missing model variable; a reference passes the feature model's variables\n"
     "    train = train.dropna(subset=[label] + list(required or features))\n"
     "    test = test.dropna(subset=[label] + list(required or features))\n"),
    ('N3', DEBUG, 41, "    llh = [likelihood([pred], [label], std) for pred, label in zip(reg.predict(test[features]), test[label].values)]\n",
     "    # N3: a fold can hold no test row of a language pair (da-en); it then contributes no score\n"
     "    preds = reg.predict(test[features]) if len(test) else []\n"
     "    llh = [likelihood([pred], [label], std) for pred, label in zip(preds, test[label].values)]\n"),
    ('N1', DEBUG, 42, "features, result_set='lpair'):", "features, result_set='lpair', base_features=None):"),
    ('N1', DEBUG, 42,
     "                        gp_result = {}\n"
     "                      \n"
     "                        gp_result['control'] = linear_regression(train0, test0, control_features[side][level], label)\n"
     "                        for gp in features[side]:\n"
     "                            currset = f'control+{gp}'\n"
     "                            gp_result[currset] = linear_regression(train0, test0, control_features[side][level] + [gp], label)\n"
     "                            gp_result[currset]['test_llh_delta'] = [llh - ctrl_llh for llh, ctrl_llh in zip(gp_result[currset]['test_llh'],gp_result['control']['test_llh'])]\n",
     "                        gp_result = {}\n"
     "                        for gp in features[side]:\n"
     "                            currset = f'control+{gp}'\n"
     "                            needed = control_features[side][level] + [gp]  # N1: same rows for model and reference(s)\n"
     "                            gp_result[currset] = linear_regression(train0, test0, needed, label)\n"
     "                            reference = linear_regression(train0, test0, control_features[side][level], label, required=needed)\n"
     "                            gp_result[currset]['test_llh_delta'] = [llh - ctrl_llh for llh, ctrl_llh in zip(gp_result[currset]['test_llh'], reference['test_llh'])]\n"
     "                            if base_features is not None:\n"
     "                                base = linear_regression(train0, test0, base_features[side][level], label, required=needed)\n"
     "                                gp_result[currset]['test_llh_delta_base'] = [llh - b for llh, b in zip(gp_result[currset]['test_llh'], base['test_llh'])]\n"),
    ('N1', DEBUG, 43, "att_features, result_set='lpair_surp')", "att_features, result_set='lpair_surp',\n"
                                                                   "                                                    base_features=control_features)  # N1"),
    ('N1', DEBUG, 44,
     "lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta'] =  [llh-ctrl_llh for llh, ctrl_llh in zip(\n"
     "                                    lpair_surp_results[lpair][side][level][label][gp][i]['test_llh'], lpair_results[lpair][side][level][label]['control'][i]['test_llh'])]",
     "lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta'] = lpair_surp_results[lpair][side][level][label][gp][i]['test_llh_delta_base']  # N1\n"
     "                                r = lpair_surp_results[lpair][side][level][label][gp][i]\n"
     "                                r['converged_surp'], r['converged'] = r['converged'], r.get('converged_base', True)"),

    # ---------------- debug helpers, WT/EOS path, canonical ids, sample membership ----------------
    ('N1-N8', DEBUG, 0, '# ---- end N0 ----\n\n', '# ---- end N0 ----\n\n' + DEBUG_HELPERS),
    ('E10', DEBUG, 0, "def preprocess(df, standardize=True):\n    labels = ['TrtS', 'Dur', 'TrtT']\n",
     "def preprocess(df, standardize=True):\n    labels = ['TrtS', 'Dur', 'TrtT']\n"
     "    if LIM['mgpt_eos']:  # sensitivity path: mGPT WT surprisal with EOS in the boundary set\n"
     "        df['src_surp'], df['tgt_surp'], df['xmi'] = df['src_surp_eos'], df['tgt_surp_eos'], df['xmi_eos']\n"),
    ('N2', DEBUG, 0, "    sent_sent_df = preprocess(pd.read_csv(sent_sent_file, sep='\\t'), standardize=standardize)\n",
     "    sent_sent_df = preprocess(pd.read_csv(sent_sent_file, sep='\\t'), standardize=standardize)\n"
     "    for df, path in ((tok_seg_df, tok_seg_file), (seg_tok_df, seg_tok_file), (sent_sent_df, sent_sent_file)):\n"
     "        df['canonical_src_seq_id'] = lim_canonical_ids(df)  # N2\n"
     "        df['in_reference'] = lim_in_reference(path)  # paired-sample membership\n"),

    # ---------------- N2 + N3: source-sentence identity and complete ten-fold split ----------------
    ('N2/N3', DEBUG, 11, "random_seqs = rng.permutation(data['src']['token']['src_seq_id'].unique())\n",
     "random_seqs = rng.permutation(sorted(data['src']['token']['canonical_src_seq_id'].unique()))  # N2/N3\n"
     "data = lim_sample(data)  # paired sample after the fold groups are fixed from all rows\n"),
    ('N3', DEBUG, 12, "foldsize = nseqs//kfold\nfor i in range(0, kfold*foldsize, foldsize):\n    test_ids = random_seqs[i:i+foldsize]\n",
     "for test_ids in np.array_split(random_seqs, kfold):  # N3: every sentence in exactly one of ten folds\n"),
    ('N3', DEBUG, 40, "lang_pairs = set(filter(lambda x: filter_lpair(x, threshold=100), lang_pairs))\nprint(lang_pairs)",
     N3_POOLED),
    ('N2', DEBUG, 12, "test_dt[side][level] = df[df['src_seq_id'].isin(test_ids)]",
     "test_dt[side][level] = df[df['canonical_src_seq_id'].isin(test_ids)]"),
    ('N2', DEBUG, 12, "train_dt[side][level] = df[~df['src_seq_id'].isin(test_ids)]",
     "train_dt[side][level] = df[~df['canonical_src_seq_id'].isin(test_ids)]"),

    # ---------------- N4: optimizer rescue ----------------
    ('N4', DEBUG, 10, '            mdf = md.fit(method=["lbfgs"])\n',
     '            mdf, lim_ok = lim_fit_mixed(md)  # N4: L-BFGS, then BFGS/Powell if needed\n'),
    ('N4', DEBUG, 10, "'converged': bool(mdf.converged)}", "'converged': lim_ok}"),

    # ---------------- N5: conditional held-out scoring ----------------
    ('N5', DEBUG, 15, "    test_control_preds = control_md.predict(test_lb) \n    test_preds = md.predict(test_lb)\n",
     "    # N5: training BLUPs for observed levels; unseen levels add their variance\n"
     "    test_control_preds, control_extra = lim_conditional(control_md, test_lb)\n"
     "    test_preds, extra = lim_conditional(md, test_lb)\n"),
    ('N5', DEBUG, 15, "    control_std = np.std(control_res['resid'])\n    std = np.std(res['resid'])\n",
     "    control_std = np.sqrt(np.std(control_res['resid']) ** 2 + control_extra)\n"
     "    std = np.sqrt(np.std(res['resid']) ** 2 + extra)\n"),
    ('N5', DEBUG, 15, "[likelihood([pred], [label], control_std) for pred, label in zip(test_control_preds, test_labels)]",
     "[likelihood([pred], [label], s) for pred, label, s in zip(test_control_preds, test_labels, control_std)]"),
    ('N5', DEBUG, 15, "[likelihood([pred], [label], std) for pred, label in zip(test_preds, test_labels)]",
     "[likelihood([pred], [label], s) for pred, label, s in zip(test_preds, test_labels, std)]"),

    # ---------------- N6: source-sentence sign test ----------------
    ('N6', DEBUG, 15, "    res['test_index'] = list(test_lb.index)  # N0: row identity of the scores\n",
     "    res['test_index'] = list(test_lb.index)  # N0: row identity of the scores\n"
     "    res['test_groups'] = list(test_lb['canonical_src_seq_id'])  # N6: source sentence of each score\n"),
    ('N6', DEBUG, 41, "'md': reg, 'test_index': list(test.index)}",
     "'md': reg, 'test_index': list(test.index),\n            'test_groups': list(test['canonical_src_seq_id']), 'converged': True}"),
    ('N6', DEBUG, 28, "def get_delta_sigfig(llh, delta_col='test_llh_delta'):", "def get_delta_sigfig(llh, delta_col='test_llh_delta', extra=None):"),
    ('N6', DEBUG, 28,
     "                        ft_vals = [v for vals in df[df['predictor'] == ft]['metric'].values for v in vals]\n"
     "                        control_vals = np.zeros(len(ft_vals))\n",
     "                        ft_vals = [v for vals in df[df['predictor'] == ft]['metric'].values for v in vals]\n"
     "                        if extra is not None:  # N6: one sign per source sentence (own seed, no shared rng)\n"
     "                            groups, converged = (e[side][level][label] for e in extra)\n"
     "                            ft_groups = [g for gs in groups[groups['predictor'] == ft]['metric'].values for g in gs]\n"
     "                            ok = converged[converged['predictor'] == ft]['metric']\n"
     "                            sigfig[side][level][label][ft.replace('control+', '')] = lim_source_test(\n"
     "                                ft_vals, ft_groups, bool(ok.all()) and len(ok) == 10)\n"
     "                            continue\n"
     "                        control_vals = np.zeros(len(ft_vals))\n"),
    ('N6', DEBUG, 29, "sigfig = get_delta_sigfig(llh)", "sigfig = get_delta_sigfig(llh, extra=lim_extra(all_results))"),
    ('N6', DEBUG, 29, "surp_sigfig_control = get_delta_sigfig(surp_llh)",
     "surp_sigfig_control = get_delta_sigfig(surp_llh, extra=lim_extra(surp_control_results))"),
    ('N6', DEBUG, 29, "surp_sigfig_surp = get_delta_sigfig(surp_llh_surp)",
     "surp_sigfig_surp = get_delta_sigfig(surp_llh_surp, extra=lim_extra(surp_control_results, 'converged_surp'))"),
    ('N6', DEBUG, 45, "lpair_sigfig[lpair] = get_delta_sigfig(lpair_llh_delta[lpair])",
     "lpair_sigfig[lpair] = get_delta_sigfig(lpair_llh_delta[lpair], extra=lim_extra(lpair_results[lpair]))"),
    ('N6', DEBUG, 45, "lpair_sigfig_control[lpair] = get_delta_sigfig(lpair_llh_delta_control[lpair])",
     "lpair_sigfig_control[lpair] = get_delta_sigfig(lpair_llh_delta_control[lpair], extra=lim_extra(lpair_surp_results[lpair]))"),
    ('N6', DEBUG, 45, "lpair_sigfig_surp[lpair] = get_delta_sigfig(lpair_llh_delta_surp[lpair])",
     "lpair_sigfig_surp[lpair] = get_delta_sigfig(lpair_llh_delta_surp[lpair], extra=lim_extra(lpair_surp_results[lpair], 'converged_surp'))"),

    # ---------------- N8: source-sentence bootstrap intervals in Figures 2-4 ----------------
    ('N8', DEBUG, 24, "llh_delta_surp_surp = get_metric_vals(surp_control_results, 'test_llh_delta_surp', concat_values=True)\n",
     "llh_delta_surp_surp = get_metric_vals(surp_control_results, 'test_llh_delta_surp', concat_values=True)\n"
     "llh_groups = get_metric_vals(all_results, 'test_groups', concat_values=True)  # N8\n"),
    ('N8', DEBUG, 24, "            df = llh_delta[side][level][label]\n",
     "            df = llh_delta[side][level][label]\n            df['group'] = llh_groups[side][level][label]['metric'].values  # N8\n"),
    ('N8', DEBUG, 24, "capsize=.0, join=False, hue='level'", "capsize=.0, errorbar=None, join=False, hue='level'"),
    ('N8', DEBUG, 24, "        ax.legend().remove()\n",
     "        lim_intervals(ax, df, fts, 'level', ['token', 'segment'], [tok_colors, seg_colors])  # N8\n        ax.legend().remove()\n"),
    ('N8', DEBUG, 26, "            llh_delta_surp_surp = get_metric_vals(res, 'test_llh_delta_surp', concat_values=True)\n",
     "            llh_delta_surp_surp = get_metric_vals(res, 'test_llh_delta_surp', concat_values=True)\n"
     "            llh_groups = get_metric_vals(res, 'test_groups', concat_values=True)  # N8\n"),
    ('N8', DEBUG, 26, "                surp_df = llh_delta_surp_control[side][level][label]\n",
     "                surp_df = llh_delta_surp_control[side][level][label]\n"
     "                surp_df['group'] = llh_groups[side][level][label]['metric'].values  # N8\n"),
    ('N8', DEBUG, 26, "                surp_ddf = llh_delta_surp_surp[side][level][label]\n",
     "                surp_ddf = llh_delta_surp_surp[side][level][label]\n"
     "                surp_ddf['group'] = llh_groups[side][level][label]['metric'].values  # N8\n"),
    ('N8', DEBUG, 26, "            surp_df = pd.concat(surp_dfs + surp_ddfs)\n",
     "            surp_df = pd.concat(surp_dfs + surp_ddfs)\n            surp_df['hue'] = surp_df['level'] + ' ' + surp_df['delta']  # N8\n"),
    ('N8', DEBUG, 26, "capsize=.0, join=False, \n", "capsize=.0, errorbar=None, join=False, \n"),
    ('N8', DEBUG, 26, "            ax.get_legend().remove()\n",
     "            lim_intervals(ax, surp_df, fts, 'hue', ['token *ctrl', 'token *ctrl+surp', 'segment *ctrl', 'segment *ctrl+surp'],\n"
     "                          [[c] * len(fts) for c in sns.color_palette('Paired')[:4]])  # N8\n"
     "            ax.get_legend().remove()\n"),
    ('N8', DEBUG, 46, "    lpair_llh_delta_surp[lpair] = get_metric_vals(lpair_surp_results[lpair], 'test_llh_delta_surp', concat_values=True)\n",
     "    lpair_llh_delta_surp[lpair] = get_metric_vals(lpair_surp_results[lpair], 'test_llh_delta_surp', concat_values=True)\n"
     "    lpair_llh_groups[lpair] = get_metric_vals(lpair_results[lpair], 'test_groups', concat_values=True)  # N8\n"),
    ('N8', DEBUG, 46, "lpair_llh_delta, lpair_llh_delta_surp, lpair_llh_delta_control = {}, {}, {}\n",
     "lpair_llh_delta, lpair_llh_delta_surp, lpair_llh_delta_control = {}, {}, {}\nlpair_llh_groups = {}  # N8\n"),
    ('N8', DEBUG, 46, "            df = lpair_llh_delta[lpair][side]['token'][label]\n",
     "            df = lpair_llh_delta[lpair][side]['token'][label]\n"
     "            df['group'] = lpair_llh_groups[lpair][side]['token'][label]['metric'].values  # N8\n"),
    ('N8', DEBUG, 46, "            df1 = lpair_llh_delta[lpair][side]['segment'][label]\n",
     "            df1 = lpair_llh_delta[lpair][side]['segment'][label]\n"
     "            df1['group'] = lpair_llh_groups[lpair][side]['segment'][label]['metric'].values  # N8\n"),
    ('N8', DEBUG, 46, "capsize=.0, join=False, hue='level'", "capsize=.0, errorbar=None, join=False, hue='level'"),
    ('N8', DEBUG, 46, "            ax.legend().remove()\n",
     "            lim_intervals(ax, df, fts, 'level', ['token', 'segment'], [tok_colors, seg_colors])  # N8\n            ax.legend().remove()\n"),

    # ---------------- N9: Figure 5 error bars ----------------
    ('N9', DEBUG, 33, "                ci_coef = df.groupby('feature').std()\n                ci_coef *= 1.96\n                ci_coef = ci_coef.sort_values('ft_idx').coef / 2 \n",
     "                # N9: mean +/- one between-fold SD, in the same order as the bars (the authors' std\n"
     "                # was sorted by std(ft_idx) = 0, i.e. alphabetically, and scaled by 1.96/2)\n"
     "                ci_coef = df.groupby('feature').coef.std().reindex(mean_coef.index)\n"),

    # ---------------- N10: Figure 6 allocation ----------------
    ('N10', DEBUG, 49, "multiLing_token = multiLing_token[multiLing_token['POS'].notnull()]  # rows without a POS cannot be plotted\n",
     "# N10: rows without a POS stay here; figures 6a/6b drop them after any allocation\n"),
    ('N10', DEBUG, 50, "df = sdf[(sdf['log_TrtS'].notnull())]\n", "df = sdf[(sdf['log_TrtS'].notnull()) & (sdf['POS'].notnull())]  # N10\n"),
    ('N10', DEBUG, 51,
     "df = sdf[(sdf['log_Dur'].notnull())]\n"
     "segment_counts = df[['study', 'session_id', 'tgt_token_ids', 'log_Dur']].groupby(['study', 'session_id', 'tgt_token_ids']).count()\n"
     "df['log_Dur'] = df[['study', 'session_id', 'tgt_token_ids', 'log_Dur']].apply(lambda x: np.exp(x[3])/segment_counts.loc[x[0], x[1], x[2]].log_Dur, axis=1)\n"
     "df['log_Dur'] = np.log(df.log_Dur)\n"
     "\n"
     "for ft in fts:\n"
     "    if ft!='log_Dur':\n"
     "        df[ft] = df[['study', 'session_id', 'tgt_token_ids', ft]].apply(lambda x: x[3]/segment_counts.loc[x[0], x[1], x[2]].log_Dur, axis=1)        \n",
     "df = sdf[(sdf['log_Dur'].notnull())]\n"
     "# N10: a target segment is identified with its sentence (tgt_segid); the share of each source word is\n"
     "# computed over all candidate rows before rows without a POS are dropped.\n"
     "segment_counts = df.groupby(['study', 'session_id', 'tgt_segid', 'tgt_token_ids'])['log_Dur'].transform('count')\n"
     "df['log_Dur'] = np.log(np.exp(df['log_Dur']) / segment_counts)\n"
     "for ft in fts:\n"
     "    if ft!='log_Dur':\n"
     "        df[ft] = df[ft] / segment_counts\n"
     "df = df[df['POS'].notnull()]\n"),
    ('N10', DEBUG, 52,
     "segment_counts = df[['study', 'session_id', 'tgt_token_ids', 'log_Dur']].groupby(['study', 'session_id', 'tgt_token_ids']).count()\n"
     "df['log_Dur'] = df[['study', 'session_id', 'tgt_token_ids', 'log_Dur']].apply(lambda x: np.exp(x[3])/segment_counts.loc[x[0], x[1], x[2]].log_Dur, axis=1)\n"
     "df['log_Dur'] = np.log(df.log_Dur)\n",
     "segment_counts = df.groupby(['study', 'session_id', 'tgt_segid', 'tgt_token_ids'])['log_Dur'].transform('count')  # N10\n"
     "df['log_Dur'] = np.log(np.exp(df['log_Dur']) / segment_counts)\n"),
    ('N10', DEBUG, 52,
     "        df[ft] = df[['study', 'session_id', 'tgt_token_ids', ft]].apply(lambda x: x[3]/segment_counts.loc[x[0], x[1], x[2]].log_Dur, axis=1)\n",
     "        df[ft] = df[ft] / segment_counts  # N10\n"),
]


def code_cell(source):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': source.splitlines(True)}


def build(variant, author):
    nb = copy.deepcopy(author)
    log = []
    for pid, variants, cell, old, new in PATCHES:
        if variant not in variants:
            continue
        text = ''.join(nb['cells'][cell]['source'])
        count = text.count(old)
        if count != 1:
            raise SystemExit(f'{variant} {pid} cell {cell}: expected one match, found {count}:\n{old}')
        nb['cells'][cell]['source'] = text.replace(old, new).splitlines(True)
        log.append((pid, cell))
    nb['cells'].append(code_cell(CELL54_DEBUG if variant == 'debug' else CELL54_BUGGY))
    nb['cells'].append(code_cell(CELL55_DEBUG if variant == 'debug' else CELL55))
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    return nb, log


def main():
    raw = AUTHOR.read_bytes()
    if hashlib.sha256(raw).hexdigest() != AUTHOR_SHA:
        raise SystemExit('author notebook differs from the frozen copy')
    author = json.loads(raw)
    out = HERE / 'notebooks'
    out.mkdir(exist_ok=True)
    (HERE / 'patches').mkdir(exist_ok=True)
    for variant in ('buggy', 'debug'):
        nb, log = build(variant, author)
        path = HERE / 'src_debug' / 'result-analysis_debug.ipynb' if variant == 'debug' else out / 'result-analysis.buggy.ipynb'
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
        # Reviewable diff of code cells against the authors' notebook.
        lines = []
        for i, (a, b) in enumerate(zip(author['cells'] + [None, None], nb['cells'])):
            before = ''.join(a['source']).splitlines(True) if a and a['cell_type'] == 'code' else []
            after = ''.join(b['source']).splitlines(True) if b['cell_type'] == 'code' else []
            if before != after:
                lines += difflib.unified_diff(before, after, f'author/result-analysis.ipynb:cell{i}',
                                              f'{path.relative_to(HERE).as_posix()}:cell{i}')
        (HERE / 'patches' / f'notebook_{variant}.diff').write_text(
            ''.join(l if l.endswith('\n') else l + '\n' for l in lines), encoding='utf-8', newline='\n')
        print(variant, len(log), 'patches', hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
