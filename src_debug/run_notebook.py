"""Execute a patched Lim et al. analysis notebook, one CV task or the summary.

The authors' notebook was run out of order (e.g. cell 24 uses `sigfig` from cell 29), so cells
are executed in an explicit dependency order in one namespace. Nothing is executed that is not
in the notebook file; the runner only sets the configuration (environment variables), checks
input hashes, provides the three constants the notebook imports from src_debug/train_util.py, and
records what ran.

  python src_debug/run_notebook.py --mode cv --task 17 --out runs/DEBUG_full        (tasks 0-239)
  python src_debug/run_notebook.py --mode summary --out runs/DEBUG_full --tables TABLES

Defaults: src_debug/result-analysis_debug.ipynb, features in attention-norm_debug/ of the repository, full sample. The paired
sample needs --sample paired --reference DIR, with DIR from make_paired_reference.py.
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import types
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent   # src_debug/
ROOT = HERE.parent
CV_ORDER = [0, 7, 9, 10, 11, 12, 14, 15, 16, 17, 40, 41, 42, 43]
# Essential cells first (tests, adjustment and comparison table), then figures and tables.
SUMMARY_ORDER = [0, 7, 9, 10, 11, 12, 14, 15, 16, 17, 19, 21, 18, 28, 29, 40, 41, 42, 43, 44, 45, 54, 30, 31, 55,
                 22, 24, 25, 26, 46, 33, 34, 36, 37, 38, 39, 48, 49, 50, 51, 52]
ESSENTIAL_UNTIL = 55
GRAINS = ('token-segment', 'segment-token', 'sentence-sentence')
N_TASKS = 240


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 23), b''):
            h.update(block)
    return h.hexdigest()


def train_util_shim(path):
    """src.train_util needs torch/torchmetrics; the notebook imports only constants from it."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ('seg_order', 'sides', 'side2labels'):
                values[name] = ast.literal_eval(node.value)
    module = types.ModuleType('src.train_util')
    module.__file__ = str(path)
    module.sides, module.side2labels = values['sides'], values['side2labels']
    module.levels = list(values['seg_order'].keys())   # train_util: levels = list(seg_order.keys())

    def unavailable(*_, **__):
        raise NotImplementedError('not used by result-analysis.ipynb')
    for name in ('get_train_dev_test', 'get_side_level_mean_max_features', 'sseg2tseg', 'tseg2sseg'):
        setattr(module, name, unavailable)
    package = types.ModuleType('src')
    package.__path__ = []
    package.train_util = module
    sys.modules['src'], sys.modules['src.train_util'] = package, module


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--notebook', default=str(HERE / 'result-analysis_debug.ipynb'))
    p.add_argument('--mode', choices=('cv', 'summary'), required=True)
    p.add_argument('--task', type=int, default=-1)
    p.add_argument('--features', default=str(ROOT / 'attention-norm_debug'), help='directory with nllb-features-{grain}.tsv')
    p.add_argument('--out', required=True)
    p.add_argument('--translog', default=str(ROOT / 'author' / 'data' / 'translog.json'))
    p.add_argument('--tables', default='', help='CRITT tables root (Figure 6 POS)')
    p.add_argument('--reference', default='', help='published TSV directory (paired sample)')
    p.add_argument('--sample', choices=('full', 'paired'), default='full')
    p.add_argument('--mgpt-eos', action='store_true', help='sensitivity path: mGPT WT with EOS boundary')
    p.add_argument('--train-util', default=str(HERE / 'train_util.py'))
    p.add_argument('--expect', help='JSON {path: sha256} that the inputs must match')
    a = p.parse_args()

    import pandas
    if int(pandas.__version__.split('.')[0]) >= 3:
        raise SystemExit('Run the notebook with pandas 2.x: it relies on pandas-2 positional '
                         'Series access and on astype(str) turning NaN into "nan".')
    if a.mode == 'cv' and not 0 <= a.task < N_TASKS:
        raise SystemExit(f'--task must be in 0..{N_TASKS - 1}')
    out = Path(a.out).resolve()
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(exist_ok=True)

    inputs = {f'features/{g}': Path(a.features) / f'nllb-features-{g}.tsv' for g in GRAINS}
    inputs['translog'] = Path(a.translog)
    if a.sample == 'paired':
        inputs.update({f'reference/{g}': Path(a.reference) / f'nllb-features-{g}.tsv' for g in GRAINS})
    inputs['notebook'] = Path(a.notebook)
    hashes = {k: sha(v) for k, v in inputs.items()}
    if a.expect:
        expected = json.loads(Path(a.expect).read_text())
        for k, v in expected.items():
            if k in hashes and hashes[k] != v:
                raise SystemExit(f'input hash mismatch: {k}')
    manifest = out / 'run_manifest.json'
    record = dict(notebook=str(Path(a.notebook).resolve()), sample=a.sample, mgpt_eos=a.mgpt_eos,
                  features=str(Path(a.features).resolve()), reference=a.reference, inputs=hashes)
    packages = {n: metadata.version(n) for n in ('numpy', 'pandas', 'scipy', 'statsmodels', 'scikit-learn',
                                                 'matplotlib', 'seaborn', 'wordfreq') if _installed(n)}
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if {k: previous.get(k) for k in record} != record:
            raise SystemExit(f'{manifest} was written for different inputs or settings')
        if previous['environment']['packages'] != packages:   # all tasks of a run share one environment
            raise SystemExit(f'package versions differ from {manifest}')
    else:
        record['environment'] = dict(python=sys.version, platform=platform.platform(), packages=packages)
        part = manifest.with_name(f'{manifest.name}.{os.getpid()}.part')   # array tasks start together
        part.write_text(json.dumps(record, indent=2) + '\n')
        os.replace(part, manifest)

    os.environ.update(LIM_FEATURES=str(Path(a.features).resolve()), LIM_OUT=str(out), LIM_MODE=a.mode,
                      LIM_TASK=str(a.task), LIM_TRANSLOG=str(Path(a.translog).resolve()),
                      LIM_TABLES=str(Path(a.tables).resolve()) if a.tables else '',
                      LIM_REFERENCE=str(Path(a.reference).resolve()) if a.reference else '',
                      LIM_SAMPLE=a.sample, LIM_MGPT_EOS='1' if a.mgpt_eos else '0', MPLBACKEND='Agg')
    train_util_shim(a.train_util)
    nb = json.loads(Path(a.notebook).read_text(encoding='utf-8'))
    order = CV_ORDER if a.mode == 'cv' else SUMMARY_ORDER
    namespace = {'__name__': '__main__'}
    os.chdir(out)
    status = dict(mode=a.mode, task=a.task, cells=[], failed=[])
    essential = True
    for cell in order:
        source = ''.join(nb['cells'][cell]['source'])
        start = time.time()
        print(f'--- cell {cell}', flush=True)
        try:
            exec(compile(source, f'{Path(a.notebook).name}:cell{cell}', 'exec'), namespace)
            status['cells'].append(dict(cell=cell, seconds=round(time.time() - start, 1)))
        except Exception:
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, flush=True)
            status['failed'].append(dict(cell=cell, error=trace.strip().splitlines()[-1]))
            if essential:
                _write_status(out, a, status)
                raise SystemExit(f'essential cell {cell} failed')
        if cell == ESSENTIAL_UNTIL:
            essential = False
    _write_status(out, a, status)
    if a.mode == 'summary':
        (out / 'SUMMARY_DONE').write_text('comparisons.tsv written; see logs/summary_status.json for figure cells\n')


def _installed(name):
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def _write_status(out, a, status):
    name = f'task_{a.task:03d}' if a.mode == 'cv' else 'summary'
    (out / 'logs' / f'{name}_status.json').write_text(json.dumps(status, indent=2) + '\n')


if __name__ == '__main__':
    main()
