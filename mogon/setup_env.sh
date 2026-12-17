#!/bin/bash
# Run once on a Mogon login node (pip needs the internet):
#   LIM_FINAL_DEPS=/path/used/by/lim_final bash mogon/setup_env.sh   (same as for lim_debug_patched_20261207)
# Installs pandas 2.x into python-deps/ and records the PYTHONPATH in mogon/deps.env.
set -euo pipefail
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); export PKG
source "$PKG/mogon/common.sh"
: "${LIM_FINAL_DEPS:?set LIM_FINAL_DEPS to the statsmodels/wordfreq directory used by the lim_final run}"
lim_base_env
deps=$PKG/python-deps
python -m pip install --no-deps --target "$deps" -r "$PKG/mogon/requirements-notebook.txt"
PYTHONPATH="$deps:$LIM_FINAL_DEPS" python - <<'PY'
import importlib, sys
from importlib import metadata
required = {'numpy': 'numpy', 'pandas': 'pandas', 'scipy': 'scipy', 'statsmodels': 'statsmodels',
            'sklearn': 'scikit-learn', 'wordfreq': 'wordfreq', 'dateutil': 'python-dateutil'}
optional = {'matplotlib': 'matplotlib', 'seaborn': 'seaborn'}   # figure cells only (after cell 55)
for module, dist in {**required, **optional}.items():
    try:
        m = importlib.import_module(module)
        print(f'{dist:16s} {metadata.version(dist):10s} {m.__file__}')
    except ImportError as e:
        print(f'{dist:16s} MISSING ({e})')
        if module in required:
            sys.exit(f'required module {module} is missing')
import pandas
assert pandas.__version__.startswith('2.'), pandas.__version__
s = pandas.Series([float('nan')]).astype(str)
assert s[0] == 'nan'
print('OK: pandas', pandas.__version__)
PY
printf 'LIM_PYTHONPATH=%q\n' "$deps:$LIM_FINAL_DEPS" > "$PKG/mogon/deps.env"
echo "wrote $PKG/mogon/deps.env"
