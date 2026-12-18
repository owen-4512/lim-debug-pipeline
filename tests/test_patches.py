"""The extraction code in src_debug/ is the authors' code plus the changes listed in patches/extraction_author_to_debug.diff.

  python tests/test_patches.py            check that the stored diff describes the current src_debug/
  python tests/test_patches.py --write    write the diff again after a change in src_debug/
"""
import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DIFF = HERE / 'patches' / 'extraction_author_to_debug.diff'
FILES = {'nmt_attention.py': 'author_src', 'data_util.py': 'author_src', 'attention_util.py': 'author_src',
         'data_correction.py': 'author_src', 'train_util.py': 'src'}
OTHER = {'run_notebook.py', 'make_paired_reference.py'}   # pipeline files that are not the authors' code


def current():
    out = []
    for name, folder in FILES.items():
        path = Path('author') / folder / name
        before, after = ((HERE / p).read_text(encoding='utf-8').splitlines(True) for p in (path, Path('src_debug') / name))
        out += difflib.unified_diff(before, after, path.as_posix(), f'src_debug/{name}')
    return ''.join(line if line.endswith('\n') else line + '\n' for line in out)


if __name__ == '__main__':
    assert {p.name for p in (HERE / 'src_debug').glob('*.py')} == set(FILES) | OTHER
    if '--write' in sys.argv:
        DIFF.write_text(current(), encoding='utf-8', newline='\n')
    assert DIFF.read_text(encoding='utf-8') == current(), 'run with --write'
    print('PASS the diff describes src_debug')
