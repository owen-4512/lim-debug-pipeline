# patches: all changes as diffs

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

Every change to the authors' code, as diffs. [PATCHES.md](../PATCHES.md) explains each patch.

| File | Content |
|---|---|
| `extraction_author_to_debug.diff` | Feature extraction: authors' code → `src_debug/` (E1–E11) |
| `extraction_v10_to_v11_E11.diff` | Patch E11 alone: from the control condition (V10) to the pipeline (V11) |
| `notebook_debug.diff` | Analysis notebook: authors' → debug (N0–N11) |
| `notebook_buggy.diff` | Analysis notebook: authors' → comparison version (only made to run) |

Written by `tests/test_patches.py --write` and `tools/build_notebooks.py`.
