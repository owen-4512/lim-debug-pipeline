# tests: tests of the pipeline

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

Each test is a script run with `python tests/NAME.py`; the docstring at the top of each file gives its arguments. Only the first two run on the repository alone. The others need models, the CRITT tables or finished runs, which are not in this repository. `lim_final` is an independent implementation of the corrected analysis written for this project; it and its runs are not in this repository either (see [PATCHES.md](../PATCHES.md), section 5).

| File | Checks | Needs |
|---|---|---|
| `test_patches.py` | `src_debug/` is the authors' code plus `patches/extraction_author_to_debug.diff`; `--write` writes the diff again after a change | – |
| `test_extraction.py` | Target-sentence labels (E9) and the word surprisal scorer (E10) | torch, transformers, pandas |
| `test_e11.py` | No artificial word starts in Chinese and Japanese targets (E11); other languages unchanged | NLLB tokenizer, Translog |
| `test_notebook_prep.py` | Source ids, folds and sample sizes of the debug notebook (N2, N3) | a run of `lim_final` (`audit/final_folds.tsv`, `audit/sample_counts.tsv`) and its features, reference, Translog |
| `test_notebook_scoring.py` | Held-out scores of the notebook (N1, N4, N5) against an independent implementation | a run of `lim_final` (its input tables and per-row scores) |
| `test_row_identity.py` | `checks/compare_runs.py` matches results with the right rows; the paired sample of the debug notebook holds every row of its reference | features, `author/reference`, the paired reference made by `src_debug/make_paired_reference.py`, Translog |
| `test_compare_smoke.py` | `checks/compare_runs.py` on a few finished tasks | a finished run, features, Translog |
