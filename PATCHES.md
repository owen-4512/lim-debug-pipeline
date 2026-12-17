# Minimal-patch pipeline for Lim et al. (2024): patch notes

<p align="right"><kbd><b>English</b></kbd> <a href="PATCHES.zh.md"><kbd>中文</kbd></a></p>

## 0. Versions

**2026-12-17: one pipeline.** Until then the debug features were made in two steps: all sessions with E1–E10 (V10), then the sessions with a zh/ja target again with E11, spliced into V10 (V11). `src_debug/` now does this in one run. The intermediate sources (`src_v08/`), `build_src_debug.py` and `splice_extraction.py` are gone; the code as it ran for the report is in commit `b57229c`.

- E11 applies to the target side only, as in V11. The two-step code would also have applied it to zh **source** sentences if it had been run on all sessions (zh-pt, study MS13: 34 sessions, 1.3–1.8% of the rows). That would give features other than those behind the report. The zh source sentences therefore still carry the artificial `▁` (see section 4).
- `result-analysis_debug.ipynb` is byte-identical to the notebook used for the report (sha256 `8d47d99e…`); only its name is new.
- `make_paired_reference.py` no longer needs V10. The lists it writes are byte-identical to those used for the report.
- Section 5 has the checks of the fused pipeline.

**2026-12-09: E11 and pooled N3**, relative to `lim_debug_patched_20261207`:

**E11: no artificial word boundaries in zh/ja** (diff as it ran on 2026-12-09: `patches/extraction_v10_to_v11_E11.diff`)

- In the authors' `data_util.py`, `tokenize_sequence` calls the NLLB tokenizer separately for each CRITT word, which puts a `▁` before every word. Chinese and Japanese are written without spaces, so these word boundaries are artificial.
- E11 still encodes zh/ja word by word, and the authors' word alignment (`get_rel_ids`) is unchanged. But words after the first are encoded with a tokenizer whose Metaspace prefix is switched off (`nospace_encoder`). Only the sentence-initial word keeps its `▁`, as it would if the whole sentence were the input.
- mGPT (input with spaces, see E10): no spaces are added for zh/ja.
- WT: zh/ja text contains no word-boundary markers, so there is no boundary to move. The WT value for zh/ja therefore equals the raw subword sum (`WTScorer.score(..., spaced=False)`). EOS plays no role either: the `*_eos` columns for zh/ja equal the raw sum.
- Local checks (`tests/test_e11.py`, passing with transformers 4.57 and 5.9): in the 2,983 zh and 2,868 ja sentences of the Translog data, no word after the first starts with `▁`, and every word gets at least one subword. The number of NLLB subwords falls from 117,529 to 85,524 for zh and from 112,369 to 85,999 for ja. The encoding of da and de is unchanged.
- A difference that remains: subword boundaries are forced to fall on CRITT word boundaries (for example, ja `こと|に` is not merged into `ことに`). About 36% of the zh sentences and 4% of the ja sentences are encoded exactly as the whole sentence would be. Real spaces inside a CRITT word (for example `マイル x`) keep their `▁`.

- Paired sample (corrected 2026-12-10): `tgt_token_ids` is one of the identity columns used to match the paired sample. E11 changes it, so V11 cannot be matched directly with the published TSV. `make_paired_reference.py` matches the zh/ja rows on the other nine columns and writes the list with V11 identities. The DEBUG/paired run made before this correction (636 comparisons) is void.

**N3: pooled screening of language pairs** (`build_notebooks.py`, cells 40, 41, 54, 55)

- Before (12-07 version): the language pairs were fixed to the four in the paper.
- Now: the authors' per-fold rule (more than 100 test rows and more than 500 training rows in every fold) still runs and is printed, but a pooled criterion is applied. With the same row filters, a pair needs more than 10 × 100 test rows over the ten folds together, and more than 500 training rows in every fold. The reason is that the source-sentence group test pools the ten folds anyway.
- On V10 (same result for paired and full), all 6 candidate pairs that reach count_thresh pass: da-en, en-da, en-de, en-es, en-hi, en-zh. The authors' four pairs are only the outcome under their original folds. The number of comparisons rises from 530 to 742 (7 scopes × 106), and BH and Holm are applied over all 742.
- da-en has no test rows in two folds (folds 2 and 6). `linear_regression` no longer calls `predict` on an empty test set; such a fold contributes no scores (cell 41).
- The buggy notebook is unchanged (its hash is still `e6d8e5d9…`).

## 1. Overview and files

This directory applies minimal patches to the authors' original files and produces two runnable pipelines:

- **Version with the bugs (AUTHOR)**: the authors' original features and notebook, with only the execution patches N0 and N11.
- **Version without the bugs (DEBUG)**: E1–E11 in the extraction and N0–N11 in the notebook.

There are also two auxiliary paths. They were run only in the 12-07 version and are not rerun here:

- **mGPT EOS sensitivity path (DEBUG-EOS)**: EOS is added to mGPT's WT word-boundary set; everything else is as in DEBUG.
- **Cross-check (XCHECK-V09)**: the debug notebook runs on the V09 features and is compared with the DEBUG results of the independent implementation `lim_final.py`.

The notebook patches are generated by `build_notebooks.py`: every replacement must match exactly once, and the hash of the authors' notebook is checked first. The extraction patches are in `src_debug/` itself; `tests/test_patches.py` checks that the diff against the authors' code is complete.

| Path | Content |
|---|---|
| `author/author_src/` | The authors' original extraction code, unpacked from `lim_author_snapshot_mogon_20261118.tar.gz`. Identical to the public version, except that one variable in `nmt_attention.py` has another name (`src_oologit` → `src_oologits`), which has no effect |
| `author/result-analysis.ipynb` | The authors' notebook as run locally (sha256 `c0282350…`). Compared with the public version it has six extra cells that install and import packages, and other outputs; the analysis code is the same |
| `author/train_util.py`, `author/data/translog.json`, `author/reference/*.tsv` | The authors' original files, identical to the public version |
| `src_debug/` | The authors' extraction code with E1–E11; `train_util.py` and `data_correction.py` are unchanged |
| `build_notebooks.py` → `result-analysis_debug.ipynb`, `notebooks/result-analysis.buggy.ipynb` | Notebook patches |
| `patches/extraction_author_to_debug.diff` | All extraction changes from the authors' code to `src_debug` (E1–E11) |
| `patches/extraction_v10_to_v11_E11.diff` | E11 as it ran on 2026-12-09 |
| `patches/notebook_{buggy,debug}.diff` | Changes in the two notebooks relative to the authors' notebook |
| `run_notebook.py` | Executes the notebook cells in dependency order: CV mode runs a single task, summary mode aggregates |
| `check_extraction.py`, `check_results.py` | Acceptance checks of features and results against those behind the report |
| `compare_runs.py` | Comparison of the versions with and without the bugs, EOS sensitivity, cross-check against `lim_final` |
| `tests/` | Local tests (see section 5) |
| `mogon/` | Slurm jobs and the runbook (`mogon/RUNBOOK.md`) |

## 2. Extraction patches E1–E10 (E11: see section 0)

E1–E8 were already part of the earlier V08 code (`final_debug_20261203_SsnDzG0J/code/final_source/`). The parts marked ★ were added after V08.

| Patch | Register item | Change |
|---|---|---|
| E1 | 19 Extraction compatibility | `.logit` → `.logits` |
| E2 | 19 Extraction compatibility | Loads the models from a local path and adds the missing language-code mapping. ★ Stops with an error when `--max` is given: the argument was accepted but never implemented, so removing it does not change the output |
| E3 | 10 Session filter | `and` → `or` in the exclusion condition (a session is excluded only if both study and session match) |
| E4 | 13 Zero segment index | Filters out rows with `STseg=0` or `TTseg=0` |
| E5 | 9 Causal surprisal | `prefix_lm`: BOS plus the input shifted right by one; the mask is shifted with it, and `xmi` is recomputed accordingly |
| E6 | 12 Cross-attention padding | Passes the target query mask, so that only queries in the text itself are kept |
| E7 | 14 Source-side context | Removes the language-tag position |
| E8 | 11 Target-side positions | `read_ids = tgt_ids + 1`; text keys are taken from `2…last+1`; NaN is kept when y2cont has no preceding context |
| ★ E9 | 8 Target-sentence labels | `data_util.py`, around line 409: `get_sentence_label_value(tgt_sent_id, label, source=False)`, so target-sentence labels are read from the TTseg rows |
| ★ E10 | 7 WT decoding | See below |

**E10: whitespace-trailing (WT) word surprisal.** It is defined as:

WT = raw − cost(boundary before the word) + cost(boundary after the word)

The cost of a boundary is the negative log probability of landing in the "word-boundary set" at that position. In detail:

- `WTScorer` is ported from the project's `nmt_attention_wt.py`. `WTDataset` overrides `get_rel_ids` to return the word boundaries along with the subword indices.
- NLLB's word-boundary set consists of the subwords starting with `▁`, plus EOS.
- mGPT's word-boundary set consists of the subwords starting with `Ġ`. The mGPT input now contains spaces: every word after the first is written as `" " + word`.
- `prefix_lm` now feeds BOS plus all ids, so that `logits[L]` gives the prediction after the last token.
- The main columns `xent`, `src_surp`, `tgt_surp` and `xmi` now hold WT values. The normalisation is unchanged.
- 7 new columns:
  - `xent_raw`, `xmi_raw`, `src_surp_raw`, `tgt_surp_raw`: the original subword sums, for the regression check;
  - `xmi_eos`, `src_surp_eos`, `tgt_surp_eos`: the version with EOS in mGPT's word-boundary set, for the sensitivity path.
- The output grows from 32 to 39 columns.

**Regression gate of the 12-07 version** (that version's `check_extraction.py`, V10 against V09; for the V11 against V10 gate of this version, see section 2 of the runbook):

- Must match: row identity and order, the 5 behavioural labels, `src_posq`/`tgt_posq`, the 11 attention columns (rtol 1e-5), and `xent_raw` against V09's `xent`.
- Reported only, not gated: differences and correlations between the WT and raw columns, the correlation of mGPT's raw values on the spaced input with V09, and the number of NaN values.
- E9 has no effect at the three grains token-segment, segment-token and sentence-sentence, so the gate requires unchanged labels.

## 3. Notebook patches N0–N11

`build_notebooks.py` generates both notebooks from the authors' original notebook:

- the buggy version has 26 patches, sha256 `e6d8e5d9…`;
- the debug version has 83 patches, sha256 `8d47d99e…` (82 patches and `cc36daac…` in the 12-07 version).

Both versions get two extra cells at the end: cell 54 (N7; only a comment in the buggy version) and cell 55 (N0 exports `comparisons.tsv` and asserts the number of rows: 530 in the buggy version; 106 per scope, 742 in total, in the debug version).

| Patch | Version | Register item | Cells | Change |
|---|---|---|---|---|
| N0 | both | 19 Execution check | 0, 7, 10, 14, 15, 16, 17, 21, 33, 41–44; new: 55 | See below |
| N11 | both | 17 Part-of-speech matching | 49 | See below |
| N1 | debug | 2 Missing values and matched references | 0, 16–18, 41–44 | See below |
| N2 | debug | 1 Source-sentence groups | 0, 11, 12 | The source-sentence ID is now "source language + full token sequence of the source sentence" (`canonical_src_seq_id`) |
| N3 | debug | 1 Coverage of the ten folds | 11, 12, 40 | Permutes the sorted canonical IDs, and replaces the floor split with `np.array_split`. Language pairs are screened with the pooled criterion, see section 0 |
| N4 | debug | 4 Convergence and eligibility for inference | 10 | `lim_fit_mixed`: when L-BFGS fails or does not converge, BFGS and then Powell are tried. A fit is usable only if it converged, is finite and has a positive definite information matrix |
| N5 | debug | 3 Held-out scoring of mixed models | 15 | The mean is now the fixed effects plus the BLUPs from training. For unseen language pairs or translators, the variance of the corresponding random intercept is added to the row variance |
| N6 | debug | 5 Source-sentence test | 15, 28, 29, 41, 45 | Replaces the row-level permutation test with a sign-flip test over source-sentence groups (19,999 draws, seed 44, add-one correction) |
| N7 | debug | 6 Multiple comparisons | new: 54 | See below |
| N8 | debug | 15 Intervals in Figures 2–4 | 24, 26, 46 | Replaces the row-level bootstrap with a bootstrap over source-sentence groups (`errorbar=None` plus `lim_intervals`) |
| N9 | debug | 18 Error bars in Figure 5 | 33 | See below |
| N10 | debug | 16 Allocation in Figure 6b | 49–52 | Adds `tgt_segid` to the grouping key; computes the denominator first and filters by part of speech afterwards |
| E10 path | debug | 7 (sensitivity) | 0 | With `LIM_MGPT_EOS=1`, `src_surp`, `tgt_surp` and `xmi` use the `_eos` columns |

**N0** makes these changes in both versions:

- It does not read the authors' pkl files but reruns the cross-validation.
- Each task's result is saved separately. A task is result set × case × fold, 240 in total.
- The summary reads these results back and merges them.
- It records convergence.
- It adds the undefined `sem_coef` and the missing `Patch` import, so that the notebook can run.

**N11** is applied to both versions. The external XML files the authors read (`TPR-DB/multiLing-src`) are not available, so both versions read UPoS from the CRITT ST tables instead. The buggy version keeps the authors' treatment and drops rows without a part of speech. The debug version handles these rows in N10.

**N1** makes these changes:

- It removes `fillna(0)` for `y_ent`.
- The reference models (control and surp-control) are refitted on the rows where the feature model has finite values, and scored on the same test rows.
- The gain of a combined model over control no longer borrows the control fit in `all_results`, but uses `test_llh_delta_base` on the same rows.
- The convergence flag attached to each gain comes from the fits behind that gain.

**The language pairs in N3 (as done in the 12-07 version; replaced by the pooled criterion in the 2026-12-09 version, see section 0).** The authors' filter in cell 40 decides which language pairs get a separate OLS analysis: if any single fold has ≤100 test rows (or ≤500 training rows), the separate analysis of that pair is skipped entirely.

- This filter only decides whether a pair gets a separate analysis. It removes no data: the rows of skipped pairs remain in the mixed models of the all scope.
- Under the authors' original folds (grouped by `src_seq_id`, floor split, with the bug), the four pairs en-da, en-de, en-hi and en-zh all pass, as in the paper. The smoke test of the buggy version reproduced this.
- With ten complete folds (canonical source-sentence IDs, 281 sentences split into ten folds with `array_split`), the outcome changes:
  - en-de has fewer source sentences; one fold gets only 82 test rows, so the pair is skipped in both paired and full;
  - in the paired sample, en-da has one fold with only 10 test rows and is skipped as well.
- Applying the filter would reduce the number of comparisons from 530 to 318, and the results could no longer be set against the buggy version and `lim_final`.
- Solution:
  - the debug version still runs the filter and prints the pairs that pass (`language pairs passing the filter on these folds`);
  - the language pairs are fixed to the four selected under the authors' folds, as in the paper and in `lim_final`;
  - folds with few test rows take part in the cross-validation as usual;
  - the buggy version is not changed.
- Cost: the held-out estimates of these folds are noisier. The significance test pools the ten folds by source-sentence group, so a small test set in a single fold has limited influence. The report should state this.

**N7** applies BH and Holm corrections over all planned comparisons (742 in this version, 530 in the 12-07 version):

- Comparisons that are not eligible for inference get p = 1.
- `.pvalue` holds the q value only for comparisons that are eligible and have a mean > 0. For all others it is 1.

**N9**: the error bars in Figure 5 now show the standard deviation across folds, aligned with the feature order of `mean_coef`. The authors' `ci_coef` is in alphabetical order: it is sorted by std(ft_idx), which is always 0.

## 4. Not patched, to be stated in the report

- Word-by-word NLLB encoding of zh/ja with artificial `▁`: corrected by E11 on the target side (see section 0). The zh source sentences of zh-pt (MS13) are not corrected, in NLLB and in mGPT.
- Cross-attention uses the query at the point where the word is being predicted; self-attention uses the query after the word has been read. This is a choice of definition.
- The sentence-level fits are not part of the selected tasks and are not used in any figure or table.
- `standardize` is actually passed as `False` (register item D3), so it is not a problem.
- The buggy version uses the feature TSV files published by the authors. The authors' extraction code cannot run at all because of the `.logit` error. AUTHOR in `lim_final` is handled in the same way.

## 5. Environment and local checks

**Environment:**

- The notebook needs pandas 2.x: it relies on positional access to a Series (`x[0]`) and on `astype(str)` turning NaN into `'nan'`. `run_notebook.py` refuses to run with pandas ≥ 3.
- On Mogon, `mogon/setup_env.sh` installs only pandas 2.3.3 into `python-deps/`. numpy, scipy, statsmodels, scikit-learn and wordfreq are the versions used by `lim_final`.
- The `run_manifest.json` of each run records the input hashes and package versions. They must be the same for all 240 tasks of a run, or an error is raised.

**Fused pipeline, local checks (2026-12-17):**

- Sentence level, all sessions, real tokenizers: everything the dataset hands to the models is the same as in the two-step route (5,466 rows), and row identities, position quantiles and labels equal V11. The same comparison at the other two grains was stopped before it finished.
- The notebook summary, run again on the finished task results with the new file names and the new paired list, gives the same 742 comparisons for both samples (largest difference 1e-16).
- Not checked locally: extraction with the real models and a full cross-validation. `mogon/submit.sh` does both and checks them against the runs behind the report; `runs/ACCEPTED` marks success.

**Checks passed locally:**

| Test | Content | Result |
|---|---|---|
| `tests/test_extraction.py` | WT equals its definition and telescopes (offset 0/1, with and without EOS); broken word boundaries are rejected; `prefix_lm` is aligned; labels are read from TTseg | 4/4 passed; the label test fails on the V08 code, as expected |
| `tests/test_notebook_prep.py` | Folds, paired/full sample sizes and number of source-sentence groups of the debug notebook on V09; plus a run of the full sample without a reference (the same configuration as full on Mogon) | Identical to `final_folds.tsv` and `sample_counts.tsv` of `lim_final`; without a reference the sample sizes are the same, also on a copy of V09 with blank lines inserted |
| `tests/test_notebook_scoring.py` | Row-level held-out scores of the debug notebook's `cross_validate` on the `lim_final` input (tgt_segment_TrtT, fold 1) | Largest difference from `lim_final`: 5e-12 |
| `tests/test_row_identity.py` | `test_index` is the row number in the grain TSV; the canonical source-sentence IDs recomputed by `compare_runs.py` match those of the notebook (both versions, four side/level combinations) | 0 mismatches |
| CV smoke test (`run_notebook.py`) | 4 tasks each for the buggy version (authors' features) and the debug version (V09, paired): all, surp, lpair, lpair_surp, all for fold 0 of src_token_TrtS | All exited normally; the debug version has 4 language pairs |
| `tests/test_compare_smoke.py` | Runs `compare_runs.Run` on the results of the smoke tasks above: 5 scopes with 19 comparisons each; row identity, language pairs, convergence flags, source-sentence group test | Passed |

**Correction of 2026-12-08:** In the first round on Mogon, all 480 tasks of DEBUG/full and DEBUG-EOS/full failed in cell 7 with `Length of values (105520) does not match length of index (105517)`. The cause: without a reference, `lim_in_reference` counted rows as "physical lines in the file − 1", but the V10 TSV files contain blank lines (the extraction writes a `\n` for sessions without output rows), and pandas, which `get_data` uses, skips blank lines. The rows are now counted with the same `pd.read_csv` as in `get_data`. The data themselves were fine: the gate had already compared the row identities of V10 and V09 row by row with pandas. The paired configurations, which have a reference, do not run this line. V09 has no blank lines, so the XCHECK-V09 results are not affected.

Note on the smoke tests: wordfreq is not installed locally, so the tests use a stub function instead.

- A constant frequency makes `src_freq` collinear with the intercept, and the mixed model degenerates: the intercept is about −8.6e10 and the gain about −27.
- With a stub whose frequency varies, all models converge, llh ≈ −1.35, and the gains lie between 0.00 and 0.006.
- The numbers from the smoke tests are therefore not results. The real frequencies come from wordfreq 3.1.1 on Mogon, as in `lim_final`.

**Can only be done on Mogon:**

- GPU extraction (all sessions for V10 in the 12-07 version; only the zh/ja sessions in this version, which gives V11);
- the CV tasks, 240 per configuration (7 configurations in the 12-07 version, 2 in this version);
- summary and comparison.
