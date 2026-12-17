# Mogon runbook (2026-12-09 version: E11 + pooled N3 criterion)

<p align="right"><kbd><b>English</b></kbd> <a href="RUNBOOK.zh.md"><kbd>中文</kbd></a></p>

Run outputs (`runs/`) and the scripts in `local/` are not in this repository.

This package adds only two corrections to `lim_debug_patched_20261207` and reruns only what they affect:

| Correction | Content | What is rerun |
|---|---|---|
| E11 | zh/ja target side: in the word-by-word NLLB encoding, words after the first get no `▁`; mGPT gets no added spaces; WT for zh/ja does not shift word boundaries (WT = raw subword sum) | Only the zh/ja sessions are re-extracted (about 31% of the rows) and spliced back into V10, which gives V11 |
| N3 | Language pairs are screened with a pooled criterion (more than 1000 test rows over the ten folds, more than 500 training rows in every fold). All pairs that pass are analysed: da-en, en-da, en-de, en-es, en-hi, en-zh. 742 comparisons (7 scopes × 106) | The CV of the two configurations DEBUG/paired and DEBUG/full |

Not rerun: AUTHOR/paired (the buggy notebook is unchanged, its hash is still `e6d8e5d9…`), XCHECK-V09 and DEBUG-EOS. In the previous round, the EOS path did not change the classification of any comparison; with E11, the EOS columns for zh/ja also equal the raw sum. To run EOS again, add the line `"DEBUG-EOS/paired|debug|$V11|paired|1"` to `CONFIGS` in `mogon/common.sh`.

## 0. Prerequisites

The package of the previous round is on Mogon and contains:

- `runs/V10/` (`GATE_PASSED`, `SHA256SUMS`)
- `runs/AUTHOR_paired`, `runs/DEBUG_paired`, `runs/DEBUG_full` (each with `SUMMARY_DONE`)

The default location is `lim_ablation_runs/lim_debug_patched_20261207`. If it is elsewhere, add `LIM_PREV=<path>` when submitting. V10 is only read, never written, and every job checks its hashes first.

## 1. Upload and environment (login node)

The environment of the previous round is used as it is; no packages are reinstalled. The GPU jobs use the same venv (`VENV` in `common.sh`), and the CPU jobs use the previous round's `deps.env` (absolute paths: the previous round's `python-deps` plus the dependency directory of lim_final).

```bash
cd $LIM_ROOT/lim_debug_patched_20261209
cp ../lim_debug_patched_20261207/mogon/deps.env mogon/deps.env
```

(Run `mogon/setup_env.sh` only if the environment of the previous round is not available.)

## 2. Submitting

```bash
bash mogon/submit.sh        # MAX_PARALLEL=100 is the default
```

| Job | Partition | Content | Depends on |
|---|---|---|---|
| `lim_extract` 0–2 | a40 GPU | `src_debug/nmt_attention.py --only_tgt_langs zh ja`, three grains, written to `runs/V11_zhja/` | — |
| `lim_gate` | ki-smallcpu | `splice_extraction.py`: puts the zh/ja rows into V10 by position, which gives `runs/V11/`; `check_extraction.py`: the gate, V11 against V10 | extract |
| `lim_cv` | ki-smallcpu | DEBUG/paired and DEBUG/full, 480 tasks | gate |
| `lim_summary` | ki-smallcpu | Once per configuration | cv |
| `lim_compare` | ki-smallcpu | Comparison with AUTHOR/paired and DEBUG-V10/{paired,full} | summary |

`submit.sh` can be run repeatedly; finished steps are skipped.

**If you get `Resource temporarily unavailable`:** the total number of jobs on the cluster is close to `MaxJobCount` (2026-12-10: limit 10000, 9929 in use), and an array of 480 tasks does not fit. Once the gate has passed, use this instead:

```bash
bash mogon/submit_packed.sh   # by default 24 CV jobs, each running 20 tasks in sequence; PACKED_JOBS=12 reduces the number further
```

`cv_packed.sbatch` calls `cv.sbatch` unchanged for every task, so the computation is the same. The script can be run repeatedly: finished tasks are skipped, and jobs still in the queue are not submitted again.

**The gate (`runs/V11/regression_gate.json`) requires:**

- The identity and order of all rows are the same as in V10. `tgt_token_ids` may change only in zh/ja rows (it holds subword positions).
- All behavioural labels and posq are identical.
- All numeric columns of the other languages are unchanged.
- The source-side columns of zh/ja rows are unchanged: encoder attention and mGPT source surprisal.
- In zh/ja rows, WT = raw sum: `xent = xent_raw`, `tgt_surp = tgt_surp_eos = tgt_surp_raw`, `xmi = xmi_eos = xmi_raw`. Both sides are the same sum, but computed along two GPU float32 paths (CrossEntropyLoss versus logsumexp − gather). In the first submission (job 934840) the largest difference was 5.8e-6, and the gate failed with the original tolerance of 1e-6. The tolerance is now atol 1e-5, and the largest difference of each group is written to `regression_gate.json` (`*_max_abs_diff_zhja`).
- The target side of zh/ja has no more missing values than in V10.

The gate report also gives the number of NLLB subwords per row for zh/ja, and the means and correlations of each target-side column between V10 and V11.

**Membership of the paired sample (corrected 2026-12-10):** the paired sample is matched with the published TSV on 10 identity columns, among them `tgt_token_ids`. E11 changes this column in zh/ja rows, so the first DEBUG/paired run (job 937494) lost almost all zh/ja rows, en-zh did not pass the screening, and only 636 comparisons were left. That result is void. `make_paired_reference.py` now decides membership by the V10 identity and then writes the list with the V11 identity to `runs/V11_paired_reference/`, which serves as `--reference` for DEBUG/paired. The notebook is unchanged. DEBUG/full uses no reference and is not affected. Local test with the V10 features and simulated E11 position changes: 636 comparisons before the correction, 742 after it, and the sample is row for row the same as the paired sample of V10.

## 3. Results

| Path | Content |
|---|---|
| `runs/V11/regression_gate.json`, `runs/V11/splice_report.json` | Gate and splice reports |
| `runs/DEBUG_{paired,full}/comparisons.tsv` | The 742 comparisons computed by the notebook itself |
| `runs/DEBUG_{paired,full}/logs/summary_status.json` | Status of the figure cells; the output of cell 40 contains the number of test rows per fold for each language pair |
| `runs/comparison/counts.tsv` | Number of comparisons, eligible comparisons and significant comparisons per configuration |
| `runs/comparison/versus_DEBUG_{paired,full}_vs_DEBUG-V10_{paired,full}.tsv` | Item-by-item comparison with the previous DEBUG round (530 shared comparisons; the other 212 are the new ones for da-en and en-es) |
| `runs/comparison/like_for_like_vs_author.tsv`, `common_rows_vs_author.tsv` | Comparison with AUTHOR (limited to the authors' 530 comparisons) |

`compare_runs.py` matches the rows of the new runs by their V10 row identity (`--row-keys`). The `tgt_token_ids` of zh/ja rows changed in V11, but the position of the rows and the other identity columns did not; the gate has checked this.

**To be stated in the report:**

- The family of multiple comparisons grew from 530 to 742, which changes the BH threshold. When a shared comparison changes its significance, the cause can be the features or the larger family. `versus_*.tsv` gives the means and q values of both sides.
- da-en has no test rows in two folds, and these two folds contribute no scores for da-en. The test pools the ten folds by source-sentence group.
- Among the results by language pair, en-zh is affected most by E11 (the encoding changed for all its target-side features). ja enters only the all scope (en-ja in ENJA15 does not reach count_thresh).

## 4. ja/zh diagnostic (2026-12-10, optional, does not change the main results)

Purpose: to find out why the target-side effects in the pooled scope (all), mainly `xent` for TrtT, became weaker after E11. For zh/ja, E11 changes three things at once: the surprisal, the attention, and the length control `tgt_seg_len`, which is counted from `tgt_token_ids`. `xent` and `tgt_surp` are means over the subwords of a word, so removing the artificial `▁` also changes the mean itself.

```bash
bash mogon/submit_ja_check.sh   # 800 fitting tasks in 24 jobs, followed by 1 summary job
```

Five conditions (`make_ja_check_inputs.py`) × paired/full: `ja_only` (V10, only ja replaced), `zh_only` (V10, only zh replaced), `v10len` (V11, but with the V10 length control), and `v10_noja` and `v11_noja` (ja removed from both training and test). Only the pooled target-side models are refitted, with the same folds as the main runs. It writes only to `runs/ja_check/`; the results are in `runs/ja_check/ja_check_summary.tgz`.

The diagnostic is finished (jobs 937911 and 937912, 2026-12-10); the results are in `runs/ja_check/summary/`.

## 5. Surprisal sum check (2026-12-11, optional, does not change the main results)

Purpose: `xent` and `tgt_surp` are means over the subwords of a word. E11 reduces the number of subwords in zh/ja, so it changes both the divisor and the surprisal itself. This check replaces the two columns with the sum per word in all languages (removing the divisor) and looks at whether the drop from V10 to V11 is still there.

```bash
bash mogon/submit_sum_check.sh   # 720 fitting tasks in 24 jobs, followed by 1 summary job
```

- Prerequisite: `runs/ja_check/SUMMARY_DONE` exists. It writes only to `runs/sum_check/`; submitting again skips finished tasks.
- Three conditions (`make_sum_check_inputs.py`) × paired/full: `v10sum`, `v11sum`, `v11sum_v10len` (V11 sums, but with the V10 length control). The target-side models are refitted for the pooled scope and the 6 language pairs, with the same folds as the main runs.
- Differences between conditions are tested with `contrast_conditions.py`: the difference in gain on the same held-out rows, with a two-sided sign-flip test over source-sentence groups. This test was also added to the earlier ja/zh diagnostic.

**Primary test, fixed before the run** (2026-12-11): the contrast `sum_vs_mean_drop` = (v11sum − v10sum) − (V11 − V10), `xent` for log_TrtT, pooled scope, token/segment × paired/full, 4 tests in total, Holm correction (`p_holm_primary`). All other contrasts are exploratory.

| Result | Interpretation |
|---|---|
| The difference is positive with Holm p < .05, and `E11_sum` is close to 0 | The drop comes mainly from the divisor of the mean per subword |
| The difference is not significant, and `E11_sum` is still clearly negative | The drop comes from the surprisal itself, regardless of the averaging |
| Anything else | No conclusion; also look at `sum_vs_mean_V10` to confirm that the sum does not change the V10 effect |

**Result (jobs 939520 and 939521, finished 2026-12-11):** all four primary tests are positive (Holm p ≤ 0.030). But with sums there is no reliable effect even in V10, so the `sum_vs_mean_V10` check fails, and we cannot tell whether the drop comes from the divisor. For details see [Results_en.md](../reports/lim_debug_patched_results_20261211/report/Results_en.md).

The summary job also packs the files needed for the report into one archive: `runs/sum_check/report_inputs.tgz` (the results of the sum check, the V11 feature tables, and the row-level results of DEBUG/paired and DEBUG/full).

## 6. Divisor check (2026-12-11, optional, does not change the main results)

Purpose: the sum check in section 5 could not settle where the drop comes from. This check keeps the mean per subword, but switches only one of its two quantities from V10 to V11 at a time.

```bash
bash mogon/submit_divisor_check.sh   # 160 fitting tasks in 8 jobs, followed by 1 summary job
```

| | Divided by the V10 subword count | Divided by the V11 subword count |
|---|---|---|
| V10 sum | V10 (exists) | `div_only` (new run) |
| V11 sum | `num_only` (new run) | `v10len` (exists, section 4) |

- Prerequisite: `runs/ja_check/` is finished and has not been deleted (the features and row-level results of `v10len` are needed). It writes only to `runs/divisor_check/`; submitting again skips finished tasks.
- Both `xent` and `tgt_surp` are replaced in this way, which affects only zh/ja rows. The length control and all other columns are those of V10 in all four cells. Only the pooled target-side models are refitted, with the same folds as the main runs.
- Numerator effect `numerator`: the effect of switching to the V11 sums, averaged over the two divisors. Divisor effect `divisor`: the effect of switching to the V11 subword counts, averaged over the two sums. The two add up to `total` = `v10len` − V10.

**Primary tests, fixed before the run** (2026-12-11): `numerator` and `divisor`, `xent` for log_TrtT, pooled scope, segment level, paired/full, 4 tests in total, two-sided, Holm correction (`p_holm_primary`). Only the segment level is used, because the drop from V10 to V11 passes the BH correction only there (q = .002 and .007; at the word level q = .15 and .06). All other contrasts are exploratory.

Paired and full are each read according to this table:

| Result | Interpretation |
|---|---|
| `divisor` is significantly negative, `numerator` is not significant, and `numerator_minus_divisor` is positive with p < .05 | The drop comes mainly from the divisor |
| `numerator` is significantly negative, `divisor` is not significant, and `numerator_minus_divisor` is negative with p < .05 | The drop comes mainly from the change in the surprisal sums |
| Both are significantly negative | Both contribute |
| Anything else | No conclusion |

- If `interaction` has p < .05, the size of each effect depends on the other quantity. Then report `numerator_at_V10_pieces` and `divisor_at_V10_sum` as well, and do not state what share each one has.
- If paired and full lead to different readings, report them separately and draw no overall conclusion. Paired is a subset of full, so agreement between the two is not an independent replication.
- Switching the divisor also changes the overall level of zh/ja relative to the other languages (for example, the mean `xent` of zh at the segment level: V10 3.21, `num_only` 2.06, `div_only` 4.52, V11 2.91; corrected 2026-12-11: the word-level means 3.42, 2.26, 4.74 and 3.10 had been given here by mistake; the tests and criteria are not affected). The "divisor effect" here therefore includes this shift in level and cannot be attributed to differences within languages alone. For the contribution of each language, see `by_language.tsv`.
- `num_only` and `div_only` are mixed quantities for diagnosis only, not new surprisal measures.

Local test (2026-12-11): after the primary tests had been fixed, the two new conditions were tried on one fold with stand-in word frequencies (`wordfreq` is not installed locally), only to confirm that the pipeline runs. These numbers do not enter the results.

The results are in `runs/divisor_check/divisor_check_summary.tgz`: `contrasts.tsv` (tests), `conditions.tsv` (gain and slope in each of the four cells), `by_language.tsv` (contribution of each language), `divisor_by_language.tsv` (input means).

**Result (jobs 942588 and 942589, finished 2026-12-11):** at the segment level, `divisor` is significantly negative in both samples (Holm p = .006 and .0008), and `numerator` is significant in neither (Holm p = .89). But `numerator_minus_divisor` has p = .055 (paired) and .064 (full), which misses the criterion, so we draw no conclusion about which one dominates. In full, `interaction` has p = .0006; only the simple effects are reported, without stating shares. For details see [Results_en.md](../reports/lim_debug_patched_results_20261211/report/Results_en.md).

### Interrupted local run (2026-12-11)

The check was temporarily moved to the local machine and then stopped at the user's request. It was run on Mogon after all, following the plan above; the primary tests and criteria did not change. The local run had finished all ten folds of the paired segment TrtT models for V10, `num_only`, `div_only` and `v10len`, and 8 folds of V10 full. These results for the new conditions were not looked at and do not enter the final results. They are in `runs/divisor_check_local/` (scripts in `local/`); the frequencies of 89 Japanese words there are approximations.
