# Mogon runbook

<p align="right"><kbd><b>English</b></kbd> <a href="RUNBOOK.zh.md"><kbd>中文</kbd></a></p>

`mogon/submit.sh` runs the whole debug pipeline: extraction of all sessions, cross-validation of DEBUG/paired and DEBUG/full, summary, and an acceptance check against the runs behind the report (2026-12-10). Outputs are not in this repository. Sections 4–6 describe the diagnostics, which are finished.

## 0. Prerequisites on Mogon

| Directory in `lim_ablation_runs/` | Used for | If it is elsewhere |
|---|---|---|
| `lim_debug_patched_20261209/runs` | `V11`, `DEBUG_paired` and `DEBUG_full`: reference of the acceptance checks | `LIM_DONE_RUNS=<path>` |
| `lim_debug_patched_20261207` | `runs/V10`, `runs/AUTHOR_paired`, `runs/DEBUG_{paired,full}`: comparison with AUTHOR and V10 | `LIM_PREV=<path>` |

Both are only read. The package goes into a new directory, so nothing of the finished runs is overwritten.

## 1. Upload and environment

On the local computer, in the repository:

```bash
git archive --format=tar.gz --prefix=lim_debug_pipeline/ -o ../lim_debug_pipeline.tar.gz HEAD
scp ../lim_debug_pipeline.tar.gz LOGIN_NODE:$LIM_ROOT/
```

On the login node (the environment of the finished runs is reused):

```bash
cd $LIM_ROOT
tar xzf lim_debug_pipeline.tar.gz && cd lim_debug_pipeline
cp ../lim_debug_patched_20261209/mogon/deps.env mogon/deps.env
```

(Run `mogon/setup_env.sh` only if that environment is not available.)

## 2. Submitting

```bash
bash mogon/submit.sh        # 24 CV jobs with 20 tasks each; PACKED_JOBS=12 makes fewer, longer jobs
```

| Job | Partition | Content | Depends on |
|---|---|---|---|
| `lim_extract` 0–2 | a40 GPU | `src_debug/nmt_attention.py`, three grains, written to `attention-norm_debug/` | — |
| `lim_gate` | ki-smallcpu | `check_extraction.py` against the finished V11; `make_paired_reference.py` | extract |
| `lim_cv` | ki-smallcpu | DEBUG/paired and DEBUG/full, 480 tasks | gate |
| `lim_summary` | ki-smallcpu | Once per configuration | cv |
| `lim_compare` | ki-smallcpu | Comparison with AUTHOR/paired and V10; `check_results.py` against the finished runs | summary |

`submit.sh` can be run repeatedly: finished steps and tasks are skipped, and jobs still in the queue are not submitted again. If it prints `NOT SUBMITTED` (`Resource temporarily unavailable`: the cluster is close to `MaxJobCount`), run it again later.

**The gate** requires the same rows in the same order, the same labels, and all model features equal up to rtol 1e-5. It also reports whether the files are byte-identical, as they were for V10 against V09. If the gate fails, the CV jobs do not start.

**Accepted** means that `runs/ACCEPTED` exists: features and all 742 comparisons of both samples equal those behind the report.

**Membership of the paired sample:** the sample is matched with the published TSV on ten identity columns, among them `tgt_token_ids`. E11 changes this column in rows with a zh/ja target, so these rows are matched on the other nine columns. (The first DEBUG/paired run of 2026-12-10, job 937494, did not do this: it lost almost all zh/ja rows and had only 636 comparisons. That result is void.)

## 3. Results

| Path | Content |
|---|---|
| `attention-norm_debug/check.json` | Report of the gate |
| `runs/ACCEPTED` | Written after all acceptance checks have passed |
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
