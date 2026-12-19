# Mogon runbook

<p align="right"><kbd><b>English</b></kbd> <a href="RUNBOOK.zh.md"><kbd>中文</kbd></a></p>

`mogon/submit.sh` runs the whole debug pipeline: extraction of all sessions, cross-validation of DEBUG/paired and DEBUG/full, summary, and an acceptance check against the runs behind the report. Outputs are not in this repository. Section 4 covers the diagnostics.

These scripts record how the runs behind the report were made and checked on Mogon. Besides the variables below, they rely on inputs and runs that are not in this repository: the frozen inputs of the earlier runs (`$LIM_ROOT/first_batch_20261128_232542`) and the model check of the V08 run (`$LIM_ROOT/b3_v08_wnb2bu2g/code/workflow.py`, called by `extract.sbatch`; both set in `common.sh`), the Python packages of the `lim_final` run (`LIM_FINAL_DEPS`, `setup_env.sh`), and the finished runs in the table below. They do not run elsewhere as they are. For an independent replication, use the commands in the [README](../README.md).

Two labels appear in paths and scripts: **V11** are the debug features, **V10** the control condition, the same features without E11.

## 0. Prerequisites on Mogon

Set these in the shell that submits the jobs (for example in `~/.bashrc`); `sbatch` passes them on:

```bash
export LIM_ROOT=...        # directory with the frozen inputs and the finished runs (lim_ablation_runs)
export LIM_MODELS=...      # directory with the model folders facebook--nllb-200-distilled-600M and ai-forever--mGPT-40897bd
export LIM_VENV=...        # Python virtual environment with torch and transformers
export SBATCH_ACCOUNT=...  # Slurm account of the project
```

The partitions (`a40`, `ki-smallcpu`) are those of Mogon and are set in the job headers.

| Directory in `$LIM_ROOT` | Used for | If it is elsewhere |
|---|---|---|
| `lim_debug_patched_20261209/runs` | `V11`, `DEBUG_paired` and `DEBUG_full`: reference of the acceptance checks | `LIM_DONE_RUNS=<path>` |
| `lim_debug_patched_20261207` | `runs/V10`, `runs/AUTHOR_paired`, `runs/DEBUG_{paired,full}`: comparison with AUTHOR and V10 | `LIM_PREV=<path>` |

Both are only read. The package goes into a new directory, so nothing of the finished runs is overwritten.

## 1. Upload and environment

On the local computer, in the repository:

```bash
git archive --format=tar.gz --prefix=lim_debug_pipeline/ -o ../lim_debug_pipeline.tar.gz HEAD
scp ../lim_debug_pipeline.tar.gz LOGIN_NODE:LIM_ROOT/   # LIM_ROOT: the directory of section 0
```

On the login node (the environment of the finished runs is reused):

```bash
cd "$LIM_ROOT"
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
| `lim_gate` | ki-smallcpu | `checks/check_extraction.py` against the finished V11; `src_debug/make_paired_reference.py` | extract |
| `lim_cv` | ki-smallcpu | DEBUG/paired and DEBUG/full, 480 tasks | gate |
| `lim_summary` | ki-smallcpu | Once per configuration | cv |
| `lim_compare` | ki-smallcpu | Comparison with AUTHOR/paired and the control (V10); `checks/check_results.py` against the finished runs | summary |

`submit.sh` can be run repeatedly: finished steps and tasks are skipped, and jobs still in the queue are not submitted again. If it prints `NOT SUBMITTED` (`Resource temporarily unavailable`: the cluster is close to `MaxJobCount`), run it again later.

**The gate** requires the same rows in the same order, the same labels, and all model features equal up to rtol 1e-5. It also reports whether the files are byte-identical. If the gate fails, the CV jobs do not start.

**Accepted** means that `runs/ACCEPTED` exists: features and all 742 comparisons of both samples equal those behind the report.

**Membership of the paired sample:** the sample is matched with the published TSV on ten identity columns, among them `tgt_token_ids`. E11 changes this column in rows with a zh/ja target, so these rows are matched on the other nine columns.

## 3. Results

| Path | Content |
|---|---|
| `attention-norm_debug/check.json` | Report of the gate |
| `runs/ACCEPTED` | Written after all acceptance checks have passed |
| `runs/DEBUG_{paired,full}/comparisons.tsv` | The 742 comparisons computed by the notebook itself |
| `runs/DEBUG_{paired,full}/logs/summary_status.json` | Status of the figure cells; the output of cell 40 contains the number of test rows per fold for each language pair |
| `runs/comparison/counts.tsv` | Number of comparisons, eligible comparisons and significant comparisons per configuration |
| `runs/comparison/versus_DEBUG_{paired,full}_vs_DEBUG-V10_{paired,full}.tsv` | Item-by-item comparison with the runs without E11 (530 shared comparisons; those runs did not analyse da-en and en-es separately) |
| `runs/comparison/like_for_like_vs_author.tsv`, `common_rows_vs_author.tsv` | Comparison with AUTHOR (limited to the authors' 530 comparisons) |

`checks/compare_runs.py` matches rows across runs by their V10 identity (`--row-keys`), because E11 changes the `tgt_token_ids` of zh/ja rows. The position of the rows and the other identity columns are the same.

**To be stated in the report:**

- AUTHOR has 530 comparisons and DEBUG 742, so their BH thresholds differ. When a shared comparison changes its significance, the cause can be the features or the larger family.
- da-en has no test rows in two folds, and these two folds contribute no scores for da-en. The test pools the ten folds by source-sentence group.
- Among the results by language pair, en-zh is affected most by E11 (the encoding changed for all its target-side features). ja enters only the all scope (en-ja in ENJA15 does not reach count_thresh).

## 4. Diagnostics

Three finished diagnostics ask why the pooled target-side effects, mainly `xent` for TrtT, are weaker with E11 than without it. They do not change the main results.

| Diagnostic | Question | Command |
|---|---|---|
| ja/zh | Which language, and the features or the length control? | `bash mogon/submit_ja_check.sh` |
| Sum | Does the drop remain when surprisal is summed per word instead of averaged over subwords? | `bash mogon/submit_sum_check.sh` (after ja/zh) |
| Divisor | Does the drop come from the surprisal sum or from the number of subwords it is divided by? | `bash mogon/submit_divisor_check.sh` (after ja/zh) |

Each writes only to its own directory in `runs/` (`ja_check`, `sum_check`, `divisor_check`), and submitting again skips finished tasks. Methods, primary tests and results are in the [report](../reports/lim_debug_patched_results_20261211/report/Results_en.md). The full protocols, with the criteria fixed before the runs, are in this file at commit `99b7e57`.
