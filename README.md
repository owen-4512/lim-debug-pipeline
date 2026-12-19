# Lim et al. (TACL 2024): the debugged main pipeline

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

A replication of Lim, Vylomova, Kemp & Cohn (2024), *Predicting Human Translation Difficulty with Neural Machine Translation* (authors' code and data: [github.com/ZhengWeiLim/pred-trans-difficulty-NMT](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)).
It applies minimal patches to the authors' code: E1–E11 for feature extraction and N0–N11 for the analysis notebook. [PATCHES.md](PATCHES.md) describes each patch and the reason for it.

## The pipeline

The files are named after the authors' files, with `debug` added:

| Authors | Here | Content |
|---|---|---|
| `src/` | `src_debug/` | Feature extraction (E1–E11), same file names |
| `attention-norm/` | `attention-norm_debug/` | Extracted features, written by the first step; not in this repository |
| `result-analysis.ipynb` | `src_debug/result-analysis_debug.ipynb` | Analysis (N0–N11), run by `src_debug/run_notebook.py` |

Everything the pipeline needs is in `src_debug/`. The other folders hold checks, diagnostics, tools and tests.

1. Extract the features, once for each of `token segment`, `segment token` and `sentence sentence`. The command is the authors', with local model folders and without `--max`, which never had an effect:

   ```bash
   mkdir -p attention-norm_debug
   python src_debug/nmt_attention.py --session_file author/data/translog.json --source_table_dir TABLES \
       --nllb-model NLLB_DIR --mgpt-model MGPT_DIR --translation_only --normalize --bsz 4 \
       --src_level token --tgt_level segment --outputf attention-norm_debug/nllb-features-token-segment.tsv
   ```

2. Run the analysis, 240 tasks and one summary (word frequencies need `wordfreq`, see [Environment](#environment)):

   ```bash
   for t in $(seq 0 239); do python src_debug/run_notebook.py --mode cv --task $t --out runs/DEBUG_full; done
   python src_debug/run_notebook.py --mode summary --tables TABLES --out runs/DEBUG_full
   ```

   For the paired sample (only rows that the authors also published), first run `python src_debug/make_paired_reference.py attention-norm_debug author/reference runs/paired_reference`. Then add `--sample paired --reference runs/paired_reference` to both commands and use another `--out`.

3. The authors' version for comparison (AUTHOR in the report): the same runner with the notebook that has only the execution patches (N0, N11), on the features the authors published:

   ```bash
   B="--notebook notebooks/result-analysis.buggy.ipynb --features author/reference --out runs/AUTHOR_paired"
   for t in $(seq 0 239); do python src_debug/run_notebook.py $B --mode cv --task $t; done
   python src_debug/run_notebook.py $B --mode summary --tables TABLES
   ```

   The report calls it AUTHOR/paired, because it has only the rows the authors published. The AUTHOR run behind the report was made with the package of 2026-12-07: same notebook (identical bytes), same runner.

On Mogon, `bash mogon/submit.sh` does steps 1 and 2 and checks the result ([runbook](mogon/RUNBOOK.md)). The commands above and below do not need Mogon or Slurm.

## Environment

Versions used for the runs behind the report (analysis: `run_manifest.json` of each run; extraction: the job logs on Mogon):

| Step | Versions |
|---|---|
| Extraction | Python 3.12.3, PyTorch 2.12.1 (CUDA 13.0), transformers 5.12.1, tokenizers 0.22.2; one NVIDIA A40 GPU |
| Analysis | Python 3.12.3, numpy 2.3.5, pandas 2.3.3, scipy 1.18.0, statsmodels 0.14.6, scikit-learn 1.9.0, wordfreq 3.1.1; for the figures matplotlib 3.11.0 and seaborn 0.13.2 |

```bash
pip install torch==2.12.1 transformers==5.12.1 tokenizers==0.22.2   # torch: the CUDA build for your GPU
pip install numpy==2.3.5 pandas==2.3.3 scipy==1.18.0 statsmodels==0.14.6 scikit-learn==1.9.0 \
    "wordfreq[cjk]==3.1.1" matplotlib==3.11.0 seaborn==0.13.2
```

- Models: [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M), revision `f8d333a`, and [`ai-forever/mGPT`](https://huggingface.co/ai-forever/mGPT) (formerly `sberbank-ai/mGPT`), revision `40897bd`. Download them into local folders (`NLLB_DIR`, `MGPT_DIR` above): the script loads them with `local_files_only`.
- The extraction also needs the CRITT tables (`TABLES`, see [Not in this repository](#not-in-this-repository)); the analysis needs them only for the part-of-speech figures of the summary.
- The notebook needs pandas 2.x; `src_debug/run_notebook.py` refuses pandas 3. The Japanese word frequencies need the CJK extras of wordfreq (`wordfreq[cjk]`, with MeCab).
- With these versions, the same GPU type and `--bsz 4`, the acceptance run on Mogon reproduced the features byte for byte. Other versions or hardware can change their last digits.

## Diagnostics

The report's three diagnostics (ja/zh, sum check, divisor check; methods and results in the [report](reports/lim_debug_patched_results_20261211/report/Results_en.md)) compare the main runs above (`runs/DEBUG_full`, `runs/DEBUG_paired`) with the same pipeline without E11 (V10). They refit only the target-side cases, always with `--sample paired`: the sample (paired or full) is fixed by the row list in `--reference`.

1. V10: the code without E11, its features (step 1 with this code) and its two main runs. Its paired sample is matched directly against the published TSVs:

   ```bash
   mkdir -p v10 && cp -r src_debug v10/ && (cd v10 && patch -R -p1 < ../patches/extraction_v10_to_v11_E11.diff)
   # step 1 with v10/src_debug/nmt_attention.py and --outputf attention-norm_v10/nllb-features-GRAIN.tsv
   for t in $(seq 0 239); do
       python src_debug/run_notebook.py --mode cv --task $t --features attention-norm_v10 --out runs/V10_full
       python src_debug/run_notebook.py --mode cv --task $t --features attention-norm_v10 --sample paired --reference author/reference --out runs/V10_paired
   done
   ```

   The V10 runs behind the report were made with the notebook of the previous package (2026-12-07). It differs from `src_debug/result-analysis_debug.ipynb` only in the rule that selects the language pairs (N3); the pooled models are the same.

2. Shared settings and the refit loop (`refit DIR "CONDITIONS" "TASKS"`):

   ```bash
   T=author/data/translog.json V10=attention-norm_v10 V11=attention-norm_debug
   JA=runs/ja_check SUM=runs/sum_check DIV=runs/divisor_check
   refit() {
       for c in $2; do for s in paired full; do for t in $3; do
           python src_debug/run_notebook.py --mode cv --task $t --features $1/features/$c \
               --sample paired --reference $1/reference/${c}_$s --out $1/runs/${c}_$s
       done; done; done
   }
   main_runs() { for s in paired full; do echo --run V10/$s=runs/V10_$s:$V10 --run V11/$s=runs/DEBUG_$s:$V11; done; }
   ```

   Task numbers are those of `src_debug/run_notebook.py`: result set × 60 + case × 10 + fold, with result sets 0 all, 1 surp, 2 lpair; cases 2–5 are the target side.

3. ja/zh diagnostic (800 refits):

   ```bash
   python diagnostics/make_ja_check_inputs.py $V10 $V11 author/reference $JA
   refit $JA "ja_only zh_only v10len v10_noja v11_noja" "$(seq 20 59) $(seq 80 119)"
   python diagnostics/split_by_language.py --translog $T --side tgt --out $JA/summary $(main_runs) \
       $(for s in paired full; do for c in ja_only zh_only v10len v10_noja v11_noja; do echo --run $c/$s=$JA/runs/${c}_$s:$JA/features/$c; done; done)
   ```

4. Sum check (720 refits; needs the ja/zh runs):

   ```bash
   python diagnostics/make_sum_check_inputs.py $V10 $V11 author/reference $SUM
   refit $SUM "v10sum v11sum v11sum_v10len" "$(seq 20 59) $(seq 80 119) $(seq 140 179)"
   split=$(for s in paired full; do for c in v10sum v11sum v11sum_v10len; do echo --run $c/$s=$SUM/runs/${c}_$s:$SUM/features/$c; done; done)
   python diagnostics/split_by_language.py --translog $T --side tgt --out $SUM/summary $split
   python diagnostics/contrast_conditions.py --translog $T --out $SUM/summary/contrasts.tsv $(main_runs) \
       $(for s in paired full; do for c in zh_only ja_only v10len; do echo --run $c/$s=$JA/runs/${c}_$s:$JA/features/$c; done; done) $split
   ```

5. Divisor check (160 refits; needs the ja/zh run `v10len`):

   ```bash
   python diagnostics/make_divisor_check_inputs.py $V10 $V11 author/reference $DIV
   refit $DIV "num_only div_only" "$(seq 20 59)"
   python diagnostics/contrast_divisor.py --translog $T --out $DIV/summary \
       $(for s in paired full; do echo --run V10/$s=runs/V10_$s:$V10 --run v10len/$s=$JA/runs/v10len_$s:$JA/features/v10len
         for c in num_only div_only; do echo --run $c/$s=$DIV/runs/${c}_$s:$DIV/features/$c; done; done)
   ```

## Contents

| Path | Content |
|---|---|
| `src_debug/` | The pipeline: the extraction code (`nmt_attention.py` and the authors' other modules), the analysis notebook `result-analysis_debug.ipynb`, `run_notebook.py` (runs the notebook task by task) and `make_paired_reference.py` (rows of the paired sample) |
| `notebooks/result-analysis.buggy.ipynb` | Comparison version (AUTHOR): the authors' analysis with execution patches only (step 3 above) |
| `checks/` | Acceptance checks of features and results against those behind the report (`check_extraction.py`, `check_results.py`), comparison of runs (`compare_runs.py`), independent check of the word surprisal (`check_wt_independent.py`) |
| `diagnostics/` | The diagnostics after the main runs: ja/zh diagnostic, sum check, divisor check (see [Diagnostics](#diagnostics)) |
| `tools/build_notebooks.py` | Generates both notebooks and their diffs from the authors' notebook |
| `author/` | The authors' code and published data, from [their repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT): `data/translog.json` and the feature tables in `reference/` (`attention-norm/` in their repository); their code is under the MIT license, the data are not (see [License](#license)). Hashes in `author/DATA_SHA256SUMS` |
| `patches/` | Diffs against the original code |
| `mogon/` | Slurm jobs for the cluster of the University of Mainz and the [runbook](mogon/RUNBOOK.md). Not needed to replicate: they record how the runs behind the report were made (parameters, inputs, hash checks) |
| `tests/` | Tests |
| `reports/lim_debug_patched_results_20261211/` | [Results report](reports/lim_debug_patched_results_20261211/README.md) in English and Chinese, with figures and tables |

## Not in this repository

- `attention-norm_debug/` and `runs/`: features, cross-validation results and figures. They are kept locally and on Mogon.
- The snapshot of CRITT tables (TPR-DB, about 290 MB), which is needed for the extraction and for part-of-speech matching. It was provided to us by the first author, Zheng Wei Lim. As it is not in any public repository, the authors' included, it is not distributed here.
- Report files with rows of single CRITT sessions (listed in the report's README).

## Changing the code

1. Edit `src_debug/` directly, then run `python tests/test_patches.py --write`, which updates the diff against the authors' code. The two notebooks are generated: edit `tools/build_notebooks.py` and run it again.
2. The Mogon jobs check `mogon/CODE_SHA256SUMS` before they run. After changing a file on that list, update the list, or the jobs will refuse to run (the diagnostics have their own lists, `mogon/{JA,SUM,DIVISOR}_CHECK_SHA256SUMS`, updated in the same way):

   ```bash
   sha256sum $(sed 's/^[0-9a-f]* [ *]//' mogon/CODE_SHA256SUMS) > /tmp/sums && mv /tmp/sums mogon/CODE_SHA256SUMS
   ```

3. Commit and push:

   ```bash
   git status                      # check that no features, results or tables are listed
   git add PATHS_YOU_CHANGED
   git diff --cached --stat
   git commit -m "Describe the change"
   git push
   ```

`.gitattributes` turns off line-ending conversion, because the hashes are computed on the raw bytes.

The README, the patch notes and the runbook exist in English (`X.md`) and Chinese (`X.zh.md`). When you change one version, update the other as well.

## Citation

To cite this repository, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button). Please cite the original paper as well: Lim, Z. W., Vylomova, E., Kemp, C., & Cohn, T. (2024). Predicting Human Translation Difficulty with Neural Machine Translation. *Transactions of the Association for Computational Linguistics*, 12, 1479–1496. https://doi.org/10.1162/tacl_a_00714

## Contact

Questions, corrections or problems with running the code: open an issue, or write to Yuxin Chen, ychen06@uni-mainz.de.

## License

The code is under the MIT license, see [LICENSE](LICENSE). The authors' code in `author/`, from which `src_debug/` and the notebooks are derived, keeps its own MIT license (`author/author_src/LICENSE`).

The MIT license does not cover the data. `author/data/` and `author/reference/` are copied unchanged from the authors' repository and derive from the CRITT Translation Process Research Database (TPR-DB), which CRITT releases under a Creative Commons non-commercial license: its [main page](https://sites.google.com/site/centretranslationinnovation/tpr-db) names CC BY-NC 4.0, its [license page](https://sites.google.com/site/centretranslationinnovation/tpr-db/license) CC BY-NC-SA 4.0. Use the data on those terms, name the CRITT TPR-DB as their source, and cite Lim et al. (2024).
