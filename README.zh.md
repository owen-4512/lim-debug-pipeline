# Lim et al. (TACL 2024)：debug 后的主流水线

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

对 Lim, Vylomova, Kemp & Cohn (2024), *Predicting Human Translation Difficulty with Neural Machine Translation* 的复现（作者的代码和数据：[github.com/ZhengWeiLim/pred-trans-difficulty-NMT](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)）。
在作者原代码上打最小补丁：特征提取 E1–E11，分析 notebook N0–N11。每项补丁的内容和理由见 [PATCHES.zh.md](PATCHES.zh.md)。

## 流水线

文件按作者的文件命名，加上 `debug`：

| 作者 | 本仓库 | 内容 |
|---|---|---|
| `src/` | `src_debug/` | 特征提取（E1–E11），文件名相同 |
| `attention-norm/` | `attention-norm_debug/` | 提取出的特征，由第一步写出；不在本仓库中 |
| `result-analysis.ipynb` | `src_debug/result-analysis_debug.ipynb` | 分析（N0–N11），由 `src_debug/run_notebook.py` 运行 |

流水线需要的一切都在 `src_debug/` 里。其他文件夹放的是核对、诊断、工具和测试。

1. 提取特征，对 `token segment`、`segment token`、`sentence sentence` 各运行一次。命令与作者的相同，只是使用本地模型目录，并去掉从未起作用的 `--max`：

   ```bash
   mkdir -p attention-norm_debug
   python src_debug/nmt_attention.py --session_file author/data/translog.json --source_table_dir TABLES \
       --nllb-model NLLB_DIR --mgpt-model MGPT_DIR --translation_only --normalize --bsz 4 \
       --src_level token --tgt_level segment --outputf attention-norm_debug/nllb-features-token-segment.tsv
   ```

2. 运行分析：240 个任务，再汇总一次（词频需要 `wordfreq`，见[运行环境](#运行环境)）：

   ```bash
   for t in $(seq 0 239); do python src_debug/run_notebook.py --mode cv --task $t --out runs/DEBUG_full; done
   python src_debug/run_notebook.py --mode summary --tables TABLES --out runs/DEBUG_full
   ```

   paired 样本（只含作者也发表了的行）：先运行 `python src_debug/make_paired_reference.py attention-norm_debug author/reference runs/paired_reference`，再给两条命令都加上 `--sample paired --reference runs/paired_reference`，并换一个 `--out`。

3. 作者版本，作对照（报告中的 AUTHOR）：同一个运行脚本，换用只含执行补丁（N0、N11）的 notebook，用作者发表的特征：

   ```bash
   B="--notebook notebooks/result-analysis.buggy.ipynb --features author/reference --out runs/AUTHOR_paired"
   for t in $(seq 0 239); do python src_debug/run_notebook.py $B --mode cv --task $t; done
   python src_debug/run_notebook.py $B --mode summary --tables TABLES
   ```

   报告称之为 AUTHOR/paired，因为它只含作者发表了的行。报告背后的 AUTHOR 运行用的是 2026-12-07 的包：notebook 相同（字节一致），运行脚本相同。

在 Mogon 上，`bash mogon/submit.sh` 会完成第 1、2 步并核对结果（[运行手册](mogon/RUNBOOK.zh.md)）。上面和下面的命令都不需要 Mogon 或 Slurm。

## 运行环境

报告背后的运行所用的版本（分析：各次运行的 `run_manifest.json`；提取：Mogon 上的作业日志）：

| 步骤 | 版本 |
|---|---|
| 提取 | Python 3.12.3、PyTorch 2.12.1（CUDA 13.0）、transformers 5.12.1、tokenizers 0.22.2；一块 NVIDIA A40 GPU |
| 分析 | Python 3.12.3、numpy 2.3.5、pandas 2.3.3、scipy 1.18.0、statsmodels 0.14.6、scikit-learn 1.9.0、wordfreq 3.1.1；作图另需 matplotlib 3.11.0 和 seaborn 0.13.2 |

```bash
pip install torch==2.12.1 transformers==5.12.1 tokenizers==0.22.2   # torch：选与 GPU 相符的 CUDA 版本
pip install numpy==2.3.5 pandas==2.3.3 scipy==1.18.0 statsmodels==0.14.6 scikit-learn==1.9.0 \
    "wordfreq[cjk]==3.1.1" matplotlib==3.11.0 seaborn==0.13.2
```

- 模型：[`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M)，revision `f8d333a`；[`ai-forever/mGPT`](https://huggingface.co/ai-forever/mGPT)（原名 `sberbank-ai/mGPT`），revision `40897bd`。下载到本地目录（即上面的 `NLLB_DIR`、`MGPT_DIR`）：脚本以 `local_files_only` 加载。
- 提取还需要 CRITT 表（`TABLES`，见[不在仓库里的内容](#不在仓库里的内容)）；分析只在汇总的词性图中用到它们。
- notebook 需要 pandas 2.x；`src_debug/run_notebook.py` 拒绝在 pandas 3 下运行。日语词频需要 wordfreq 的 CJK 扩展（`wordfreq[cjk]`，含 MeCab）。
- 在这些版本、同型号 GPU 和 `--bsz 4` 下，Mogon 上的验收运行逐字节复现了特征。换用其他版本或硬件，特征的末几位可能不同。

## 诊断

报告中的三项诊断（ja/zh 诊断、总和检验、除数检验；方法和结果见[报告](reports/lim_debug_patched_results_20261211/report/Results_zh.md)）把上面的主运行（`runs/DEBUG_full`、`runs/DEBUG_paired`）与不含 E11 的同一流水线（V10）作比较。它们只重新拟合目标端的情形，并且一律用 `--sample paired`：样本是 paired 还是 full，由 `--reference` 中的行清单决定。

1. V10：不含 E11 的代码、它的特征（用这份代码做第 1 步）和它的两次主运行。它的 paired 样本直接与公开的 TSV 匹配：

   ```bash
   mkdir -p v10 && cp -r src_debug v10/ && (cd v10 && patch -R -p1 < ../patches/extraction_v10_to_v11_E11.diff)
   # 用 v10/src_debug/nmt_attention.py 做第 1 步，--outputf attention-norm_v10/nllb-features-GRAIN.tsv
   for t in $(seq 0 239); do
       python src_debug/run_notebook.py --mode cv --task $t --features attention-norm_v10 --out runs/V10_full
       python src_debug/run_notebook.py --mode cv --task $t --features attention-norm_v10 --sample paired --reference author/reference --out runs/V10_paired
   done
   ```

   报告所用的 V10 运行是用上一个包（2026-12-07）的 notebook 做的。它与 `src_debug/result-analysis_debug.ipynb` 的区别只在选择语言对的规则（N3）；合并模型相同。

2. 共用设置和重新拟合的循环（`refit 目录 "条件" "任务"`）：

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

   任务编号沿用 `src_debug/run_notebook.py`：结果集 × 60 + 情形 × 10 + 折，结果集 0 为 all、1 为 surp、2 为 lpair；情形 2–5 是目标端。

3. ja/zh 诊断（800 次重新拟合）：

   ```bash
   python diagnostics/make_ja_check_inputs.py $V10 $V11 author/reference $JA
   refit $JA "ja_only zh_only v10len v10_noja v11_noja" "$(seq 20 59) $(seq 80 119)"
   python diagnostics/split_by_language.py --translog $T --side tgt --out $JA/summary $(main_runs) \
       $(for s in paired full; do for c in ja_only zh_only v10len v10_noja v11_noja; do echo --run $c/$s=$JA/runs/${c}_$s:$JA/features/$c; done; done)
   ```

4. 总和检验（720 次重新拟合；需要 ja/zh 诊断的运行）：

   ```bash
   python diagnostics/make_sum_check_inputs.py $V10 $V11 author/reference $SUM
   refit $SUM "v10sum v11sum v11sum_v10len" "$(seq 20 59) $(seq 80 119) $(seq 140 179)"
   split=$(for s in paired full; do for c in v10sum v11sum v11sum_v10len; do echo --run $c/$s=$SUM/runs/${c}_$s:$SUM/features/$c; done; done)
   python diagnostics/split_by_language.py --translog $T --side tgt --out $SUM/summary $split
   python diagnostics/contrast_conditions.py --translog $T --out $SUM/summary/contrasts.tsv $(main_runs) \
       $(for s in paired full; do for c in zh_only ja_only v10len; do echo --run $c/$s=$JA/runs/${c}_$s:$JA/features/$c; done; done) $split
   ```

5. 除数检验（160 次重新拟合；需要 ja/zh 诊断的 `v10len` 运行）：

   ```bash
   python diagnostics/make_divisor_check_inputs.py $V10 $V11 author/reference $DIV
   refit $DIV "num_only div_only" "$(seq 20 59)"
   python diagnostics/contrast_divisor.py --translog $T --out $DIV/summary \
       $(for s in paired full; do echo --run V10/$s=runs/V10_$s:$V10 --run v10len/$s=$JA/runs/v10len_$s:$JA/features/v10len
         for c in num_only div_only; do echo --run $c/$s=$DIV/runs/${c}_$s:$DIV/features/$c; done; done)
   ```

## 内容

| 路径 | 内容 |
|---|---|
| `src_debug/` | 流水线：提取代码（`nmt_attention.py` 和作者的其他模块）、分析 notebook `result-analysis_debug.ipynb`、`run_notebook.py`（逐个任务运行 notebook）和 `make_paired_reference.py`（paired 样本的行清单） |
| `notebooks/result-analysis.buggy.ipynb` | 对比版（AUTHOR）：作者的分析，只加执行补丁（见上面第 3 步） |
| `checks/` | 验收：特征和结果与报告所用的对比（`check_extraction.py`、`check_results.py`）；各次运行之间的对比（`compare_runs.py`）；词 surprisal 的独立核对（`check_wt_independent.py`） |
| `diagnostics/` | 主运行之后的诊断：ja/zh 诊断、总和检验、除数检验（见[诊断](#诊断)） |
| `tools/build_notebooks.py` | 从作者的 notebook 生成两个 notebook 及其差异文件 |
| `author/` | 作者的代码和公开数据，来自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)：`data/translog.json` 和 `reference/` 中的特征表（在作者仓库中为 `attention-norm/`）；代码采用 MIT 许可，数据不在其内（见[许可](#许可)）。哈希见 `author/DATA_SHA256SUMS` |
| `patches/` | 相对原代码的差异 |
| `mogon/` | 美因茨大学集群的 Slurm 作业和[运行手册](mogon/RUNBOOK.zh.md)。复现时不需要：它们记录报告所用的运行是怎样做出来的（参数、输入、哈希核对） |
| `tests/` | 测试 |
| `reports/lim_debug_patched_results_20261211/` | 中英文[结果报告](reports/lim_debug_patched_results_20261211/README.zh.md)，附图和表 |

## 不在仓库里的内容

- `attention-norm_debug/` 和 `runs/`：特征、交叉验证结果和图。保存在本地和 Mogon。
- CRITT 表格的快照（TPR-DB，约 290 MB）：特征提取和词性匹配需要。快照由第一作者 Zheng Wei Lim 本人向我们提供。由于它不在任何公开仓库中（作者的仓库里也没有），故这里不提供。
- 报告中含有单个 CRITT 会话逐行数据的文件（清单见报告的 README）。

## 修改代码

1. `src_debug/` 直接修改，然后运行 `python tests/test_patches.py --write`，更新与作者原码的差异文件。两个 notebook 是生成的：请改 `tools/build_notebooks.py`，再重新运行。
2. Mogon 作业运行前会核对 `mogon/CODE_SHA256SUMS`。改了其中列出的文件后，要更新这份清单，否则作业会拒绝运行（三项诊断各有自己的清单 `mogon/{JA,SUM,DIVISOR}_CHECK_SHA256SUMS`，更新方法相同）：

   ```bash
   sha256sum $(sed 's/^[0-9a-f]* [ *]//' mogon/CODE_SHA256SUMS) > /tmp/sums && mv /tmp/sums mogon/CODE_SHA256SUMS
   ```

3. 提交并推送：

   ```bash
   git status                      # 确认没有特征、结果或表格被列出
   git add 改过的路径
   git diff --cached --stat
   git commit -m "说明改了什么"
   git push
   ```

`.gitattributes` 关闭了换行符转换，因为哈希按原始字节计算。

README、PATCHES 和运行手册都有中英文两版（`X.md` 为英文，`X.zh.md` 为中文）。修改其中一版时，请同时更新另一版。

## 引用

引用本仓库请使用 [CITATION.cff](CITATION.cff)（即 GitHub 页面上的 “Cite this repository” 按钮）。请同时引用原论文：Lim, Z. W., Vylomova, E., Kemp, C., & Cohn, T. (2024). Predicting Human Translation Difficulty with Neural Machine Translation. *Transactions of the Association for Computational Linguistics*, 12, 1479–1496. https://doi.org/10.1162/tacl_a_00714

## 联系

有问题、发现错误或代码运行不了：请提 issue，或写信给 Yuxin Chen，ychen06@uni-mainz.de。

## 许可

代码采用 MIT 许可，见 [LICENSE](LICENSE)。`author/` 中作者的原代码（`src_debug/` 和两个 notebook 由它改出）保留其自己的 MIT 许可证（`author/author_src/LICENSE`）。

MIT 许可不涵盖数据。`author/data/` 和 `author/reference/` 原样复制自作者的仓库，源自 CRITT 翻译过程研究数据库（TPR-DB）。CRITT 以知识共享非商业许可发布 TPR-DB：其[主页](https://sites.google.com/site/centretranslationinnovation/tpr-db)写的是 CC BY-NC 4.0，[许可页](https://sites.google.com/site/centretranslationinnovation/tpr-db/license)写的是 CC BY-NC-SA 4.0。请按这些条件使用数据，注明数据来源为 CRITT TPR-DB，并引用 Lim et al. (2024)。
