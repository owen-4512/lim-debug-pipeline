# Lim et al. (TACL 2024)：debug 后的主流水线

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

对 Lim, Vylomova, Kemp & Cohn (2024), *Predicting Human Translation Difficulty with Neural Machine Translation* 的复现。
在作者原代码上打最小补丁：特征提取 E1–E11，分析 notebook N0–N11。每项补丁的内容和理由见 [PATCHES.zh.md](PATCHES.zh.md)。

## 流水线

文件按作者的文件命名，加上 `debug`：

| 作者 | 本仓库 | 内容 |
|---|---|---|
| `src/` | `src_debug/` | 特征提取（E1–E11），文件名相同 |
| `attention-norm/` | `attention-norm_debug/` | 提取出的特征，由第一步写出；不在本仓库中 |
| `result-analysis.ipynb` | `result-analysis_debug.ipynb` | 分析（N0–N11） |

1. 提取特征，对 `token segment`、`segment token`、`sentence sentence` 各运行一次。命令与作者的相同，只是使用本地模型目录，并去掉从未起作用的 `--max`：

   ```bash
   mkdir -p attention-norm_debug
   python src_debug/nmt_attention.py --session_file author/data/translog.json --source_table_dir TABLES \
       --nllb-model NLLB_DIR --mgpt-model MGPT_DIR --translation_only --normalize --bsz 4 \
       --src_level token --tgt_level segment --outputf attention-norm_debug/nllb-features-token-segment.tsv
   ```

2. 运行分析：240 个任务，再汇总一次（词频需要 `wordfreq`）：

   ```bash
   for t in $(seq 0 239); do python run_notebook.py --mode cv --task $t --out runs/DEBUG_full; done
   python run_notebook.py --mode summary --tables TABLES --out runs/DEBUG_full
   ```

   paired 样本（只含作者也发表了的行）：先运行 `python make_paired_reference.py attention-norm_debug author/reference runs/paired_reference`，再给两条命令都加上 `--sample paired --reference runs/paired_reference`，并换一个 `--out`。

在 Mogon 上，`bash mogon/submit.sh` 会完成以上全部步骤并核对结果（[运行手册](mogon/RUNBOOK.zh.md)）。

## 内容

| 路径 | 内容 |
|---|---|
| `src_debug/`、`result-analysis_debug.ipynb` | 流水线（见上）。notebook 由 `build_notebooks.py` 生成 |
| `notebooks/result-analysis.buggy.ipynb` | 对比版：作者的分析，只加执行补丁 |
| `run_notebook.py` | 逐个任务运行 notebook（交叉验证与汇总） |
| `make_paired_reference.py` | 写出 paired 样本的行清单 |
| `check_extraction.py`、`check_results.py` | 验收：特征和结果与报告所用的对比 |
| `compare_runs.py` | 各次运行之间的对比 |
| `author/` | 作者的代码和公开数据，来自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)（MIT 许可）：`data/translog.json` 和 `reference/` 中的特征表（在作者仓库中为 `attention-norm/`）。哈希见 `author/DATA_SHA256SUMS` |
| `patches/` | 相对原代码的差异 |
| `mogon/` | Slurm 作业和[运行手册](mogon/RUNBOOK.zh.md) |
| `tests/`、`check_wt_independent.py` | 测试和独立核对 |
| `make_{ja,sum,divisor}_check_inputs.py`、`split_by_language.py`、`contrast_*.py` | 主运行之后的诊断：ja/zh 诊断、总和检验、除数检验（运行手册第 4–6 节） |
| `reports/lim_debug_patched_results_20261211/` | 中英文[结果报告](reports/lim_debug_patched_results_20261211/README.zh.md)，附图和表 |

## 不在仓库里的内容

- `attention-norm_debug/` 和 `runs/`：特征、交叉验证结果和图。保存在本地和 Mogon。
- CRITT 表格的快照（TPR-DB，约 290 MB）：特征提取和词性匹配需要。它没有公开，也不在作者的仓库里，所以这里不提供。
- 12-07 版的 V10 特征（`lim_debug_patched_20261207/runs/V10`）：只有诊断和与该版的对比需要。
- 报告中含有单个 CRITT 会话逐行数据的文件（清单见报告的 README）。

## 修改代码

1. `src_debug/` 直接修改，然后运行 `python tests/test_patches.py --write`，更新与作者原码的差异文件。两个 notebook 是生成的：请改 `build_notebooks.py`，再重新运行。
2. Mogon 作业运行前会核对 `mogon/CODE_SHA256SUMS`。改了其中列出的文件后，要更新这份清单，否则作业会拒绝运行（三项诊断各有自己的清单 `mogon/{JA,SUM,DIVISOR}_CHECK_SHA256SUMS`，更新方法相同）：

   ```bash
   sha256sum $(sed 's/^[0-9a-f]* [ *]//' mogon/CODE_SHA256SUMS) > /tmp/sums && mv /tmp/sums mogon/CODE_SHA256SUMS
   ```

3. 提交并推送：

   ```bash
   git add -A
   git commit -m "说明改了什么"
   git push
   ```

`.gitattributes` 关闭了换行符转换，因为哈希按原始字节计算。

README、PATCHES 和运行手册都有中英文两版（`X.md` 为英文，`X.zh.md` 为中文）。修改其中一版时，请同时更新另一版。

## 许可

作者原代码的许可证见 `author/author_src/LICENSE`。
