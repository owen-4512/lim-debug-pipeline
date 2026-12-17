# Lim et al. (TACL 2024)：debug 后的主流水线

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

对 Lim, Vylomova, Kemp & Cohn (2024), *Predicting Human Translation Difficulty with Neural Machine Translation* 的复现。
在作者原代码上打最小补丁：特征提取 E1–E11，分析 notebook N0–N11。每项补丁的内容和理由见 [PATCHES.zh.md](PATCHES.zh.md)。

## 目录

| 路径 | 内容 |
|---|---|
| `src_debug/` | 修正后的特征提取代码，由 `build_src_debug.py` 生成 |
| `notebooks/result-analysis.debug.ipynb` | 修正后的分析 notebook，由 `build_notebooks.py` 生成 |
| `notebooks/result-analysis.buggy.ipynb` | 对照版：保留作者的分析方法，只加执行补丁 |
| `run_notebook.py` | 按任务运行 notebook（交叉验证和汇总） |
| `splice_extraction.py`、`check_extraction.py` | 把重提的 zh/ja 行拼回 V10，并做回归检查 |
| `make_paired_reference.py` | 生成 paired 样本清单 |
| `compare_runs.py` | 各次运行之间的对比 |
| `author/` | 作者的代码和公开数据，来自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)（MIT 许可）：`data/translog.json` 和 `reference/` 中的特征表（在作者仓库中为 `attention-norm/`）。哈希见 `author/DATA_SHA256SUMS` |
| `src_v08/` | 提取代码的中间版本：作者原码加修复 E1–E8。`build_src_debug.py` 读取它，再加上 E2（新增部分）和 E9–E11。它本身不运行 |
| `patches/` | 相对原代码的差异 |
| `mogon/` | Slurm 作业和[运行手册](mogon/RUNBOOK.zh.md) |
| `tests/`、`check_wt_independent.py` | 测试和独立核对 |
| `make_{ja,sum,divisor}_check_inputs.py`、`split_by_language.py`、`contrast_*.py` | 主运行之后的诊断：ja/zh 诊断、总和检验、除数检验（运行手册第 4–6 节） |
| `reports/lim_debug_patched_results_20261211/` | 中英文[结果报告](reports/lim_debug_patched_results_20261211/README.zh.md)，附图和表 |

## 不在仓库里的内容

- `runs/`：特征（V11）、交叉验证结果和图。保存在本地和 Mogon。
- CRITT 表格（TPR-DB，约 290 MB）：特征提取和词性匹配需要。它们不在作者的仓库里，下载方法见作者的 README（`author/author_src/README.md`）。
- 上一版的 V10 特征（`lim_debug_patched_20261207/runs/V10`）：重跑提取时需要。
- 报告中含有单个 CRITT 会话逐行数据的文件（清单见报告的 README）。

## 修改代码

1. `src_debug/` 和 `notebooks/` 是生成的文件。请改 `build_src_debug.py` 或 `build_notebooks.py`，再重新运行，不要直接改生成的文件。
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
