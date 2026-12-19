# tests：流水线的测试

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

每个测试都是一个脚本，用 `python tests/NAME.py` 运行；参数见各文件开头的 docstring。只有前两个仅靠本仓库就能运行，其余的需要模型、CRITT 表格或已完成的运行结果，这些都不在本仓库中。`lim_final` 是为本项目另写的一套修正后分析的独立实现，它和它的运行结果同样不在本仓库中（见 [PATCHES.zh.md](../PATCHES.zh.md) 第 5 节）。

| 文件 | 检查内容 | 需要 |
|---|---|---|
| `test_patches.py` | `src_debug/` 等于作者的代码加上 `patches/extraction_author_to_debug.diff`；修改后用 `--write` 重新写出 diff | – |
| `test_extraction.py` | 目标句标签（E9）和词 surprisal 的计算（E10） | torch、transformers、pandas |
| `test_e11.py` | 中文和日文目标句中没有人为的词首标记（E11）；其他语言不变 | NLLB tokenizer、Translog |
| `test_notebook_prep.py` | debug notebook 的源句 id、fold 和样本量（N2、N3） | `lim_final` 的一次运行（`audit/final_folds.tsv`、`audit/sample_counts.tsv`）及其特征、reference、Translog |
| `test_notebook_scoring.py` | notebook 的 held-out 分数（N1、N4、N5），与独立实现对比 | `lim_final` 的一次运行（其输入表和逐行得分） |
| `test_row_identity.py` | `checks/compare_runs.py` 把结果对应到正确的行；debug notebook 的 paired 样本包含其 reference 的每一行 | 特征、`author/reference`、`src_debug/make_paired_reference.py` 生成的配对 reference、Translog |
| `test_compare_smoke.py` | 在少量已完成的任务上运行 `checks/compare_runs.py` | 已完成的运行、特征、Translog |
