# checks：与报告核对

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

核对新的运行能否复现报告所依据的特征和结果，以及各次运行之间的比较。Mogon 作业在流水线跑完后运行它们（[runbook](../mogon/RUNBOOK.zh.md)）。

| 文件 | 内容 |
|---|---|
| `check_extraction.py` | 提取出的特征与报告所依据的特征对比：行相同，数值相同 |
| `check_results.py` | 已完成的运行与参照运行逐项比较对比 |
| `compare_runs.py` | 用同一套统计规则比较各次运行（作者版本与 debug 版本） |
| `check_wt_independent.py` | 词 surprisal 与独立计算的结果对比 |
