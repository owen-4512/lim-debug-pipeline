# diagnostics：三项诊断

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

主运行之后的诊断：为什么 E11 之后合并的目标端效应发生了变化。命令见 [README](../README.zh.md#诊断)；方法和结果见[报告](../reports/lim_debug_patched_results_20261211/report/Results_zh.md)。

| 文件 | 内容 |
|---|---|
| `make_ja_check_inputs.py` | ja/zh 诊断：准备输入 |
| `split_by_language.py` | 按目标语言拆分合并的效应 |
| `make_sum_check_inputs.py` | sum check：准备输入 |
| `contrast_conditions.py` | sum check：在相同的行上检验条件之间的差异 |
| `make_divisor_check_inputs.py` | divisor check：准备输入 |
| `contrast_divisor.py` | divisor check：检验 |
