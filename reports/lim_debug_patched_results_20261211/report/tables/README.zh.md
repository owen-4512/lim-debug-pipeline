# tables：报告依据的所有表格

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

报告引用的每一张表，均为 TSV。文件名说明它属于报告的哪一部分：

| 文件 | 内容 |
|---|---|
| `Figure*`, `Figures*`, `primary_*` | 图中的点和系数；主要结果 |
| `harmonized_comparisons_*`, `significant_by_scope` | 所有比较，各版本格式统一 |
| `V10_*` | DEBUG 与不含 E11 的对照条件的比较（V10 → V11） |
| `surprisal_*` | E11 对 surprisal 的影响；mGPT 与 NLLB surprisal 对比 |
| `ja_check_*` | ja/zh 诊断 |
| `sum_check_*` | sum check |
| `divisor_check_*` | divisor check |
| `POS_*` | 词性（Figure 6） |
| `*_index`, `*_coverage`, `inference_policy_counts`, `common_eligible_transitions` | 图和比较的索引与覆盖情况 |
