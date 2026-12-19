# 结果报告（2026-12-11）：V11 特征与诊断

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

| 版本 | 在 GitHub 上阅读（文字和表格） | 带图版本 |
|---|---|---|
| 英文 | [Results_en.md](report/Results_en.md) | [Results_en.html](report/Results_en.html) |
| 中文 | [Results_zh.md](report/Results_zh.md) | [Results.html](report/Results.html)（中英文合并） |

GitHub 不显示 HTML 页面。请克隆仓库或下载该文件，再用浏览器打开。图已嵌入 HTML；指向表格和单张图的链接只在克隆的仓库里有效。

## 主要数字

增益为正且通过主要标准（BH q < .05）的比较：

| 配置 | 显著的比较 |
|---|---|
| AUTHOR/paired | 530 项中 226 项（源句组检验：105 项） |
| DEBUG/paired | 742 项中 124 项 |
| DEBUG/full | 742 项中 148 项 |

AUTHOR 使用作者的特征（在 `lim_debug_patched_20261207` 中运行）；DEBUG 使用本流水线的 V11 特征。报告还包括 ja/zh 诊断、总和检验和除数检验（[运行手册](../../mogon/RUNBOOK.zh.md)第 4 节），同时修正中文源句的敏感性分析（2026-12-18 加入；主结果不变），以及 E10、E11、N1、N3 的理由（2026-12-19 加入）。

## 目录

| 路径 | 内容 |
|---|---|
| `report/` | 中英文报告、图（PDF、PNG）和表（TSV） |
| `summary/` | 全部比较和系数，以及在共有行上与 AUTHOR 的对比 |
| `audit/` | 报告所用的运行和 notebook 哈希、样本量 |

## 不在仓库里的内容

- 含有单个 CRITT 会话逐行数据的文件：逐行输入（`inputs/`）、`POS_unmatched_*.tsv` 和 `POS_table_read_audit.tsv`。
- 生成报告的脚本。它们需要完整的运行结果，而这些结果也不在仓库里。
- 不含 E11 的对照条件（V10）的运行；报告使用了它们的结果。

## 许可

报告及其中的表和图由 CRITT TPR-DB 的数据算出，采用 CC BY-NC-SA 4.0，而不是 MIT；见 [DATA_LICENSE.zh.md](../../DATA_LICENSE.zh.md)。
