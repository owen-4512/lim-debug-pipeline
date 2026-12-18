# src_debug：debug 后的流水线

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

流水线需要的一切都在这个文件夹里。它分两步。文件名沿用作者的文件名（`src/`、`result-analysis.ipynb`），新文件加上 `debug`。

| 步骤 | 文件 | 内容 |
|---|---|---|
| 1 | `nmt_attention.py` | 特征提取的主脚本（E1–E11） |
| 1 | `attention_util.py` | 注意力特征（E6–E8） |
| 1 | `data_util.py` | 读取 CRITT 表格并对句子分词（E4、E9、E11） |
| 1 | `data_correction.py` | 排除的研究和表格修正，与作者相同 |
| 2 | `result-analysis_debug.ipynb` | 分析 notebook（N0–N11） |
| 2 | `run_notebook.py` | 运行 notebook：240 个任务，然后汇总 |
| 2 | `train_util.py` | notebook 用到的常量，与作者相同 |
| 2 | `make_paired_reference.py` | 列出配对样本的行（作者也发布了的行） |

命令见 [README](../README.zh.md#流水线)；补丁说明见 [PATCHES.zh.md](../PATCHES.zh.md)。
