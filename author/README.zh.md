# author：作者的代码和数据

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者的代码和公开数据，来自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)（MIT 许可）。数据与作者的逐字节相同；哈希见 `DATA_SHA256SUMS`。

| 路径 | 内容 |
|---|---|
| `author_src/` | 原始代码，未改动；无法运行 |
| `src/` | 同一份代码改到能运行（E1、E2），另含 E4；其他错误未修正。未被使用，只有 `train_util.py` 被 notebook 导入 |
| `result-analysis.ipynb` | 原始分析 notebook |
| `data/translog.json` | 所有翻译 session 的文本和 token |
| `reference/` | 公开的特征（在作者仓库中为 `attention-norm/`） |
| `INPUTS.json` | 有哪些 CRITT 表格可用，以及输入是如何准备的 |
| `DATA_SHA256SUMS` | 数据的哈希 |
