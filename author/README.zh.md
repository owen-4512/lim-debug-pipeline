# author：作者的代码和数据

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者的代码和公开数据，来自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)。作者的代码采用 MIT 许可（`author_src/LICENSE`）。数据源自 CRITT TPR-DB，采用 CC BY-NC-SA 4.0，见 [DATA_LICENSE.zh.md](../DATA_LICENSE.zh.md)。数据与作者的逐字节相同；哈希见 `DATA_SHA256SUMS`。

| 路径 | 内容 |
|---|---|
| `author_src/` | 原始代码，未改动；无法运行 |
| `src/` | 同一份代码改到能运行（E1、E2），另含 E4；其他错误未修正。流水线不使用；测试从这里的 `train_util.py` 读取 notebook 的常量，运行脚本则读取 `src_debug/` 中完全相同的副本 |
| `result-analysis.ipynb` | 作者的分析 notebook，为运行做了准备：在第一个单元之后加了 6 个单元，安装并导入 wordfreq、torchmetrics 和 MeCab；抽取分折的单元拆成两个（cell 11 和 12）。作者的代码文本此外未改，保存的输出不同。它是 `tools/build_notebooks.py` 的固定输入 |
| `data/translog.json` | 所有翻译 session 的文本和 token |
| `reference/` | 公开的特征（在作者仓库中为 `attention-norm/`） |
| `INPUTS.json` | 有哪些 CRITT 表格可用，以及输入是如何准备的 |
| `DATA_SHA256SUMS` | 数据的哈希 |
