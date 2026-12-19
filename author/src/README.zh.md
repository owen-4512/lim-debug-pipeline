# src：作者的代码，改到能运行（未使用）

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者的提取代码，加上在这里运行所需的改动：`.logit` 改为 `.logits`（E1），使用本地模型目录（E2）。`data_util.py` 还含 E4；`src_debug/` 修正的其他错误（E3、E5–E11）都保留着。本仓库没有任何脚本或结果用到这四个文件：报告中的作者版本（AUTHOR）用的是作者发布的特征（`../reference/`）。`train_util.py` 是作者的文件，未改动：测试从它读取 notebook 的常量；`src_debug/run_notebook.py` 读取的是 `src_debug/` 中完全相同的副本。

| 文件 | 内容 |
|---|---|
| `nmt_attention.py` | 主脚本：`.logits`（E1）、本地模型目录（`--nllb-model`、`--mgpt-model`）、eager attention、UTF-8 文件 |
| `data_util.py` | 与 `author_src` 相同，但去掉 `STseg` 或 `TTseg` 为 0 的句对（E4；作者发布的特征里有这样的行，段编号为 -1） |
| `attention_util.py` | 与 `author_src` 相同 |
| `data_correction.py` | 与 `author_src` 相同 |
| `train_util.py` | 作者的，未改动：notebook 的常量，供测试读取 |
