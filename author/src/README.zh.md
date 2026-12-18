# src：作者的代码，改到能运行

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者的代码，只做了在这里运行所必需的改动；`src_debug/` 中修正的错误都保留着。这是特征提取的对照版本。

| 文件 | 内容 |
|---|---|
| `nmt_attention.py` | 主脚本：本地模型目录（`--nllb-model`、`--mgpt-model`）、eager attention、UTF-8 文件 |
| `data_util.py` | 与 `author_src` 相同，但跳过句对中为空的一侧（较新的 CRITT 导出） |
| `attention_util.py` | 与 `author_src` 相同 |
| `data_correction.py` | 与 `author_src` 相同 |
| `train_util.py` | 作者的，未改动：notebook 用到的常量 |
