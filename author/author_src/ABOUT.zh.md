# author_src：作者的原始代码

<p align="right"><a href="ABOUT.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者仓库中的 `src/`（[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)），连同作者的 README 和许可证（MIT）。这些文件与作者仓库中的相同，只有 `nmt_attention.py` 中一个变量名不同：这里是 `src_oologits`，作者仓库中是 `src_oologit`。因为一些小错误，它无法运行；能运行的版本在 `../src/`。

| 文件 | 内容 |
|---|---|
| `nmt_attention.py` | 特征提取的主脚本 |
| `attention_util.py` | 注意力特征 |
| `data_util.py` | 读取 CRITT 表格并对句子分词 |
| `data_correction.py` | 排除的研究和表格修正 |
