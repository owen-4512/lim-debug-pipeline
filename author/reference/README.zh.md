# reference：作者公开的特征

<p align="right"><a href="README.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

作者公开的特征表（在[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)中为 `attention-norm/`），逐字节相同（哈希见 `../DATA_SHA256SUMS`）。采用 CC BY-NC-SA 4.0，而不是 MIT，见 [DATA_LICENSE.zh.md](../../DATA_LICENSE.zh.md)。作者版本的分析（AUTHOR）基于这些表运行，配对样本也由它们的行确定（`src_debug/make_paired_reference.py`）。

| 文件 | 单位（源端，目标端） | 行数 |
|---|---|---|
| `nllb-features-token-segment.tsv` | 源端为词，目标端为片段 | 88,159 |
| `nllb-features-segment-token.tsv` | 源端为片段，目标端为词 | 88,082 |
| `nllb-features-sentence-sentence.tsv` | 源端和目标端均为句子 | 4,634 |
