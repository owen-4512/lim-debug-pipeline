# 数据许可

<p align="right"><a href="DATA_LICENSE.md"><kbd>English</kbd></a> <kbd><b>中文</b></kbd></p>

[LICENSE](LICENSE) 中的 MIT 许可只适用于本仓库的代码。数据以及由数据算出的结果，采用[知识共享 署名-非商业性使用-相同方式共享 4.0 国际许可协议](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)（CC BY-NC-SA 4.0）。

## 适用范围

| 路径 | 内容 |
|---|---|
| `author/data/` | 翻译会话的文本和 token（`translog.json`），与 Lim et al. (2024) 公开的相同 |
| `author/reference/` | 含阅读和键入指标的特征表，与 Lim et al. (2024) 公开的相同 |
| `reports/lim_debug_patched_results_20261211/` | 结果报告：其中的表、图以及包含它们的文档 |

## 来源

数据源自 [CRITT 翻译过程研究数据库](https://sites.google.com/site/centretranslationinnovation/tpr-db)（TPR-DB）。CRITT 以知识共享非商业许可发布 TPR-DB：其主页写的是 CC BY-NC 4.0，[许可页](https://sites.google.com/site/centretranslationinnovation/tpr-db/license)写的是 CC BY-NC-SA 4.0。这里采用 CC BY-NC-SA 4.0，因为它同时满足两者的条件。

`author/data/` 和 `author/reference/` 中的文件原样复制自[作者的仓库](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)，哈希见 `author/DATA_SHA256SUMS`。本仓库只是传递 CRITT 的条件，不对数据另行授予任何权利。

## 使用数据

- 仅限非商业用途。
- 注明数据来源为 CRITT TPR-DB，并引用 Lim et al. (2024) 和本仓库（见 [CITATION.cff](CITATION.cff)）。
- 说明你做了哪些改动，改编后的数据以 CC BY-NC-SA 4.0 共享。
