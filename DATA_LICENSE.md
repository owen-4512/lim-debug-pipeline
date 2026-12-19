# Data license

<p align="right"><kbd><b>English</b></kbd> <a href="DATA_LICENSE.zh.md"><kbd>中文</kbd></a></p>

The MIT license in [LICENSE](LICENSE) covers only the code of this repository. The data, and the results computed from them, are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/) (CC BY-NC-SA 4.0).

## What it covers

| Path | Content |
|---|---|
| `author/data/` | Texts and tokens of the translation sessions (`translog.json`), as published by Lim et al. (2024) |
| `author/reference/` | Feature tables with reading and typing measures, as published by Lim et al. (2024) |
| `reports/lim_debug_patched_results_20261211/` | The results report: its tables, figures and the documents that contain them |

## Source

The data derive from the [CRITT Translation Process Research Database](https://sites.google.com/site/centretranslationinnovation/tpr-db) (TPR-DB). CRITT releases the TPR-DB under a Creative Commons non-commercial license: its main page names CC BY-NC 4.0, its [license page](https://sites.google.com/site/centretranslationinnovation/tpr-db/license) CC BY-NC-SA 4.0. CC BY-NC-SA 4.0 is used here because it meets the terms of both.

The files in `author/data/` and `author/reference/` are unchanged copies from the [authors' repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT); their hashes are in `author/DATA_SHA256SUMS`. This repository passes on CRITT's terms; it grants no rights of its own over the data.

## Using the data

- Non-commercial use only.
- Name the CRITT TPR-DB as the source of the data, and cite Lim et al. (2024) and this repository (see [CITATION.cff](CITATION.cff)).
- State what you changed, and share adapted data under CC BY-NC-SA 4.0.
