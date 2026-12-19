# author: the authors' code and data

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

The authors' code and published data, from [their repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT). Their code is under the MIT license (`author_src/LICENSE`). The data derive from the CRITT TPR-DB and are licensed under CC BY-NC-SA 4.0, see [DATA_LICENSE.md](../DATA_LICENSE.md). The data are byte-identical to theirs; `DATA_SHA256SUMS` holds the hashes.

| Path | Content |
|---|---|
| `author_src/` | Original code, unchanged; does not run |
| `src/` | The same code made to run (E1, E2), plus E4; other errors not fixed. Not used by the pipeline; the tests read the notebook's constants from `train_util.py` here, the runner from the identical copy in `src_debug/` |
| `result-analysis.ipynb` | The authors' analysis notebook, prepared for running: six cells added after the first one install and import wordfreq, torchmetrics and MeCab, and the cell that draws the folds is split in two (cells 11 and 12). The authors' code is otherwise unchanged; the stored outputs differ. Fixed input of `tools/build_notebooks.py` |
| `data/translog.json` | Texts and tokens of all translation sessions |
| `reference/` | Published features (`attention-norm/` in their repository) |
| `INPUTS.json` | Which CRITT tables were available, and how the input was prepared |
| `DATA_SHA256SUMS` | Hashes of the data |
