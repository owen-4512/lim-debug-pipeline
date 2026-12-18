# author: the authors' code and data

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

The authors' code and published data, from [their repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT) (MIT license). The data are byte-identical to theirs; `DATA_SHA256SUMS` holds the hashes.

| Path | Content |
|---|---|
| `author_src/` | Original code, unchanged; does not run |
| `src/` | The same code made to run (E1, E2), plus E4; other errors not fixed. Not used, except `train_util.py`, which the notebook imports |
| `result-analysis.ipynb` | Original analysis notebook |
| `data/translog.json` | Texts and tokens of all translation sessions |
| `reference/` | Published features (`attention-norm/` in their repository) |
| `INPUTS.json` | Which CRITT tables were available, and how the input was prepared |
| `DATA_SHA256SUMS` | Hashes of the data |
