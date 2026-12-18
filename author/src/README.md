# src: the authors' code, made to run

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

The authors' code with only the changes it needs to run here; the errors fixed in `src_debug/` are left in. This is the comparison version of the extraction.

| File | Content |
|---|---|
| `nmt_attention.py` | Main script: local model folders (`--nllb-model`, `--mgpt-model`), eager attention, UTF-8 files |
| `data_util.py` | As in `author_src`, but skips empty sides of sentence pairs (newer CRITT export) |
| `attention_util.py` | Same as in `author_src` |
| `data_correction.py` | Same as in `author_src` |
| `train_util.py` | Authors, unchanged: constants used by the notebook |
