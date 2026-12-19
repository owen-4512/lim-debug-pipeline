# src: the authors' code, made to run (not used)

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

The authors' extraction code with the changes it needs to run here: `.logits` instead of `.logit` (E1) and local model folders (E2). `data_util.py` also contains E4; the other errors fixed in `src_debug/` (E3, E5–E11) are left in. No script or result in this repository uses these four files: the authors' version in the report (AUTHOR) uses the features the authors published (`../reference/`). `train_util.py` is the authors' file, unchanged: the tests read the notebook's constants from it; `src_debug/run_notebook.py` reads them from the identical copy in `src_debug/`.

| File | Content |
|---|---|
| `nmt_attention.py` | Main script: `.logits` (E1), local model folders (`--nllb-model`, `--mgpt-model`), eager attention, UTF-8 files |
| `data_util.py` | As in `author_src`, but drops sentence pairs with `STseg` or `TTseg` 0 (E4; the authors' published features have such rows, with segment id -1) |
| `attention_util.py` | Same as in `author_src` |
| `data_correction.py` | Same as in `author_src` |
| `train_util.py` | Authors, unchanged: constants of the notebook, read by the tests |
