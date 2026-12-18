# src_debug: the debugged pipeline

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

Everything the pipeline needs is in this folder. It has two steps. The file names are the authors' file names (`src/`, `result-analysis.ipynb`), with `debug` added where a file is new.

| Step | File | Content |
|---|---|---|
| 1 | `nmt_attention.py` | Main script of feature extraction (E1–E11) |
| 1 | `attention_util.py` | Attention features (E6–E8) |
| 1 | `data_util.py` | Reads CRITT tables and tokenizes sentences (E4, E9, E11) |
| 1 | `data_correction.py` | Excluded studies and table corrections, as the authors |
| 2 | `result-analysis_debug.ipynb` | Analysis notebook (N0–N11) |
| 2 | `run_notebook.py` | Runs the notebook: 240 tasks, then the summary |
| 2 | `train_util.py` | Constants used by the notebook, as the authors |
| 2 | `make_paired_reference.py` | Lists the rows of the paired sample (rows the authors also published) |

The commands are in the [README](../README.md#the-pipeline); the patches are described in [PATCHES.md](../PATCHES.md).
