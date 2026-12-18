# author_src: the authors' original code

<p align="right"><kbd><b>English</b></kbd> <a href="ABOUT.zh.md"><kbd>中文</kbd></a></p>

The authors' `src/` from [their repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT), with the authors' README and license (MIT). The files are identical to those in their repository, except for one variable name in `nmt_attention.py`: `src_oologits` here, `src_oologit` there. Small errors keep it from running; `../src/` is the version made to run.

| File | Content |
|---|---|
| `nmt_attention.py` | Main script of feature extraction |
| `attention_util.py` | Attention features |
| `data_util.py` | Reads CRITT tables and tokenizes sentences |
| `data_correction.py` | Excluded studies and table corrections |
