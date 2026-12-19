# reference: the authors' published features

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

The feature tables the authors published (`attention-norm/` in [their repository](https://github.com/ZhengWeiLim/pred-trans-difficulty-NMT)), byte-identical (hashes in `../DATA_SHA256SUMS`). Licensed under CC BY-NC-SA 4.0, not MIT, see [DATA_LICENSE.md](../../DATA_LICENSE.md). The authors' version of the analysis (AUTHOR) runs on them, and their rows define the paired sample (`src_debug/make_paired_reference.py`).

| File | Unit (source, target) | Rows |
|---|---|---|
| `nllb-features-token-segment.tsv` | Source words, target segments | 88,159 |
| `nllb-features-segment-token.tsv` | Source segments, target words | 88,082 |
| `nllb-features-sentence-sentence.tsv` | Source and target sentences | 4,634 |
