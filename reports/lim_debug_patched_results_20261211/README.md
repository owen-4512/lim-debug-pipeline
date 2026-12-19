# Results report (2026-12-11): V11 features and diagnostics

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

| Version | Read on GitHub (text and tables) | With figures |
|---|---|---|
| English | [Results_en.md](report/Results_en.md) | [Results_en.html](report/Results_en.html) |
| Chinese | [Results_zh.md](report/Results_zh.md) | [Results.html](report/Results.html) (Chinese and English) |

GitHub does not display HTML files. Clone the repository, or download the file, and open it in a browser. The figures are embedded in the HTML; the links to tables and single figures work only inside a clone.

## Main numbers

Comparisons with a positive gain that pass the primary criterion (BH q < .05):

| Configuration | Significant comparisons |
|---|---|
| AUTHOR/paired | 226 of 530 (source-group test: 105) |
| DEBUG/paired | 124 of 742 |
| DEBUG/full | 148 of 742 |

AUTHOR uses the authors' features (run in `lim_debug_patched_20261207`); DEBUG uses the V11 features of this pipeline. The report also covers the ja/zh diagnostic, the sum check and the divisor check (section 4 of the [runbook](../../mogon/RUNBOOK.md)), a sensitivity analysis that also repairs the zh source sentences (added 2026-12-18; the primary results are unchanged), and the reasons for E10, E11, N1 and N3 (added 2026-12-19).

## Contents

| Path | Content |
|---|---|
| `report/` | The report in both languages, figures (PDF, PNG) and tables (TSV) |
| `summary/` | All comparisons and coefficients, and the comparison with AUTHOR on common rows |
| `audit/` | Runs and notebook hashes behind the report, sample counts |

## Not in this repository

- Files with rows of single CRITT sessions: the row-level inputs (`inputs/`), `POS_unmatched_*.tsv` and `POS_table_read_audit.tsv`.
- The scripts that build the report. They need the full runs, which are not in this repository either.
- The runs of the control condition without E11 (V10), whose results the report uses.

## License

The report, its tables and figures are computed from CRITT TPR-DB data and are licensed under CC BY-NC-SA 4.0, not MIT; see [DATA_LICENSE.md](../../DATA_LICENSE.md).
