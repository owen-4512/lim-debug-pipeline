# tables: all tables behind the report

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

Every table the report cites, as TSV. The file names say which part of the report they belong to:

| Files | Content |
|---|---|
| `Figure*`, `Figures*`, `primary_*` | Points and coefficients of the figures; primary results |
| `harmonized_comparisons_*`, `significant_by_scope` | All comparisons, in the same form for every version |
| `V10_*` | DEBUG against the control condition without E11 (V10 → V11) |
| `surprisal_*` | Effect of E11 on surprisal; mGPT against NLLB surprisal |
| `ja_check_*` | ja/zh diagnostic |
| `sum_check_*` | Sum check |
| `divisor_check_*` | Divisor check |
| `POS_*` | Part of speech (Figure 6) |
| `*_index`, `*_coverage`, `inference_policy_counts`, `common_eligible_transitions` | Indexes and coverage of figures and comparisons |
