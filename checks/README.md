# checks: checks against the report

<p align="right"><kbd><b>English</b></kbd> <a href="README.zh.md"><kbd>中文</kbd></a></p>

Checks that a new run reproduces the features and results behind the report, and the comparison of runs. The Mogon jobs run them after the pipeline ([runbook](../mogon/RUNBOOK.md)).

| File | Content |
|---|---|
| `check_extraction.py` | Extracted features against those behind the report: same rows, same values |
| `check_results.py` | A finished run against a reference run, comparison by comparison |
| `compare_runs.py` | Compares runs (authors' version against debug) with one set of statistical rules |
| `check_wt_independent.py` | Word surprisal against an independent computation |
