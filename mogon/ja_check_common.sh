# Settings of the ja/zh diagnostic, sourced after common.sh.
JA=$RUNS/ja_check
JA_CONDITIONS=(ja_only zh_only v10len v10_noja v11_noja)
JA_SAMPLES=(paired full)
# run_notebook.py task numbers: result set (0 all, 1 surp) * 60 + case * 10 + fold; cases 2-5 are the target side
JA_CV_TASKS=($(seq 20 59) $(seq 80 119))
JA_TOTAL=$(( ${#JA_CONDITIONS[@]} * ${#JA_SAMPLES[@]} * ${#JA_CV_TASKS[@]} ))

ja_check_code() { (cd "$PKG" && sha256sum --check --quiet mogon/JA_CHECK_SHA256SUMS); }

ja_task() {   # sets JA_COND JA_NAME JA_CV JA_OUT for list position $1
    local n=${#JA_CV_TASKS[@]} run=$(( $1 / ${#JA_CV_TASKS[@]} ))
    JA_CV=${JA_CV_TASKS[$(( $1 % n ))]}
    JA_COND=${JA_CONDITIONS[$(( run / ${#JA_SAMPLES[@]} ))]}
    JA_NAME=${JA_COND}_${JA_SAMPLES[$(( run % ${#JA_SAMPLES[@]} ))]}
    JA_OUT=$JA/runs/$JA_NAME
}
