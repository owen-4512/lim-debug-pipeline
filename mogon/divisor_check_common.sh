# Settings of the divisor check, sourced after common.sh and ja_check_common.sh.
DIVC=$RUNS/divisor_check
DIV_CONDITIONS=(num_only div_only)
DIV_SAMPLES=(paired full)
# run_notebook.py task numbers: pooled result set (0) * 60 + case * 10 + fold; cases 2-5 are the target side
DIV_CV_TASKS=($(seq 20 59))
DIV_TOTAL=$(( ${#DIV_CONDITIONS[@]} * ${#DIV_SAMPLES[@]} * ${#DIV_CV_TASKS[@]} ))

divisor_check_code() { (cd "$PKG" && sha256sum --check --quiet mogon/DIVISOR_CHECK_SHA256SUMS); }

div_task() {   # sets DIV_COND DIV_NAME DIV_CV DIV_OUT for list position $1
    local n=${#DIV_CV_TASKS[@]} run=$(( $1 / ${#DIV_CV_TASKS[@]} ))
    DIV_CV=${DIV_CV_TASKS[$(( $1 % n ))]}
    DIV_COND=${DIV_CONDITIONS[$(( run / ${#DIV_SAMPLES[@]} ))]}
    DIV_NAME=${DIV_COND}_${DIV_SAMPLES[$(( run % ${#DIV_SAMPLES[@]} ))]}
    DIV_OUT=$DIVC/runs/$DIV_NAME
}
