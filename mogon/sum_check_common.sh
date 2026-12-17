# Settings of the sum check, sourced after common.sh and ja_check_common.sh.
SUMC=$RUNS/sum_check
SUM_CONDITIONS=(v10sum v11sum v11sum_v10len)
SUM_SAMPLES=(paired full)
# run_notebook.py task numbers: result set (0 all, 1 surp, 2 lpair) * 60 + case * 10 + fold; cases 2-5 are the target side
SUM_CV_TASKS=($(seq 20 59) $(seq 80 119) $(seq 140 179))
SUM_TOTAL=$(( ${#SUM_CONDITIONS[@]} * ${#SUM_SAMPLES[@]} * ${#SUM_CV_TASKS[@]} ))

sum_check_code() { (cd "$PKG" && sha256sum --check --quiet mogon/SUM_CHECK_SHA256SUMS); }

sum_task() {   # sets SUM_COND SUM_NAME SUM_CV SUM_OUT for list position $1
    local n=${#SUM_CV_TASKS[@]} run=$(( $1 / ${#SUM_CV_TASKS[@]} ))
    SUM_CV=${SUM_CV_TASKS[$(( $1 % n ))]}
    SUM_COND=${SUM_CONDITIONS[$(( run / ${#SUM_SAMPLES[@]} ))]}
    SUM_NAME=${SUM_COND}_${SUM_SAMPLES[$(( run % ${#SUM_SAMPLES[@]} ))]}
    SUM_OUT=$SUMC/runs/$SUM_NAME
}
