# Shared paths and settings, sourced by every job script. PKG is this package's root on Mogon.
: "${PKG:?PKG must point to the lim_debug_patched_20261209 directory}"
LIM_ROOT=$LIM_ROOT
FIRST=$LIM_ROOT/first_batch_20261128_232542             # frozen inputs registered for all ablations
REFERENCE=$FIRST/frozen/reference                         # published feature TSVs (AUTHOR run, paired sample)
TRANSLOG=$FIRST/frozen/data/translog.json
TABLES=$FIRST/frozen/tables
PREV=${LIM_PREV:-$LIM_ROOT/lim_debug_patched_20261207}    # previous package: V10 and its finished runs
V10=$PREV/runs/V10                                        # frozen V10 features (GATE_PASSED, SHA256SUMS)
V08_WORKFLOW=$LIM_ROOT/b3_v08_wnb2bu2g/code/workflow.py   # verify --models
MODELS=$LIM_MODELS
VENV=$LIM_VENV
RUNS=$PKG/runs
E11_LANGS="zh ja"                                         # target languages re-extracted by E11
PART=$RUNS/V11_zhja                                       # E11 extraction of the zh/ja sessions only
V11=$RUNS/V11                                             # V10 with its zh/ja rows replaced (splice_extraction.py)
PAIRED_REF=$RUNS/V11_paired_reference                     # paired sample in V11 identities (make_paired_reference.py)
N_TASKS=240

# name | notebook | features | sample | mGPT EOS path
# The mGPT EOS path is not run again: in the 2026-12-09 results it changed no classification, and
# with E11 the zh/ja EOS columns equal the raw sums. To add it: "DEBUG-EOS/paired|debug|$V11|paired|1".
CONFIGS=(
    "DEBUG/paired|debug|$V11|paired|0"
    "DEBUG/full|debug|$V11|full|0"
)
# Finished runs of the previous package, read by the comparison only (NAME=RUN_DIR:FEATURES_DIR).
PREV_RUNS=(
    "AUTHOR/paired=$PREV/runs/AUTHOR_paired:$REFERENCE"
    "DEBUG-V10/paired=$PREV/runs/DEBUG_paired:$V10"
    "DEBUG-V10/full=$PREV/runs/DEBUG_full:$V10"
)

lim_base_env() {
    module load lang/Python/3.12.3-GCCcore-13.3.0
    source "$VENV/bin/activate"
    export PYTHONUTF8=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
}

lim_gpu_env() {   # extraction: the venv's torch/transformers, as for V08 and V10
    lim_base_env
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
}

lim_cpu_env() {   # notebook and checks: pandas 2.x first on the path (see setup_env.sh)
    lim_base_env
    test -s "$PKG/mogon/deps.env" || { echo "Run mogon/setup_env.sh first" >&2; return 1; }
    source "$PKG/mogon/deps.env"
    export PYTHONPATH="$LIM_PYTHONPATH" MPLBACKEND=Agg
}

lim_check_code() {   # the job runs exactly the code that was tested
    (cd "$PKG" && sha256sum --check --quiet mogon/CODE_SHA256SUMS)
}

lim_check_v10() {    # V10 is read, never written: it must still be the frozen copy
    test -e "$V10/GATE_PASSED" || { echo "V10 not found or not gated: $V10 (set LIM_PREV)" >&2; return 1; }
    (cd "$V10" && sha256sum --check --quiet SHA256SUMS)
}

lim_paired_reference() {   # E11 changed tgt_token_ids of zh/ja rows: decide paired membership through V10
    [[ ! -e $PAIRED_REF/DONE ]] || return 0
    (lim_cpu_env && python "$PKG/make_paired_reference.py" "$V11" "$V10" "$REFERENCE" "$PAIRED_REF" && touch "$PAIRED_REF/DONE")
}

lim_config() {   # sets NAME NOTEBOOK FEATURES SAMPLE EOS OUT RUN_ARGS for config index $1
    IFS='|' read -r NAME NOTEBOOK FEATURES SAMPLE EOS <<< "${CONFIGS[$1]:?unknown config $1}"
    OUT=$RUNS/${NAME//\//_}
    RUN_ARGS=(--notebook "$PKG/notebooks/result-analysis.$NOTEBOOK.ipynb" --features "$FEATURES" --out "$OUT"
              --translog "$TRANSLOG" --tables "$TABLES" --sample "$SAMPLE")
    if [[ $SAMPLE == paired ]]; then
        if [[ $FEATURES == "$V11" ]]; then RUN_ARGS+=(--reference "$PAIRED_REF"); else RUN_ARGS+=(--reference "$REFERENCE"); fi
    fi
    [[ $EOS != 1 ]] || RUN_ARGS+=(--mgpt-eos)
}
