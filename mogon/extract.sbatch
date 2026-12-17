#!/bin/bash
#SBATCH --account=ACCOUNT
#SBATCH --partition=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
# E11 extraction of the zh/ja target sessions with src_debug (E1-E11): same arguments as V10,
# plus --only_tgt_langs. The gate job splices the result into V10 (-> V11).
set -euo pipefail
source "${PKG:?}/mogon/common.sh"
lim_gpu_env
lim_check_code
python "$V08_WORKFLOW" verify --run "$FIRST" --models
grains=(token-segment segment-token sentence-sentence)
grain=${grains[${SLURM_ARRAY_TASK_ID:?}]}
output=$PART/nllb-features-$grain.tsv
mkdir -p "$PART"
if [[ -e "$PART/$grain.DONE" ]]; then
    test -s "$output"; echo "ALREADY DONE $grain"; exit 0
fi
rm -f -- "$output.part"   # a rerun after a failed attempt starts again
[[ ! -e "$output" ]] || { echo "Output lacks its completion marker: $output" >&2; exit 1; }
src=${grain%-*}; tgt=${grain#*-}
workers=2; [[ $grain != sentence-sentence ]] || workers=1
python -c 'import torch, transformers, tokenizers; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(), "transformers", transformers.__version__, "tokenizers", tokenizers.__version__)'
start=$(date +%s)
srun --ntasks=1 python "$PKG/src_debug/nmt_attention.py" \
    --session_file "$TRANSLOG" --source_table_dir "$TABLES" --outputf "$output.part" \
    --nllb-model "$MODELS/facebook--nllb-200-distilled-600M" \
    --mgpt-model "$MODELS/ai-forever--mGPT-40897bd" \
    --src_level "$src" --tgt_level "$tgt" \
    --translation_only --normalize --bsz 4 --num_workers "$workers" \
    --only_tgt_langs $E11_LANGS
python - "$output.part" $E11_LANGS <<'PY'
import csv, sys
import pandas as pd
frame = pd.read_csv(sys.argv[1], sep='\t', dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
assert len(frame.columns) == 39 and len(frame) > 0, (frame.shape, list(frame.columns))
assert set(frame['tgt_lang']) <= set(sys.argv[2:]), sorted(set(frame['tgt_lang']))
print('EXTRACTED', len(frame), 'rows', frame['tgt_lang'].value_counts().to_dict(), flush=True)
PY
echo "SECONDS $(( $(date +%s) - start ))"
mv -- "$output.part" "$output"
touch "$PART/$grain.DONE"
