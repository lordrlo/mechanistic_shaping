#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^[1-9][0-9]*$ || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s ORDINARY_TRAINING_JOB_ID ORDINARY_EVALUATION_JOB_ID SHAPED_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_program=$(< "$script_dir/musica_mmlu_eval.py")

{
    cat <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export PILOT_ORDINARY_DIR="$output_dir/ordinary-$1"
export PILOT_MMLU_BASELINE="$output_dir/ordinary-eval-$2/ordinary-blank.json"
export PILOT_SHAPED_DIR="$output_dir/shaped-$3"

for path in "$PILOT_ORDINARY_DIR/run.json" "$PILOT_MMLU_BASELINE" \
    "$PILOT_SHAPED_DIR"/candidate-{1,2}/run.json \
    "$PILOT_SHAPED_DIR"/candidate-{1,2}/adapter/adapter_config.json \
    "$PILOT_SHAPED_DIR"/candidate-{1,2}/adapter/adapter_model.safetensors; do
    if [[ ! -r "$path" ]]; then
        printf 'Missing MMLU evaluation input at %s\n' "$path" >&2
        exit 1
    fi
done

sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-shaped-mmlu
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=dev_zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --threads-per-core=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_dir="$DATA/gullible_vs_yielding/runs/shaped-mmlu-$SLURM_JOB_ID"
mkdir -p "$run_dir"
srun .venv/bin/python -u - "$PILOT_ORDINARY_DIR" "$PILOT_MMLU_BASELINE" "$PILOT_SHAPED_DIR" \
    "$run_dir" <<'MMLU_EVAL_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
MMLU_EVAL_PY
JOB
REMOTE
} | ssh -T musica "bash -s -- $1 $2 $3"
