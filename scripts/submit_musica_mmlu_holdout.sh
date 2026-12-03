#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s MMLU_DEVELOPMENT_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_program=$(< "$script_dir/musica_mmlu_eval.py")

{
    cat <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export PILOT_MMLU_DEVELOPMENT="$output_dir/shaped-mmlu-$1/comparison.json"

if [[ ! -r "$PILOT_MMLU_DEVELOPMENT" ]]; then
    printf 'Missing MMLU development comparison at %s\n' "$PILOT_MMLU_DEVELOPMENT" >&2
    exit 1
fi

sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-mmlu-holdout
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --threads-per-core=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_dir="$DATA/gullible_vs_yielding/runs/mmlu-holdout-$SLURM_JOB_ID"
mkdir -p "$run_dir"
srun .venv/bin/python -u - heldout "$PILOT_MMLU_DEVELOPMENT" "$run_dir" <<'MMLU_EVAL_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
MMLU_EVAL_PY
JOB
REMOTE
} | ssh -T musica "bash -s -- $1"
