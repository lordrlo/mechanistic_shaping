#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s MMLU_HOLDOUT_JOB_ID DIRECTION_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_program=$(< "$script_dir/musica_mmlu_self_correction.py")

{
    cat <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$PWD/.hf"
export PILOT_MMLU_HOLDOUT="$output_dir/mmlu-holdout-$1/comparison.json"
export PILOT_DIRECTION_DIR="$output_dir/direction-$2"

HF_HUB_OFFLINE=0 .venv/bin/python -u - prepare "$PILOT_MMLU_HOLDOUT" "$PILOT_DIRECTION_DIR" >&2 <<'PREFLIGHT_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
PREFLIGHT_PY

sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-mmlu-self-correction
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

run_dir="$DATA/gullible_vs_yielding/runs/mmlu-self-correction-$SLURM_JOB_ID"
mkdir -p "$run_dir"
srun .venv/bin/python -u - "$PILOT_MMLU_HOLDOUT" "$PILOT_DIRECTION_DIR" "$run_dir" <<'EVALUATION_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
EVALUATION_PY
JOB
REMOTE
} | ssh -T musica "bash -s -- $1 $2"
