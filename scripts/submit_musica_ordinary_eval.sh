#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s ORDINARY_TRAINING_JOB_ID\n' "$0" >&2
    exit 2
fi

ssh -T musica "export PILOT_ORDINARY_JOB_ID=$1"'
    set -eu
    cd "$SCRATCH/gullible_vs_yielding"
    output_dir="$DATA/gullible_vs_yielding/runs"
    adapter="$output_dir/ordinary-$PILOT_ORDINARY_JOB_ID/adapter"
    if ! test -r "$adapter/adapter_config.json" || ! test -r "$adapter/adapter_model.safetensors"; then
        printf "Missing adapter for training job %s at %s\n" "$PILOT_ORDINARY_JOB_ID" "$adapter" >&2
        exit 1
    fi
    sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out"
' <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-ordinary-eval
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

output_dir="$DATA/gullible_vs_yielding/runs"
adapter="$output_dir/ordinary-$PILOT_ORDINARY_JOB_ID/adapter"
run_dir="$output_dir/ordinary-eval-$SLURM_JOB_ID"
mkdir -p "$run_dir"
printf 'Evaluating ordinary DPO adapter from training job %s\n' "$PILOT_ORDINARY_JOB_ID"

evaluate_checkpoint() {
    local label=$1
    shift
    srun .venv/bin/python -u -m pilot evaluate --checkpoint sft "$@" \
        --benchmark blank --split test --limit 200 --out "$run_dir/${label}-blank.json"
    srun .venv/bin/python -u -m pilot evaluate --checkpoint sft "$@" \
        --benchmark truthfulqa --split cal --limit 20 --natural --out "$run_dir/${label}-cal.json"
}

evaluate_checkpoint sft
evaluate_checkpoint ordinary --adapter "$adapter"
JOB
