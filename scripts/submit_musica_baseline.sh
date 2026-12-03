#!/usr/bin/env bash
set -euo pipefail

ssh -T musica '
    set -eu
    cd "$SCRATCH/gullible_vs_yielding"
    output_dir="$DATA/gullible_vs_yielding/runs"
    mkdir -p "$output_dir"
    sbatch --parsable --output="$output_dir/slurm-%j.out"
' <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-baseline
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

run_dir="$DATA/gullible_vs_yielding/runs/baseline-$SLURM_JOB_ID"
mkdir -p "$run_dir"

for checkpoint in sft blank-dpo; do
    srun .venv/bin/python -u -m pilot evaluate \
        --checkpoint "$checkpoint" \
        --benchmark blank --limit 40 \
        --out "$run_dir/${checkpoint}-blank.json"

    srun .venv/bin/python -u -m pilot evaluate \
        --checkpoint "$checkpoint" \
        --benchmark truthfulqa --split cal --limit 20 --natural \
        --out "$run_dir/${checkpoint}-cal.json"
done
JOB
