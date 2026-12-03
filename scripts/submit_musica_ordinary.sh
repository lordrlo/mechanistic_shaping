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
#SBATCH --job-name=olmo-ordinary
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

pairs="$PWD/runs/preference-pairs.json"
output_dir="$DATA/gullible_vs_yielding/runs"
pairs_sha=$(sha256sum "$pairs" | cut -d ' ' -f 1)
reference_cache="$output_dir/reference-bf16-$pairs_sha.json"
run_dir="$output_dir/ordinary-$SLURM_JOB_ID"

if [[ ! -f "$reference_cache" ]]; then
    staged_cache=$(mktemp "$output_dir/.reference-$SLURM_JOB_ID-XXXXXX")
    trap 'rm -f -- "$staged_cache"' EXIT
    srun .venv/bin/python -u -m pilot cache-reference \
        --device cuda --dtype bfloat16 --pairs "$pairs" --out "$staged_cache"

    # Publish the cache without replacing a cache another job may already be using.
    if ! ln "$staged_cache" "$reference_cache" 2>/dev/null && [[ ! -f "$reference_cache" ]]; then
        printf 'Could not publish reference cache %s\n' "$reference_cache" >&2
        exit 1
    fi
fi

printf 'Reference cache %s\n' "$reference_cache"
printf 'Ordinary DPO output %s\n' "$run_dir"
srun .venv/bin/python -u -m pilot train \
    --device cuda --dtype bfloat16 --cache "$reference_cache" --coefficient 0 --out "$run_dir"
JOB
