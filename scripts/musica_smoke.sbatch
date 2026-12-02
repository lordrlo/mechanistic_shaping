#!/bin/bash
#SBATCH --job-name=olmo-shaped-smoke
#SBATCH --gres=gpu:1
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --time=00:10:00
#SBATCH --threads-per-core=1

set -euo pipefail

cd "${PILOT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

srun "${PILOT_PYTHON:-$PWD/.venv/bin/python}" -u -m pilot smoke \
    --real-model --device cuda --out "runs/smoke-h100-${SLURM_JOB_ID}.json"
