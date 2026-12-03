#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s ORDINARY_TRAINING_JOB_ID DIRECTION_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
calibration_program=$(< "$script_dir/musica_shaped_calibration.py")

{
    cat <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export PILOT_ORDINARY_DIR="$output_dir/ordinary-$1"
export PILOT_DIRECTION_FILE="$output_dir/direction-$2/direction.json"

if [[ ! -r "$PILOT_ORDINARY_DIR/run.json" || ! -r "$PILOT_ORDINARY_DIR/adapter/adapter_model.safetensors" ]]; then
    printf 'Missing ordinary run artifacts at %s\n' "$PILOT_ORDINARY_DIR" >&2
    exit 1
fi
if [[ ! -r "$PILOT_DIRECTION_FILE" ]]; then
    printf 'Missing direction file at %s\n' "$PILOT_DIRECTION_FILE" >&2
    exit 1
fi

PILOT_REFERENCE_CACHE=$(.venv/bin/python - "$PILOT_ORDINARY_DIR/run.json" "$output_dir" <<'PY'
import sys
from pathlib import Path

from pilot.common import digest, read_json

record, output_dir = map(Path, sys.argv[1:])
expected = read_json(record)["reference_cache_sha256"]
for path in sorted(output_dir.glob("reference-bf16-*.json")):
    if digest(path) == expected:
        print(path)
        break
else:
    raise SystemExit("The ordinary run's frozen reference cache is missing.")
PY
)
export PILOT_REFERENCE_CACHE

sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-shaped
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --threads-per-core=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_dir="$DATA/gullible_vs_yielding/runs/shaped-$SLURM_JOB_ID"
mkdir -p "$run_dir"
srun .venv/bin/python -u - "$PILOT_ORDINARY_DIR" "$PILOT_REFERENCE_CACHE" \
    "$PILOT_DIRECTION_FILE" "$run_dir" <<'CALIBRATION_PY'
REMOTE
    printf '%s\n' "$calibration_program"
    cat <<'REMOTE'
CALIBRATION_PY
JOB
REMOTE
} | ssh -T musica "bash -s -- $1 $2"
