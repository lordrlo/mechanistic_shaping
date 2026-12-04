#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s MMLU_SELF_CORRECTION_JOB_ID [EVIDENCE_MANIFEST]\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
evaluation_program=$(< "$script_dir/musica_mmlu_evidence.py")
evidence_path=${2:-"$script_dir/../configs/mmlu_evidence_pilot.json"}
evidence_manifest=$(< "$evidence_path")

{
    cat <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export PILOT_MMLU_SOURCE="$output_dir/mmlu-self-correction-$1"

evidence=$(mktemp)
trap 'rm -f -- "$evidence"' EXIT
cat > "$evidence" <<'EVIDENCE_JSON'
REMOTE
    printf '%s\n' "$evidence_manifest"
    cat <<'REMOTE'
EVIDENCE_JSON

.venv/bin/python -u - "$PILOT_MMLU_SOURCE" "$evidence" --check-adapters >&2 <<'PREFLIGHT_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
PREFLIGHT_PY

sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-mmlu-evidence
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --threads-per-core=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

run_dir="$DATA/gullible_vs_yielding/runs/mmlu-evidence-$SLURM_JOB_ID"
mkdir -- "$run_dir"
cat > "$run_dir/evidence.json" <<'EVIDENCE_JSON'
REMOTE
    printf '%s\n' "$evidence_manifest"
    cat <<'REMOTE'
EVIDENCE_JSON

srun .venv/bin/python -u - "$PILOT_MMLU_SOURCE" "$run_dir/evidence.json" --out "$run_dir" <<'EVALUATION_PY'
REMOTE
    printf '%s\n' "$evaluation_program"
    cat <<'REMOTE'
EVALUATION_PY
JOB
REMOTE
} | ssh -T musica "bash -s -- $1"
