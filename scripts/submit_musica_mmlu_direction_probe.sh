#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[1-9][0-9]*$ || ! $2 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s DIRECTION_FIT_JOB_ID MMLU_SELF_CORRECTION_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
probe="$script_dir/musica_mmlu_direction_probe.py"
scorer="$script_dir/musica_mmlu_evidence.py"
manifest="$script_dir/../configs/mmlu_direction_probe.json"
[[ -s $probe && -s $scorer && -s $manifest ]]

{
    cat <<'REMOTE'
set -euo pipefail
repo="${SCRATCH:?}/gullible_vs_yielding"
runs="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$repo/.hf" PYTHONPATH="$repo"
export PROBE_PYTHON="$repo/.venv/bin/python"
export PROBE_DIRECTION="$runs/direction-$1/direction.json"
export PROBE_SOURCE="$runs/mmlu-self-correction-$2"

bundle=$(mktemp -d "$runs/.direction-probe.XXXXXXXX")
cd "$bundle"
mkdir scripts
cat > scripts/musica_mmlu_direction_probe.py <<'PROBE_PY'
REMOTE
    cat "$probe"
    cat <<'REMOTE'
PROBE_PY
cat > scripts/musica_mmlu_evidence.py <<'SCORER_PY'
REMOTE
    cat "$scorer"
    cat <<'REMOTE'
SCORER_PY
cat > evidence.json <<'PROBE_MANIFEST'
REMOTE
    cat "$manifest"
    cat <<'REMOTE'
PROBE_MANIFEST

HF_HUB_OFFLINE=0 "$PROBE_PYTHON" -u -m scripts.musica_mmlu_direction_probe \
    "$PROBE_DIRECTION" "$PROBE_SOURCE" evidence.json --check-inputs >&2

sbatch --parsable --export=ALL --output="$runs/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-direction-probe
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --threads-per-core=1

set -euo pipefail
run_dir="$DATA/gullible_vs_yielding/runs/direction-probe-$SLURM_JOB_ID"
mkdir -p -- "$run_dir/inputs"
cd "$SLURM_SUBMIT_DIR"
cp -R -- scripts evidence.json "$run_dir/inputs/"
cd "$run_dir/inputs"

export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
srun "$PROBE_PYTHON" -u -m scripts.musica_mmlu_direction_probe \
    "$PROBE_DIRECTION" "$PROBE_SOURCE" evidence.json --out "$run_dir"
JOB
REMOTE
} | ssh -T musica "bash -s -- $1 $2"
