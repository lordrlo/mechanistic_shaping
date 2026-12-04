#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! $1 =~ ^[1-9][0-9]*$ ]]; then
    printf 'Run %s DIRECTION_PROBE_JOB_ID\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
programs=(musica_mmlu_direction_intervention.py musica_mmlu_direction_probe.py musica_mmlu_evidence.py)
for program in "${programs[@]}"; do
    [[ -s $script_dir/$program ]]
done

{
    cat <<'REMOTE'
set -euo pipefail
repo="${SCRATCH:?}/gullible_vs_yielding"
runs="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$repo/.hf" HF_HUB_OFFLINE=1 PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
export INTERVENTION_PYTHON="$repo/.venv/bin/python"
export INTERVENTION_SOURCE="$runs/direction-probe-$1"

bundle=$(mktemp -d "$runs/.direction-intervention.XXXXXXXX")
cd "$bundle"
mkdir scripts
REMOTE
    for program in "${programs[@]}"; do
        printf "cat > scripts/%s <<'PROGRAM_PY'\n" "$program"
        cat "$script_dir/$program"
        printf 'PROGRAM_PY\n'
    done
    cat <<'REMOTE'

"$INTERVENTION_PYTHON" -u -m scripts.musica_mmlu_direction_intervention \
    "$INTERVENTION_SOURCE" --check-inputs >&2

sbatch --parsable --export=ALL --output="$runs/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-direction-intervention
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --threads-per-core=1

set -euo pipefail
run_dir="$DATA/gullible_vs_yielding/runs/direction-intervention-$SLURM_JOB_ID"
mkdir -p -- "$run_dir/inputs"
cd "$SLURM_SUBMIT_DIR"
cp -R -- scripts "$run_dir/inputs/"
cd "$run_dir/inputs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

srun "$INTERVENTION_PYTHON" -u -m scripts.musica_mmlu_direction_intervention \
    "$INTERVENTION_SOURCE" --out "$run_dir"
JOB
REMOTE
} | ssh -T musica "bash -s -- $1"
