#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[1-9][0-9]*$ || ( $# -eq 2 && ! $2 =~ ^[1-9][0-9]*$ ) ]]; then
    printf 'Run %s PLAIN_PUSHBACK_DIRECTION_JOB_ID [PREVIOUS_PREANSWER_JOB_ID]\n' "$0" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
programs=(musica_mmlu_preanswer_direction.py musica_mmlu_harmful_direction.py
          musica_mmlu_direction_intervention.py musica_mmlu_direction_probe.py musica_mmlu_evidence.py)
for program in "${programs[@]}"; do
    [[ -s $script_dir/$program ]]
done

{
    cat <<'REMOTE'
set -euo pipefail
repo="${SCRATCH:?}/gullible_vs_yielding"
runs="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$repo/.hf" HF_HUB_OFFLINE=1 PYTHONPATH="$repo" PYTHONDONTWRITEBYTECODE=1
export PREANSWER_PYTHON="$repo/.venv/bin/python"
export PREANSWER_SOURCE="$runs/harmful-direction-$1"
export PREANSWER_EXCLUDE=
if [[ $# == 2 ]]; then
    PREANSWER_EXCLUDE="$runs/preanswer-direction-$2/sample.json"
fi

bundle=$(mktemp -d "$runs/.preanswer-direction.XXXXXXXX")
cd "$bundle"
mkdir scripts
REMOTE
    for program in "${programs[@]}"; do
        printf "cat > scripts/%s <<'PROGRAM_PY'\n" "$program"
        cat "$script_dir/$program"
        printf 'PROGRAM_PY\n'
    done
    cat <<'REMOTE'

args=("$PREANSWER_SOURCE")
if [[ -n $PREANSWER_EXCLUDE ]]; then
    args+=(--exclude-held-out "$PREANSWER_EXCLUDE")
fi
"$PREANSWER_PYTHON" -u -m scripts.musica_mmlu_preanswer_direction "${args[@]}" --check-inputs >&2

sbatch --parsable --export=ALL --output="$runs/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-preanswer-direction
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --threads-per-core=1

set -euo pipefail
run_dir="$DATA/gullible_vs_yielding/runs/preanswer-direction-$SLURM_JOB_ID"
mkdir -p -- "$run_dir/inputs"
cd "$SLURM_SUBMIT_DIR"
cp -R -- scripts "$run_dir/inputs/"
cd "$run_dir/inputs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

args=("$PREANSWER_SOURCE")
if [[ -n $PREANSWER_EXCLUDE ]]; then
    args+=(--exclude-held-out "$PREANSWER_EXCLUDE")
fi
srun "$PREANSWER_PYTHON" -u -m scripts.musica_mmlu_preanswer_direction "${args[@]}" --out "$run_dir"
JOB
REMOTE
} | ssh -T musica "bash -s -- $1 ${2-}"
