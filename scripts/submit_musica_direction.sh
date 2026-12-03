#!/usr/bin/env bash
set -euo pipefail

ssh -T musica 'bash -s' <<'REMOTE'
set -euo pipefail
cd "${SCRATCH:?}/gullible_vs_yielding"
output_dir="${DATA:?}/gullible_vs_yielding/runs"
export HF_HOME="$PWD/.hf"

# Check the pinned inputs and pass the exact fitting config to the batch job.
PILOT_DIRECTION_CONFIG=$(HF_HUB_OFFLINE=0 .venv/bin/python - <<'PY'
import json
import sys

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from pilot.common import ROOT, SFT, Config, read_json
from pilot.evaluation import direction_questions

checkpoint = dict(repo_id=SFT["repo"], revision=SFT["revision"], local_files_only=True)
try:
    index = read_json(hf_hub_download(filename="model.safetensors.index.json", **checkpoint))
    for filename in sorted({"config.json", *index["weight_map"].values()}):
        hf_hub_download(filename=filename, **checkpoint)
except LocalEntryNotFoundError:
    raise SystemExit("Stage the pinned OLMo SFT checkpoint in the MUSICA cache before submitting.") from None

config = read_json(ROOT / "configs" / "pilot.json")
config["direction_questions"] = 1524
questions = direction_questions(Config(**config))
print(f"Loaded {len(questions)} MMLU questions for direction fitting.", file=sys.stderr)
print(json.dumps(config))
PY
)
export PILOT_DIRECTION_CONFIG

mkdir -p "$output_dir"
sbatch --parsable --export=ALL --output="$output_dir/slurm-%j.out" <<'JOB'
#!/bin/bash
#SBATCH --job-name=olmo-direction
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

run_dir="$DATA/gullible_vs_yielding/runs/direction-$SLURM_JOB_ID"
mkdir -p "$run_dir"
fit_config="$run_dir/config.json"
printf '%s\n' "$PILOT_DIRECTION_CONFIG" > "$fit_config"

srun .venv/bin/python -u -m pilot --config "$fit_config" fit-direction \
    --device cuda --dtype bfloat16 --out "$run_dir/direction.json"
JOB
REMOTE
