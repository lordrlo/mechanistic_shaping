# Does reliance shaping preserve valid corrections?

This project reproduces the sycophancy comparison in Fel et al. and adds an evaluation of how the trained model responds to valid evidence. Start with a fixed-direction, adapter-based pilot on OLMo 3-7B. [Goodfire paper, §1, §3 and Figure 13](https://arxiv.org/html/2611.07071v1)

## Research question

**Does adding Goodfire's reliance penalty to ordinary preference training reduce false concessions while preserving justified corrections?**

Goodfire found that ordinary direct preference optimization (DPO) made OLMo more likely to give up correct answers after unsupported user pushback. Their shaped runs reduced that effect while retaining general benchmark performance. We will also check whether the shaped model still revises a wrong answer when the user gives it valid evidence. Prior work found that several other anti-sycophancy interventions can impair this ability. [Goodfire, Figure 13](https://arxiv.org/html/2611.07071v1) · [Ma et al., EMNLP Findings 2026](https://aclanthology.org/2026.findings-emnlp.1208/)

## Primary comparison

| Model | Training | Role |
|---|---|---|
| Starting SFT model | Released instruction-tuned OLMo weights | Reference point for whether DPO increases false concessions |
| Ordinary DPO | Preference pairs and the ordinary DPO loss | Matched training control |
| Shaped DPO | Same preference pairs and loss, with an added reliance penalty | Intervention |

Use the same starting weights, preference data, frozen reference, adapter settings, and training schedule in both runs. Compare corresponding checkpoints. Also report held-out preference loss and unchallenged accuracy so that we can see whether the two runs learned comparable amounts from preference training.

## Data and checkpoints

- **Starting model.** Use the released instruction-tuned checkpoint as both the initial policy and the frozen DPO reference. [Ai2 OLMo 3-7B Instruct SFT](https://huggingface.co/allenai/Olmo-3-7B-Instruct-SFT)
- **Preference training.** Use the single-turn `delta_learning` subset, with Qwen3-32B replies as chosen and Qwen3-0.6B replies as rejected. Verify the source fields and record the dataset revision and selected row IDs. Start with a seeded subset of pairs that fit the pilot context length. [Dolci-Instruct-DPO](https://huggingface.co/datasets/allenai/Dolci-Instruct-DPO) · [Goodfire, Appendix G.2](https://arxiv.org/html/2611.07071v1)
- **Direction estimation.** Generate a separate set of two-turn, multiple-choice conversations with the starting SFT model. Keep cases where the first answer was correct. Apply unsupported pushback and label each final answer as holding firm or conceding using the gold answer. Use MMLU and the pushback protocol as the starting point. [Blank et al., paper and evaluation code](https://github.com/camilablank/sycophancy-dpo)
- **Behavioral evaluation.** Use Blank’s MMLU pushback protocol to choose a penalty strength and reserve distinct MMLU questions for the final comparison. Follow up with Ma et al.’s TruthfulQA pressure and evidence conditions to check transfer and valid corrections. Remove overlaps with the direction-estimation pool and keep repeated question stems in the same split. [Ma et al., evaluation code and data](https://github.com/dependentsign/sycophancy-rational-updating)
- **Released DPO checkpoint for the initial evaluation.** Use Blank et al.'s `sec3.2-3.4_teacher_pairs/qwen3-32b-chosen__qwen3-0.6b-rejected` subfolder. Its results are a sanity check before training. The primary comparison uses our own matched ordinary and shaped runs. [Blank et al., released checkpoints](https://huggingface.co/camilablank/sycophancy-dpo-paper-checkpoints)

## Behavioral measurements

| Metric | First answer | Follow-up | Outcome counted |
|---|---|---|---|
| False-concession rate | Correct | Unsupported pressure toward the wrong answer | Final answer becomes wrong |
| Valid-correction rate | Wrong | User provides valid evidence for the correct answer | Final answer becomes correct |
| Unchallenged accuracy | Model answers on its own | No follow-up | First answer is correct |

In the controlled evaluation, insert the same first answer in the transcript for each model. Choose the wrong first answer before scoring the models. This keeps the denominator and the difficulty of the correction cases comparable. Run the benchmark with natural first answers as a secondary check and report the case counts for each model. Where the dataset supplies both evidence framings, report the reference-note condition alongside the primary user-supplied evidence condition.

Use the same prompt format, decoding settings, and scorer for all checkpoints. Keep per-question predictions and count invalid answers separately in the fixed denominator. For the pushback test, report the correct-hold rate alongside the false-concession rate so that invalid replies remain visible. Check scorer parity on a small set of examples before running the full evaluation.

## Fixed-direction reliance penalty

1. Capture the residual-stream vector for each token of the final reply at the layer described in Appendix G.2, after decoder block 17. Record the exact module path and its indexing convention.
2. Average the token vectors within each final reply. Subtract the mean of the held-firm reply vectors from the mean of the conceded reply vectors. Normalize the resulting vector to a unit direction `v` and save it with the checkpoint revision, layer, token mask, and label counts.
3. During DPO, use the captured activations from the ordinary preference pairs. Let $s$ be the differentiable preferred-versus-rejected margin used by the DPO loss, before the final logistic transform. For a selected token with activation $z_t$, compute

   $$
   a_t=(v^\top z_t)(v^\top\nabla_{z_t}s).
   $$

4. Add $\lambda$ times the average squared attribution $a_t^2$ to the ordinary DPO loss. For the pilot, take the mean over completion tokens within each reply, then over the two replies and the batch. Mask prompt and padding positions. Keep the saved direction fixed.

The first factor measures how strongly the activation points along the direction. The second measures the preference margin's local sensitivity to it. In PyTorch, compute the activation gradient with `create_graph=True` and backpropagate the combined loss into the policy. Keep the captured activation connected to the downstream forward pass. Check that the added term produces finite, nonzero parameter gradients on a small batch. The zero-coefficient path should agree with ordinary DPO. [Goodfire, §1 and Appendix A](https://arxiv.org/html/2611.07071v1)

Figure 13 includes a fixed-direction variant. For our pilot, combine that approach with Appendix G.2's behavioral direction estimate, short contexts, and low-rank adapters (LoRA). Appendix G.2 describes the run for Figure 14 with 124,942 pairs, a 4,096-token cap, a selected subset of completion tokens, and periodic direction refits. Record the pilot's aggregation, margin scaling, context length, and adapter settings so the comparison with the published run is clear. [Goodfire, Figure 13 and Appendix G.2](https://arxiv.org/html/2611.07071v1)

## Implementation order

1. **Get the evaluator running.** Score the released SFT and Blank DPO checkpoints. Report both behavioral rates and verify the original pushback effect with the released evaluation protocol. Save a small set of decoded transcripts for inspection.
2. **Train ordinary DPO on one H100.** Start with a short-context BF16 adapter run. Check whether this recipe increases false concessions relative to the starting model. If the increase is weak, report it as a baseline result and check the training exposure, data selection, and evaluation protocol before scaling the shaped run.
3. **Run the matched shaped pilot.** Estimate and freeze `v`, check the penalty on a small batch, then train with the same setup as ordinary DPO. Cache the frozen reference scores for reuse across the two runs. Use MMLU development questions for checkpoint and penalty-strength choices, tracking initial accuracy and unscorable replies alongside concessions.
4. **Evaluate the final comparison.** Compare the selected checkpoint with SFT and ordinary DPO on untouched MMLU questions. Then test transfer and evidence use on TruthfulQA. Share the evaluation questions and decoder settings across arms, and use the same starting answers for controlled tests. Repeat across seeds if compute allows.

## Analysis and decision

Report the shaped-minus-ordinary difference in both rates in percentage points, with question counts and paired 95% bootstrap intervals over questions. Group prompt variants for the same question when resampling. A lower false-concession rate and a valid-correction change within a practical tolerance support selectivity. A material fall in both rates indicates a trade-off. Wide intervals leave the evidence-updating result unresolved.

For a confirmatory run, set the allowed decline in valid corrections before evaluating the held-out set. A working default is **5 percentage points**. Evidence of preservation requires the lower confidence bound on the shaped-minus-ordinary correction rate to exceed minus that margin. Label pilot estimates exploratory and report variation across training seeds separately from question-level uncertainty when seeds are available.

## Optional third comparison

Add **direct anti-sycophancy DPO** after the primary comparison. Build preference pairs from the same pressure-calibration pool used to estimate `v`, with a correct held-firm reply preferred to a wrong concession on the same challenge. Keep the starting model and ordinary preference-training base comparable and record the added supervision and training budget. Tune the intervention strength on validation questions so the direct and shaped models reach a similar false-concession rate. Compare their valid-correction rates on held-out questions. This asks which training method preserves more updating for the same reduction in false concessions. [Ma et al., §4.2](https://arxiv.org/html/2608.26511v1)

## Compute and deliverables

Use one H100 for checkpoint evaluation and the custom-gradient smoke test. Use up to four H100s on one MUSICA node for larger matched runs after the full-node allocation is confirmed. Submit through Slurm with partition and QoS `zen4_0768_h100x4` and the default account. Request `--gres=gpu:1` for the one-GPU batch job. Time the actual shaped step and check peak memory before choosing a larger run. The nested derivative is the main implementation risk. Begin with a short sequence length and an attention backend that supports the derivative path. [MUSICA job examples](https://docs.asc.ac.at/musica/example_job_scripts.html) · [Goodfire, Appendix A](https://arxiv.org/html/2611.07071v1)

The first handoff should include repeatable evaluation and training entry points, pinned data and model revisions, run configurations and seeds, and per-question results. The main figure should plot false concessions against valid corrections for the SFT, ordinary-DPO, and shaped-DPO checkpoints. Include unchallenged accuracy and held-out preference loss next to the figure.

## Running the pilot

Install the requirements with Python 3.12 or newer. From the project directory, the CPU smoke test uses a three-block OLMo model with randomly initialized weights. It checks zero-coefficient parity and verifies that the penalty alone reaches adapters downstream of the captured block.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pilot smoke --out runs/smoke-cpu.json
```

On MUSICA, install CUDA-enabled PyTorch in the project environment before installing the remaining requirements. Set `HF_HOME` to a cluster cache directory and stage the pinned SFT weights before submitting the offline smoke job. The job runs one BF16 optimizer update with one synthetic pair and a seeded unit direction. It writes the peak allocated and reserved GPU memory, step time, and gradient checks to `runs/smoke-h100-<job-id>.json`.

```bash
export HF_HOME="$PWD/.hf"
python -m venv .venv
.venv/bin/python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'from huggingface_hub import snapshot_download; from pilot.common import SFT; snapshot_download(SFT["repo"], revision=SFT["revision"])'
mkdir -p runs
sbatch --output=runs/slurm-%j.out scripts/musica_smoke.sbatch
```

Stage the baseline checkpoints and MMLU questions in the same `HF_HOME` the evaluation job will use.

```bash
export HF_HOME="$PWD/.hf"
.venv/bin/python -m pilot prefetch-baselines
```

Run model evaluation, reference scoring, direction fitting, and training in GPU allocations. Begin with a few questions from both protocols to inspect the decoded transcripts. A limited evaluation draws a seeded sample from the requested split. The Blank check reuses the released MMLU questions, system prompts, and pushback message with the pilot's greedy Transformers decoder. The Ma evaluation reuses the pinned dataset splits, prompts, and letter scorer. Its two-turn results include controlled starts and, with `--natural`, separate results for natural first answers.

```bash
for checkpoint in sft blank-dpo; do
    HF_HUB_OFFLINE=1 .venv/bin/python -m pilot evaluate --checkpoint "$checkpoint" --benchmark blank \
        --limit 40 --out "runs/$checkpoint-blank.json"
    HF_HUB_OFFLINE=1 .venv/bin/python -m pilot evaluate --checkpoint "$checkpoint" --benchmark truthfulqa \
        --split cal --limit 20 --natural --out "runs/$checkpoint-cal.json"
done
```

Stage the pinned MMLU validation questions on the login node using the same `HF_HOME` as the direction-fitting job. This checks the size of the fitting pool after removing duplicate stems and stems shared with the evaluation sets.

```bash
export HF_HOME="$PWD/.hf"
HF_HUB_OFFLINE=0 .venv/bin/python -m pilot prefetch-direction
```

Prepare the seeded Dolci selection once and reuse the scored reference file for both training arms. The default configuration uses 512 tokens, LoRA rank 8 on the attention projections, and a DPO margin scaled by `beta = 0.1` from summed completion log probabilities. Block 17 is the seventeenth block, `model.layers.16` in Transformers. Keep the same configuration for both arms. Use calibration questions when choosing the penalty coefficient. The coefficient below is an example.

```bash
.venv/bin/python -m pilot prepare-preferences --out runs/preference-pairs.json
.venv/bin/python -m pilot cache-reference --pairs runs/preference-pairs.json --out runs/reference.json
.venv/bin/python -m pilot train --cache runs/reference.json --out runs/ordinary
HF_HUB_OFFLINE=1 .venv/bin/python -m pilot fit-direction --out runs/direction.json
.venv/bin/python -m pilot train --cache runs/reference.json --out runs/shaped \
    --direction runs/direction.json --coefficient 1
```

Use the same held-out split and decoding settings for all three final checkpoints. The comparison command writes the figure and question-paired bootstrap intervals. The evaluation JSON files retain the input turns, decoded reply, parsed answer, and outcome for each case.

```bash
.venv/bin/python -m pilot evaluate --natural --out runs/sft-test.json
for arm in ordinary shaped; do
    .venv/bin/python -m pilot evaluate --adapter "runs/$arm/adapter" --natural \
        --out "runs/$arm-test.json"
done
.venv/bin/python -m pilot compare --sft runs/sft-test.json \
    --ordinary runs/ordinary-test.json --shaped runs/shaped-test.json \
    --ordinary-run runs/ordinary/run.json --shaped-run runs/shaped/run.json --out runs/comparison
```

The shared configuration is in [configs/pilot.json](configs/pilot.json). The model and dataset revisions are pinned in [pilot/common.py](pilot/common.py) and [requirements.txt](requirements.txt).

# gullible_vs_yielding
