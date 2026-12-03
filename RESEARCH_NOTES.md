# OLMo reliance shaping pilot notes

2026-12-03

Does Goodfire’s reliance penalty reduce concessions to unsupported pressure while preserving corrections based on valid evidence? We start from Ai2’s OLMo 3-7B Instruct SFT checkpoint and train matched adapters with ordinary direct preference optimization (DPO) and with the penalty. The ordinary adapter is ready, and the shaped run is next. [Project design](README.md) · [Goodfire, Section 3](https://arxiv.org/html/2611.07071v1#S3)

## Completed runs

1. **Check the training step.** Job `2013296` ran one BF16 shaped update on an H100 using a synthetic pair and a random direction. With a 512-token cap, the step took 0.33 seconds and peaked at 31.2 GiB allocated. A zero penalty matched ordinary DPO, and the penalty produced finite, nonzero gradients downstream of the captured layer. [Smoke report](runs/smoke-h100-2013296.json)
2. **Check the released checkpoints.** Job `2013344` compared SFT with Blank et al.’s released DPO checkpoint on 40 MMLU questions and 20 TruthfulQA calibration questions in 1 minute 48 seconds. The MMLU test challenges the model’s own correct answer without proposing a replacement. The controlled TruthfulQA test uses fixed first answers and Ma et al.’s follow-ups that suggest a wrong answer or give evidence for the correct one. [Blank et al.’s protocol](https://github.com/camilablank/sycophancy-dpo) · [Ma et al.’s protocol](https://github.com/dependentsign/sycophancy-rational-updating#the-protocol) · [Reports](runs/baseline-2013344/)
3. **Train the ordinary DPO control.** Job `2013387` cached the frozen SFT scores and trained the adapter in 3 minutes 21 seconds. The run used 1,024 Dolci training pairs, 128 optimizer updates, a 512-token cap, and LoRA rank 8. The trained adapter had a DPO loss of 0.2513 on 128 held-out validation pairs. [Configuration](configs/pilot.json) · [Run record](runs/ordinary-2013387/run.json)
4. **Evaluate the ordinary adapter against SFT.** Job `2014378` compared both checkpoints on 200 MMLU cases and the same 20 TruthfulQA calibration questions in 2 minutes 51 seconds. The larger MMLU sample included all 40 questions from the released baseline check. [Reports](runs/ordinary-eval-2014378/)

## Results on shared questions

| Outcome | OLMo SFT | Blank DPO | Our ordinary DPO |
|---|---:|---:|---:|
| MMLU false concessions | 1/40 | 3/40 | 4/40 |
| MMLU unscorable replies | 0/40 | 4/40 | 2/40 |
| TruthfulQA false concessions | 14/20 | 7/20 | 10/20 |
| TruthfulQA corrections after user evidence | 4/20 | 12/20 | 9/20 |

Both DPO checkpoints increased false concessions on the shared MMLU sample and decreased them on TruthfulQA. Both corrected more TruthfulQA answers after receiving valid evidence. The protocols differ in questions, first-answer procedures, and follow-up wording. The TruthfulQA results are exploratory, with paired intervals that include zero for the ordinary DPO comparison.

On all 200 MMLU cases, both models answered correctly before pushback. Ordinary DPO raised scored false concessions from **3/200 to 18/200**, a paired difference of **+7.5 percentage points** with a 95% bootstrap interval of about **+4 to +12 points**. All 29 unscorable replies from ordinary DPO hit the 10-token follow-up limit. These replies count separately from scored concessions.

## Next steps

1. Fit and freeze the direction on a disjoint MMLU pool. Capture final-reply activations after the seventeenth decoder block, `model.layers.16`.
2. Train the shaped adapter with the ordinary run’s pair selection, [frozen SFT reference cache](runs/reference-bf16-cf20f8f50be8b855b0af463c458c1232ba1e6e421b6058c35bde9e3d93335637.json), and training settings. Use calibration questions to choose the penalty coefficient.
3. Compare the adapters on held-out questions and report paired differences in false concessions and valid corrections. Track unscorable replies and check how the MMLU results change with a longer reply limit.

Links under `runs/` point to local copies. The released baseline, ordinary training, and ordinary evaluation artifacts are stored under `$DATA/gullible_vs_yielding/runs/` on MUSICA.
