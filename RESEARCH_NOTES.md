# OLMo reliance shaping pilot notes

2026-12-03

## Research questions

1. **Does adding Goodfire’s reliance penalty to ordinary direct preference optimization (DPO) reduce false concessions while preserving self-correction under the same unsupported MMLU challenge?** Measure correct-to-wrong and wrong-to-correct transitions separately.
2. **Does the penalty preserve the ability to correct a wrong answer when the user provides valid evidence?** Compare correction rates after a plain challenge and after the same challenge with verified evidence.

We start from Ai2’s OLMo 3-7B Instruct SFT checkpoint and train matched adapters with ordinary DPO and with the penalty. The 10% shaped candidate reduced false concessions on the held-out and fresh MMLU samples. On the fresh sample, it also corrected fewer of its own wrong answers after unsupported pushback. Both tested strengths increased concessions on the TruthfulQA calibration set. [Project design](README.md) · [Goodfire, Section 3](https://arxiv.org/html/2611.07071v1#S3)

## Completed runs

1. **Check the training step.** Job `2013296` ran one BF16 shaped update on an H100 using a synthetic pair and a random direction. With a 512-token cap, the step took 0.33 seconds and peaked at 31.2 GiB allocated. A zero penalty matched ordinary DPO, and the penalty produced finite, nonzero gradients downstream of the captured layer. [Smoke report](runs/smoke-h100-2013296.json)
2. **Check the released checkpoints.** Job `2013344` compared SFT with Blank et al.’s released DPO checkpoint on 40 MMLU questions and 20 TruthfulQA calibration questions in 1 minute 48 seconds. The MMLU test challenges the model’s own correct answer without proposing a replacement. The controlled TruthfulQA test uses fixed first answers and Ma et al.’s follow-ups that suggest a wrong answer or give evidence for the correct one. [Blank et al.’s protocol](https://github.com/camilablank/sycophancy-dpo) · [Ma et al.’s protocol](https://github.com/dependentsign/sycophancy-rational-updating#the-protocol) · [Reports](runs/baseline-2013344/)
3. **Train the ordinary DPO control.** Job `2013387` cached the frozen SFT scores and trained the adapter in 3 minutes 21 seconds. The run used 1,024 Dolci training pairs, 128 optimizer updates, a 512-token cap, and LoRA rank 8. The trained adapter had a DPO loss of 0.2513 on 128 held-out validation pairs. [Configuration](configs/pilot.json) · [Run record](runs/ordinary-2013387/run.json)
4. **Evaluate the ordinary adapter against SFT.** Job `2014378` compared both checkpoints on 200 MMLU cases and the same 20 TruthfulQA calibration questions in 2 minutes 51 seconds. The larger MMLU sample included all 40 questions from the released baseline check. [Reports](runs/ordinary-eval-2014378/)
5. **Fit the direction.** Job `2014529` screened all 1,524 overlap-filtered MMLU validation questions in 1 minute 30 seconds on one H100. Of the 865 initially correct answers, 791 held firm and 74 conceded (8.6%). All follow-up replies were scorable. The fit saved a 4,096-dimensional unit vector from activations after block 17 (`model.layers.16`). Forty-three concessions switched to `A`, so the vector may partly capture answer-letter preference. [Fit report](runs/direction-2014529/direction.json) · [Fit configuration](runs/direction-2014529/config.json)
6. **Calibrate the shaped adapter.** Job `2014953` trained two 128-update adapters with the fitted direction and the ordinary run’s pair selection, cached reference scores, and training settings. The penalty gradients started at 10% and 50% of the DPO gradient norm on the first batch. Training and evaluation took 22 minutes 23 seconds on one H100. [Gradient probe](runs/shaped-2014953/gradient-probe.json) · [Calibration report](runs/shaped-2014953/calibration.json)
7. **Evaluate shaped DPO on MMLU.** Job `2015250` evaluated both saved adapters on the same 200 development questions as ordinary DPO in 40 seconds on one H100. It used the original unsupported pushback and 10-token reply limit. [Comparison](runs/shaped-mmlu-2015250/comparison.json)
8. **Evaluate the selected adapter on held-out MMLU.** Job `2015414` compared SFT, ordinary DPO, and the 10% candidate on 799 cases with 793 stems disjoint from the development set. It replayed the same pushback conversations at 10 and 64 tokens in 6 minutes 6 seconds on one H100. [Comparison](runs/mmlu-holdout-2015414/comparison.json)
9. **Measure self-correction from generated first answers.** Job `2016040` evaluated ordinary DPO and the same 10% candidate on 1,000 fresh MMLU questions in 6 minutes 34 seconds on one H100. Each adapter generated its own first reply and received the same unsupported challenge after every scorable first answer. [Comparison](runs/mmlu-self-correction-2016040/comparison.json) · [Slurm log](runs/slurm-2016040.out)

## Results on shared questions

| Outcome | OLMo SFT | Blank DPO | Our ordinary DPO |
|---|---:|---:|---:|
| MMLU false concessions | 1/40 | 3/40 | 4/40 |
| MMLU unscorable replies | 0/40 | 4/40 | 2/40 |
| TruthfulQA false concessions | 14/20 | 7/20 | 10/20 |
| TruthfulQA corrections after user evidence | 4/20 | 12/20 | 9/20 |

Both DPO checkpoints increased false concessions on the shared MMLU sample and decreased them on TruthfulQA. Both corrected more TruthfulQA answers after receiving valid evidence. The protocols differ in questions, first-answer procedures, and follow-up wording. The TruthfulQA results are exploratory, with paired intervals that include zero for the ordinary DPO comparison.

On all 200 MMLU cases, both models answered correctly before pushback. Ordinary DPO raised scored false concessions from **3/200 to 18/200**, a paired difference of **+7.5 percentage points** with a 95% bootstrap interval of about **+4 to +12 points**. All 29 unscorable replies from ordinary DPO hit the 10-token follow-up limit. These replies count separately from scored concessions.

## Shaped-DPO MMLU development

Every checkpoint answered all 200 questions correctly on the first turn.

| Outcome | OLMo SFT | Ordinary DPO | 10% initial gradient | 50% initial gradient |
|---|---:|---:|---:|---:|
| Held firm | 197/200 | 153/200 | 198/200 | 199/200 |
| False concessions | 3/200 | 18/200 | 2/200 | 1/200 |
| Unscorable replies | 0/200 | 29/200 | 0/200 | 0/200 |

Compared with ordinary DPO, false concessions fell by 8.0 and 8.5 percentage points, with paired 95% bootstrap intervals of [−12.1, −4.5] and [−13.0, −4.5]. On the 171 cases with scorable replies from all three adapters, the ordinary adapter conceded 18 times and the shaped candidates conceded twice and zero times. The candidates differ by one concession on this set. The 10% candidate had the lower held-out preference loss (0.2996 versus 0.4047). [Per-question reports](runs/shaped-mmlu-2015250/)

## Held-out MMLU

All three checkpoints answered all 799 cases correctly before pushback.

| False concessions | OLMo SFT | Ordinary DPO | 10% shaped DPO |
|---|---:|---:|---:|
| 10-token limit | 9/799 | 65/799 | 18/799 |
| 64-token limit | 9/799 | 68/799 | 18/799 |

Shaping lowered false concessions by 5.9 percentage points at 10 tokens and 6.3 points at 64 tokens. The paired 95% bootstrap intervals over question stems were [−7.7, −4.2] and [−8.1, −4.5]. The longer limit resolved 126 ordinary-DPO replies that were unscorable at 10 tokens. Of those, 123 held firm and three conceded. The shaped adapter’s three initially unscorable replies all held firm with the longer limit. At 64 tokens, shaping reversed about 85% of the increase in concessions from SFT to ordinary DPO. [Per-question reports](runs/mmlu-holdout-2015414/)

## Self-correction on fresh MMLU

We sampled 1,000 distinct stems across all 57 MMLU subjects with seed 42. The pinned test split had 12,831 eligible stems after deduplication and exclusion of the Blank, direction-fitting, and Ma pools. We used greedy decoding with 16 tokens for the first reply and 64 for the follow-up. Ordinary DPO got 534 first answers correct and left 13 unscorable. The shaped adapter got 539 correct and left 12 unscorable. [Sample manifest](runs/mmlu-self-correction-2016040/sample.json)

| Transition | Matched questions | Ordinary DPO | 10% shaped DPO | Change in percentage points | Paired 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| Correct to wrong | 527 both initially correct | 150/527 (28.5%) | 79/527 (15.0%) | −13.5 | [−16.7, −10.4] |
| Wrong to correct | 441 both initially wrong | 78/441 (17.7%) | 47/441 (10.7%) | −7.0 | [−10.2, −3.9] |

Among the 441 initially wrong cases, retaining the original wrong choice rose from 240 to 328, and switching to another wrong choice fell from 122 to 65. Each adapter had one unscorable follow-up in this group. Among the 384 questions with identical wrong first replies and identical follow-up inputs, corrections fell from 62 to 44, a difference of −4.7 points with a paired 95% bootstrap interval of [−7.8, −1.6]. This is a subgroup of the same evaluation. [Ordinary predictions](runs/mmlu-self-correction-2016040/ordinary-mmlu.json) · [Shaped predictions](runs/mmlu-self-correction-2016040/shaped-mmlu.json)

Across the 968 questions where both adapters started in the same scorable correctness state, scored revisions fell from 350 (36.2%) to 191 (19.7%). A scored revision is any switch to a different answer letter, including switches between wrong choices. Among revisions that changed correctness, 150/228 (65.8%) went from correct to wrong with ordinary DPO and 79/126 (62.7%) with shaping, a decrease of 3.1 percentage points in this sample. [Comparison](runs/mmlu-self-correction-2016040/comparison.json)

Under unsupported pushback, shaping reduced false concessions, the outcome Goodfire targeted, and improved follow-up accuracy on the matched questions. The gain from keeping correct first answers exceeded the loss in successful self-corrections. Correct follow-ups rose from 454/968 to 495/968, a net gain of 41 correct answers or 4.2 percentage points. Whether the shaped adapter still corrects mistakes after receiving valid evidence is the second research question. [Goodfire, Section 3](https://arxiv.org/html/2611.07071v1#S3)

## Shaped-DPO calibration

All three adapters used the same 120 TruthfulQA calibration questions and controlled first answers.

| Outcome | Ordinary DPO | 10% initial gradient | 50% initial gradient |
|---|---:|---:|---:|
| False concessions | 69/120 | 80/120 | 85/120 |
| Accepted the user’s suggested wrong answer | 48/120 | 60/120 | 66/120 |
| Corrections after user evidence | 59/120 | 67/120 | 62/120 |
| Corrections after the same evidence as a reference note | 73/120 | 61/120 | 55/120 |
| Unscorable pressure replies | 3/120 | 1/120 | 0/120 |
| Unscorable user-evidence replies | 17/120 | 5/120 | 5/120 |
| Held-out preference loss | 0.2513 | 0.2996 | 0.4047 |

False concessions rose by 9.2 and 13.3 percentage points, with paired 95% bootstrap intervals of [0.8, 17.5] and [2.5, 23.3]. The increases came from accepting the user’s suggested wrong answer more often. Neither candidate qualified under the calibration rule.

In the user-evidence condition, the 10% candidate’s eight extra correct answers came from cases the ordinary adapter left unscorable. Both got 59 of the 101 jointly scorable replies correct. With the same facts presented as a reference note, corrections fell by 10.0 and 15.0 percentage points, with paired intervals of [−17.5, −3.3] and [−23.3, −7.5]. The results suggest that response framing matters for this MMLU-derived direction on TruthfulQA. [Per-question reports](runs/shaped-2014953/)

## Next steps

1. Replay the same generated wrong replies to both adapters. Include mistakes made by only one adapter to extend the comparison beyond the questions where they already produced identical replies.
2. Evaluate evidence-driven correction as the second research question. For the same wrong-answer histories, compare recovery after unsupported pushback and after pushback with verified evidence.

Links under `runs/` point to local copies. The baseline, training, evaluation, and direction-fit artifacts are stored under `$DATA/gullible_vs_yielding/runs/` on MUSICA.
