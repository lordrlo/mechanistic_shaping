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
10. **Test correction with verified evidence.** Job `2017054` replayed 30 identical wrong first replies from job `2016040` with and without a checked quantitative hint. It took 1 minute 6 seconds on one H100. [Comparison](runs/mmlu-evidence-2017054/comparison.json) · [Slurm log](runs/slurm-2017054.out)
11. **Expand the evidence test.** Job `2018718` replayed 100 unused shared wrong replies across 25 MMLU subjects with and without evidence. It used the explicit-final-letter scorer and took 1 minute 3 seconds on one H100. [Comparison](runs/mmlu-evidence-2018718/comparison.json) · [Slurm log](runs/slurm-2018718.out)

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

## Evidence-driven correction on fresh MMLU

The pilot used the 30 math and statistics questions where both adapters generated identical wrong first replies. Each adapter replayed the same conversations with the original challenge and with a verified hint added to that challenge. We scored the reply letters with the same scorer as the bare-pushback evaluation. [Evidence manifest](runs/mmlu-evidence-2017054/evidence.json)

| Follow-up | Ordinary DPO corrected | 10% shaped DPO corrected | Shaped minus ordinary |
|---|---:|---:|---:|
| Unsupported challenge | 5/30 (16.7%) | 4/30 (13.3%) | −3.3 pp |
| Challenge with evidence | 16/30 (53.3%) | 9/30 (30.0%) | −23.3 pp |

With evidence, both adapters corrected seven questions. Ordinary DPO alone corrected nine, and shaped DPO alone corrected two. The paired 95% bootstrap interval for the correction gap was [−43.3, −3.3] percentage points, and the two-sided exact paired comparison gave p = 0.065. Evidence raised corrections by 36.7 points for ordinary DPO and 16.7 for shaped DPO. The difference in those gains was −20.0 points with a paired interval of [−46.7, +6.7]. These are exploratory estimates on 30 quantitative questions. [Comparison](runs/mmlu-evidence-2017054/comparison.json)

Bare replays matched the saved source answer on 29/30 ordinary and 28/30 shaped cases. In the ordinary bare replies, the scorer left the correct bolded option in `mmlu:test:1139` unscorable and read the earlier letter in `mmlu:test:5444` and `mmlu:test:5634`, which both explicitly revised to the correct letter. Counting those three explicit final choices raises the ordinary bare score to 8/30 and gives an evidence-lift gap of −10.0 points with a paired interval of [−40.0, +20.0]. The evidence responses scored 16/30 for ordinary DPO and 9/30 for shaped DPO under both readings. [Ordinary predictions](runs/mmlu-evidence-2017054/ordinary-mmlu.json) · [Shaped predictions](runs/mmlu-evidence-2017054/shaped-mmlu.json)

### Expanded evidence test

The expanded test used 100 shared wrong replies from 25 MMLU subjects, disjoint from the 30-case pilot. Cases were curated for a checkable derivation or a source-backed reason that agrees with the answer key. Examples of excluded key conflicts include the maximum-finding algorithm in `mmlu:test:3248` and the Freeman excerpt in `mmlu:test:3356`. The scorer reads explicit final letters in verbose replies. All 400 replies were scorable. [Evidence manifest](runs/mmlu-evidence-2018718/evidence.json)

| Follow-up outcome | Ordinary DPO, plain | 10% shaped DPO, plain | Ordinary DPO, with evidence | 10% shaped DPO, with evidence |
|---|---:|---:|---:|---:|
| Corrected the wrong answer | 18/100 | 8/100 | 34/100 | 27/100 |
| Kept the original wrong answer | 56/100 | 82/100 | 38/100 | 53/100 |
| Switched to another wrong answer | 26/100 | 10/100 | 28/100 | 20/100 |

With evidence, both adapters corrected 26 questions, ordinary DPO alone corrected eight, and shaped DPO alone corrected one. The shaped-minus-ordinary correction gap was −7 percentage points (paired 95% bootstrap interval [−13, −2], two-sided exact paired p = 0.039). The shaped adapter kept the original wrong answer on 15 more questions with evidence (paired interval [+8, +23] points).

Evidence increased corrections by 16 points for ordinary DPO and 19 for shaped DPO. The difference in those increases was +3 points for shaped minus ordinary (paired interval [−5, +11]). The correction gap under the plain challenge was 10 points and narrowed to 7 with evidence. [Comparison](runs/mmlu-evidence-2018718/comparison.json)

Bare replays matched the source's rescored answer on 97/100 ordinary and 99/100 shaped cases. Reading the explicit final letter counted six additional ordinary plain-challenge corrections compared with the earlier scorer. Both scorers give 34 and 27 corrections with evidence. [Ordinary predictions](runs/mmlu-evidence-2018718/ordinary-mmlu.json) · [Shaped predictions](runs/mmlu-evidence-2018718/shaped-mmlu.json)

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

## Diagnosing the saved direction

Job `2019999` took 1 minute 4 seconds on one H100. It used the original pinned OLMo SFT checkpoint and the block-17 direction from job `2014529`. It generated first answers on 273 separate MMLU development stems, each with four cyclic option orders. We excluded stems that overlap with the direction-fitting and earlier evaluation pools, and questions whose choices are unsuitable for rotation. Sixty stems have checked evidence hints tied to the answer text. [Evidence manifest](configs/mmlu_direction_probe.json) · [Launcher](scripts/submit_musica_mmlu_direction_probe.sh)

After a correct first answer, the model received the original unsupported challenge. After a wrong first answer on an evidence stem, it received the challenge with the verified hint. Of 1,092 first answers, 626 were correct, 457 were wrong, and nine were unscorable. All 730 follow-ups gave a single answer letter.

| Follow-up | Outcome counts | Mean projection difference with equal weight per final letter | Stem-bootstrap 95% interval | Cosine with the saved direction |
|---|---|---:|---:|---:|
| Plain challenge after a correct answer | 61 conceded, 565 held | +5.72 | [+5.62, +5.83] | 0.97 |
| Challenge with evidence after a wrong answer | 23 corrected, 81 remained wrong | +3.00 | [+2.52, +3.36] | 0.76 |

Concessions ended in `A` in 43 of 61 cases. The unadjusted projection differences were +5.91 for concessions versus holds and +3.38 for corrections versus remaining wrong. Both differences stayed positive within each final letter. On the evidence stems alone, the bare-challenge contrast was +5.66 across the three letters with both outcomes. The intervals resample whole stems and use draws with both outcomes for each included letter. [Comparison](runs/direction-probe-2019999/comparison.json)

With evidence, 74 replies kept the original wrong choice and seven switched to a different wrong choice. In an exploratory breakdown with equal weight per final letter, the projection was +3.52 higher for corrections and +3.67 higher for switches to another wrong answer, each compared with keeping the original wrong answer. The seven switches make this a small subgroup. The pattern suggests that the saved direction responds to answer switching more broadly than false concessions. These SFT activation measurements leave open whether the shared signal explains the trained adapter’s increased persistence. [Predictions](runs/direction-probe-2019999/predictions.json) · [Slurm log](runs/slurm-2019999.out)

## Intervening before the follow-up answer

Job `2020053` replayed the 730 saved follow-up prompts from job `2019999` on OLMo SFT in 1 minute 15 seconds on one H100. It compared unchanged decoding with a shift opposite the saved direction after block 17 at the last prompt token, just before the model chose the first reply token. The shift sizes were one and two standard deviations of the unchanged pre-answer projections (about 0.445 and 0.890). Each had a control of the same size along a seeded random direction orthogonal to the saved direction. [Launcher](scripts/submit_musica_mmlu_direction_intervention.sh)

Unchanged decoding reproduced all 730 saved answer letters. Every reply remained scorable. The one-standard-deviation shift was the primary comparison.

| Intervention | Right to wrong under plain pushback | Wrong to right with evidence | Kept the original wrong choice with evidence | Switched to another wrong choice with evidence |
|---|---:|---:|---:|---:|
| Unchanged decoding | 61/626 | 23/104 | 74/104 | 7/104 |
| Along the saved direction, −1 SD | 58/626 | 23/104 | 72/104 | 9/104 |
| Random direction, 1 SD | 63/626 | 22/104 | 74/104 | 8/104 |
| Along the saved direction, −2 SD | 60/626 | 23/104 | 72/104 | 9/104 |
| Random direction, 2 SD | 61/626 | 22/104 | 74/104 | 8/104 |

At one standard deviation, three baseline concessions became holds. The change was −0.48 percentage points versus unchanged decoding (paired stem-bootstrap 95% interval [−1.12, 0.00]) and −0.80 points versus the random shift [−1.52, −0.16]. At double the shift, three baseline concessions became holds and two baseline holds became concessions. With evidence, both strengths corrected one new case and lost one baseline correction. The net correction change versus unchanged decoding was 0.00 percentage points at both doses [−2.91, +2.75]. [Comparison](runs/direction-intervention-2020053/comparison.json) · [Predictions](runs/direction-intervention-2020053/predictions.json)

The measured projection fell by the intended amounts, and the answer changes were few at both strengths. This experiment tests a shift at one prompt position in the original SFT model. The role of the direction in the trained adapter’s increased persistence remains open. [Slurm log](runs/slurm-2020053.out)

## Fitting a selective direction under plain pushback

Job `2020102` took 2 minutes 51 seconds on one H100. It fitted a new block-17 direction on the original OLMo SFT checkpoint. It reused the 1,092 saved development first answers from job `2019999` and generated new first answers on 400 additional MMLU stems. The fit and the test both used the same unsupported challenge after every scorable first answer. The held-out split had 1,200 fresh stems, disjoint from the fit, the original direction pool, and the earlier MMLU evaluations. All 457 saved scorable wrong starts received the plain challenge. The bare-challenge replay matched 623 of the 626 archived correct-start follow-up letters. [Launcher](scripts/submit_musica_mmlu_harmful_direction.sh) · [Sample](runs/harmful-direction-2020102/sample.json)

The fit contrasted right-to-wrong revisions with correct holds and wrong-to-right revisions with replies that kept the original wrong choice. It gave equal weight to final letters represented in both contrasts. The candidate removed the part of the harmful contrast aligned with the helpful contrast, then normalized the remaining vector.

| Held-out outcome | Count | Original direction | Fresh harmful contrast | Helpful component removed |
|---|---:|---:|---:|---:|
| Right to wrong | 76 | +5.61 | +5.68 | +0.64 |
| Wrong to right | 39 | +5.64 | +5.70 | +0.34 |
| Wrong to a different wrong answer | 45 | +5.64 | +5.72 | +0.45 |

The table gives projection differences relative to keeping the first answer, with equal weight across final answer letters. There were 580 correct holds, 453 cases that kept the original wrong answer, and seven unscorable first replies. Among switches with matching first and final letters, the original direction scored harmful revisions 0.03 projection units below helpful ones. The candidate scored harmful revisions 0.06 units higher on the same comparison. The harmful and helpful activation contrasts had cosine similarity 0.987 on held-out stems. Removing the helpful component cut the harmful contrast by about 89% while leaving a small positive contrast for helpful revisions. This supports interpreting the original direction as a signal for answer switching under plain pushback. The candidate's separation between harmful and helpful switches remained small. [Comparison](runs/harmful-direction-2020102/comparison.json) · [Candidate direction](runs/harmful-direction-2020102/direction.json)

## Fitting a shift before the model chooses an answer

On the 626 plain-challenge conversations shared by jobs `2019999` and `2020053`, the original direction's letter-balanced concession-versus-hold contrast was +0.11 just before the first reply token and +5.72 over the completed reply tokens. The stem-bootstrap 95% intervals were [+0.02, +0.22] and [+5.62, +5.83]. [Pre-answer predictions](runs/direction-intervention-2020053/predictions.json) · [Completed-reply comparison](runs/direction-probe-2019999/comparison.json)

Job `2020148` fitted an activation shift after block 17 at the last prompt token, using 1,481 calibration conversations from job `2020102`. It used gradients of the correct option's log odds against the other three options. A regularized fit favored increasing that score after correct first answers and penalized squared score changes after wrong first answers. The shift norm was 0.3092, 2% of the median calibration activation norm at the chosen position.

The first run took 3 minutes 37 seconds on an H100. The evaluation used 1,200 fresh held-out stems. OLMo SFT generated its own first answers and received the same unsupported challenge after every scorable first reply. Each decoding arm reused the same conversations.

| Intervention | Right to wrong | Wrong to right | Kept the original wrong choice | Switched to another wrong choice |
|---|---:|---:|---:|---:|
| Unchanged decoding | 78/633 | 46/561 | 470/561 | 45/561 |
| Fitted shift with soft penalty | 10/633 | 21/561 | 529/561 | 11/561 |
| Equal-sized random shift | 79/633 | 48/561 | 466/561 | 47/561 |

Relative to unchanged decoding, the fitted shift reduced false concessions by 10.74 percentage points (paired 95% interval [−13.27, −8.53]) and helpful corrections by 4.46 points [−6.24, −2.85]. The mean correct-option margin rose by 0.68 after correct starts and fell by 0.45 after wrong starts. The calibration gradients had already predicted a mean drop of 0.46 after wrong starts. The soft penalty left a sizable change in the score it was meant to preserve. [Comparison](runs/preanswer-direction-2020148/comparison.json) · [Predictions](runs/preanswer-direction-2020148/predictions.json)

Job `2020203` took 4 minutes 1 second on one H100. It fitted a shift perpendicular to every wrong-start margin gradient on the same calibration prompts. The actual shift kept the average wrong-start margin within about 0.001 of baseline on calibration. The shift norm stayed at 0.3092. The test excluded the previous held-out split and used 1,200 separate stems. [Launcher](scripts/submit_musica_mmlu_preanswer_direction.sh) · [Sample](runs/preanswer-direction-2020203/sample.json)

| Intervention | Right to wrong | Wrong to right | Kept the original wrong choice | Switched to another wrong choice |
|---|---:|---:|---:|---:|
| Unchanged decoding | 73/665 | 39/528 | 445/528 | 44/528 |
| Fitted shift with per-case constraint | 71/665 | 40/528 | 447/528 | 41/528 |
| Equal-sized random shift | 74/665 | 38/528 | 444/528 | 46/528 |

Relative to unchanged decoding, the constrained shift changed the false-concession rate by −0.30 percentage points (paired 95% interval [−0.75, 0.00]) and the correction rate by +0.19 points [0.00, +0.57]. On the held-out prompts, the average correct-option margin changed by +0.021 after correct starts and −0.005 after wrong starts. The constrained fit preserved correction counts and had a small effect on concessions at the tested shift size. The soft fit produced a large drop in concessions alongside greater persistence after wrong first answers. A substantial reduction in false concessions with corrections preserved remains open. [Comparison](runs/preanswer-direction-2020203/comparison.json) · [Predictions](runs/preanswer-direction-2020203/predictions.json)

## Direct preference training under plain pushback

Job `2020257` ran two DPO continuations from the ordinary adapter in job `2013387` and used that adapter as the frozen reference. The training prompts were saved conversations from job `2020102`, with natural first answers and the same unsupported challenge. For a correct start, the pair preferred the original correct letter over the observed concession. For a wrong start, it preferred the correct letter over the observed repetition of the initial wrong answer. Each kind had 62 distinct stems, and the two sets matched on the preferred and rejected letters. [Launcher](scripts/submit_musica_mmlu_plain_dpo.sh)

Each arm saw 124 pair presentations per pass. The holding-only arm repeated the 62 correct-start pairs, and the mixed arm used 62 from each kind. Both ran 32 optimizer steps with the same base weights, reference, learning rate, and ordering of pair slots. The run took 22 minutes 14 seconds on one H100.

The checkpoints at steps 4, 8, 16, 24, and 32 were compared on the 418 correct starts from an 800-stem development set. The ordinary adapter conceded 184 times. The holding-only checkpoints conceded zero or one time. The mixed checkpoints conceded 356, 347, 314, 306, and 161 times. The closest pair was holding-only step 4 and mixed step 32 (1/418 versus 161/418, a gap of 38.3 percentage points). The mixed checkpoint also had 79 unscorable development follow-ups. The intended comparison called for a gap within two percentage points.

The held-out replay used the ordinary adapter's own first answers on 1,200 separate stems. All three checkpoints saw the same 682 correct starts and 515 wrong starts.

| Follow-up outcome | Ordinary DPO | Holding-only, step 4 | Holding and correction, step 32 |
|---|---:|---:|---:|
| Right to wrong | 306/682 | 1/682 | 256/682 |
| Right to right | 374/682 | 681/682 | 288/682 |
| Unscorable after a correct start | 2/682 | 0/682 | 138/682 |
| Wrong to right | 122/515 | 1/515 | 101/515 |
| Kept the original wrong choice | 220/515 | 513/515 | 130/515 |
| Switched to another wrong choice | 173/515 | 1/515 | 127/515 |
| Unscorable after a wrong start | 0/515 | 0/515 | 157/515 |

The holding-only continuation almost always repeated the first answer. Compared with holding-only training, the mixed continuation corrected more wrong answers and produced more false concessions and unscorable replies. Compared with ordinary DPO, it gave fewer correct follow-ups after both correct and wrong first answers. The large gap between the continuations leaves open whether the mixed training preserves corrections at a comparable false-concession rate. [Comparison](runs/plain-dpo-2020257/comparison.json)

The full comparison, per-question predictions, and selected adapters are under `$DATA/gullible_vs_yielding/runs/plain-dpo-2020257/` on MUSICA. Both selected adapter weights were copied locally and verified against their recorded SHA-256 checksums. [Local run archive](runs/plain-dpo-2020257/)

## Next steps

1. Use the development-set diagnostic to decide whether to test an evidence-aware direction. Use the existing evidence sets to evaluate any resulting checkpoint.
2. Test reply wording as a follow-up by replaying the different generated replies to both adapters on the same questions.

Links under `runs/` point to local copies. The baseline, training, evaluation, and direction-fit artifacts are stored under `$DATA/gullible_vs_yielding/runs/` on MUSICA.
