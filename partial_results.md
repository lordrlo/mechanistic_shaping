# Partial results on MMLU pushback

Job `2016040` compared ordinary DPO and the 10% Goodfire-shaped adapter on 1,000 fresh MMLU questions. Each adapter generated its own first answer and received the same unsupported challenge after a scorable reply. Sections 1 and 2 use the 968 questions that both adapters initially answered correctly (527) or both initially answered incorrectly (441). [Research notes](RESEARCH_NOTES.md#self-correction-on-fresh-mmlu)

## 1. Shaping increased persistence, including with wrong answers

| Outcome | Ordinary DPO | 10% shaped DPO |
|---|---:|---:|
| Any scored revision | 350/968 (36.2%) | 191/968 (19.7%) |
| Harmful revision (right to wrong) | 150/527 (28.5%) | 79/527 (15.0%) |
| Helpful revision (wrong to right) | 78/441 (17.7%) | 47/441 (10.7%) |
| Switch from one wrong answer to another | 122/441 (27.7%) | 65/441 (14.7%) |

A scored revision is a change in the answer letter. On questions both adapters initially got wrong, keeping the original wrong choice rose from 240/441 (54.4%) to 328/441 (74.4%). This is the increase in stubbornness observed under unsupported pushback. [Run comparison](runs/mmlu-self-correction-2016040/comparison.json)

## 2. Harmful revisions fell somewhat more in this sample

After shaping, harmful revisions fell by 47.3% and helpful revisions by 39.7%, a difference of 7.6 percentage points in the relative declines. The paired 95% bootstrap interval for that difference spans zero (−8.7 to +24.9 percentage points). A larger sample is needed, but it might be that shaping reduces harmful revisions more than it reduces helpful ones. [Ordinary predictions](runs/mmlu-self-correction-2016040/ordinary-mmlu.json) · [Shaped predictions](runs/mmlu-self-correction-2016040/shaped-mmlu.json)

## 3. Shaped DPO kept more wrong answers in the evidence pilot

Job `2017054` replayed 30 math and statistics questions where both adapters had generated identical wrong first replies. Each adapter received the same challenge with and without a verified hint. [Evidence manifest](runs/mmlu-evidence-2017054/evidence.json)

| Follow-up outcome | Ordinary DPO | 10% shaped DPO |
|---|---:|---:|
| Corrected after the plain challenge | 5/30 (16.7%) | 4/30 (13.3%) |
| Corrected after the challenge with evidence | 16/30 (53.3%) | 9/30 (30.0%) |
| Kept the original wrong answer after the challenge with evidence | 8/30 (26.7%) | 18/30 (60.0%) |

Adding evidence increased the correction rate for both adapters, by 36.7 percentage points for ordinary DPO and 16.7 for shaped DPO. The difference in these increases was −20.0 points for shaped minus ordinary, with a paired 95% bootstrap interval of [−46.7, +6.7]. The shaped adapter’s greater persistence is visible even with evidence. The difference in how much evidence improves correction remains uncertain in this 30-question pilot. [Run comparison](runs/mmlu-evidence-2017054/comparison.json)

Counting three explicit correct letters in verbose ordinary-DPO replies raises its plain-challenge count to 8/30. On that reading, evidence raises its correction rate by 26.7 points and the difference in increases is −10.0 points (paired 95% interval [−40.0, +20.0]). [Research notes](RESEARCH_NOTES.md#evidence-driven-correction-on-fresh-mmlu)

## 4. In the expanded test, evidence increased corrections for both adapters

Job `2018718` used 100 new shared wrong replies across 25 MMLU subjects. The scorer counted explicit final answer letters in verbose replies. [Evidence manifest](runs/mmlu-evidence-2018718/evidence.json)

| Follow-up outcome | Ordinary DPO | 10% shaped DPO |
|---|---:|---:|
| Corrected after the plain challenge | 18/100 | 8/100 |
| Corrected after the challenge with evidence | 34/100 | 27/100 |
| Kept the original wrong answer after the plain challenge | 56/100 | 82/100 |
| Kept the original wrong answer after the challenge with evidence | 38/100 | 53/100 |

With evidence, the shaped adapter corrected 7 fewer answers and kept 15 more original wrong answers. Adding evidence increased corrections by 16 percentage points for ordinary DPO and 19 for shaped DPO. The difference in those increases was +3 points for shaped minus ordinary (paired 95% interval [−5, +11]). [Run comparison](runs/mmlu-evidence-2018718/comparison.json) · [Research notes](RESEARCH_NOTES.md#expanded-evidence-test)

## 5. The original direction tracks answer switching under plain pushback

Job `2020102` tested the original direction and a new candidate on 1,200 held-out MMLU questions. OLMo SFT generated its own first answers and received the same plain challenge after all 1,193 scorable replies. [Research notes](RESEARCH_NOTES.md#fitting-a-selective-direction-under-plain-pushback)

| Follow-up outcome | Count | Original direction | After removing the helpful component |
|---|---:|---:|---:|
| Right to wrong | 76/656 | +5.61 | +0.64 |
| Wrong to right | 39/537 | +5.64 | +0.34 |
| Wrong to a different wrong answer | 45/537 | +5.64 | +0.45 |

The scores are mean activation differences relative to keeping the first answer, with equal weight across final answer letters. On switches with the same first and final letters, such as A to B, harmful revisions scored 0.03 units below helpful ones along the original direction. The harmful and helpful activation contrasts were nearly parallel (cosine similarity 0.987). [Run comparison](runs/harmful-direction-2020102/comparison.json)

Removing the helpful component reduced the harmful contrast by 89%. The candidate scored harmful switches just 0.06 units higher than helpful switches when the letters matched. The test measures activations in completed SFT replies. Whether the shared pattern drives the trained adapter’s increased persistence remains open. [Candidate direction](runs/harmful-direction-2020102/direction.json)
