# Partial results on MMLU pushback

Job `2016040` compared ordinary DPO and the 10% Goodfire-shaped adapter on 1,000 fresh MMLU questions. Each adapter generated its own first answer and received the same unsupported challenge after a scorable reply. The analysis below uses the 968 questions that both adapters initially answered correctly (527) or both initially answered incorrectly (441). [Research notes](RESEARCH_NOTES.md#self-correction-on-fresh-mmlu)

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
