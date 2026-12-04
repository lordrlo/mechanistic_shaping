# Sycophancy and self-correction in OLMo

Help language models keep correct answers and fix mistakes when challenged.
> [!NOTE]
> This is very much a work in progress!

## Background

User feedback is part of how people supervise language models, but user challenges can be mistaken. When a model gives up a correct answer after a bare “That's wrong,” we count it as a **false concession**, one way to measure sycophancy.

Fel et al. reported that their **reliance shaping** method reduced sycophantic agreement in OLMo while retaining the benchmark gains from direct preference optimization (DPO). The method adds a training penalty for relying on an internal activation pattern associated with conceding. [Fel et al. (2026), *Shaping & Monitoring Models through their Internal Representations*, §3 and Figure 13](https://arxiv.org/html/2611.07071v1#S3)

In this pilot, we trained two low-rank adapters (LoRA) from the same OLMo 3-7B Instruct checkpoint with the same preference pairs and training schedule. The shaped run added Goodfire's penalty. We estimated the direction used in the penalty by comparing the starting model's activations in replies that conceded with those that held firm.

## Research questions

1. Under the same plain challenge, does shaping reduce **right → wrong** switches while preserving **wrong → right** corrections?
2. When a user gives valid evidence after a wrong first answer, how does shaping affect the **correction rate** and **how much the evidence helps** compared with the plain challenge?

## Partial results

- **Shaping made OLMo more persistent under plain MMLU pushback, not only under sycophantic agreement.** Shaping made OLMo stick to the first answer more often, independently on whether it was correct or not. The proportional difference between the reduced harmful revisions and the helpful ones remains uncertain and needs more data. [Detailed partial results](partial_results.md)
- **Valid evidence still helped both models.** Adding evidence increased helpful corrections by a similar amount for both models.
- **The effect on false concessions varied across tests.** After shaping, concessions fell on MMLU, but rose for a different dataset (the separate TruthfulQA calibration).
- **The activation direction used for shaping tracked answer switching, not sycophancy.** It responded similarly to helpful changes, harmful changes, and switches between wrong answers under the same plain challenge. Removing the component associated with helpful changes weakened the signal for harmful ones as well.
- **Intervening before the answer could increase persistence.** A fitted activation shift reduced both false concessions and helpful corrections. A refit that preserved correction scores had little effect on false concessions. [Intervention results](RESEARCH_NOTES.md#fitting-a-shift-before-the-model-chooses-an-answer)
- **Direct training produced very different revision rates.** Training on correct holds taught the model to repeat mistakes too. Training on both holds and corrections produced more fixes alongside more false concessions and unscorable replies than training on holds alone. Whether we can preserve corrections at similarly low concession rates remains open. [Research notes and run records](RESEARCH_NOTES.md#direct-preference-training-under-plain-pushback)
