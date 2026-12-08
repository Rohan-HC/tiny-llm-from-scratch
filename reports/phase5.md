# Phase 5 — Evals: measuring what the model can and can't do

**Verdict:** perplexity 7.83 (95% CI 7.66–8.00); name-extraction accuracy 96.3% (95% CI 94.2%–98.2%) vs 1.5% majority baseline; judge score 3.79/5.00 (95% CI 3.66–3.91, judge backend: rubric, LLM judge unavailable — deterministic rubric fallback); next-token ECE 0.008 and task ECE 0.026 — within the < 0.1 ECE target; top failures: truncated (35), off_topic (25); seed sweep (3 seeds): perplexity 7.75 ± 0.11, ECE 0.007 ± 0.001, judge score 3.70 ± 0.08.

## Perplexity

**Method.** The base model is evaluated on held-out validation tokens from the cleaned TinyStories split in non-overlapping blocks of 128 tokens, batched as 32 × 128 tokens per batch (50 batches, 204,800 tokens total). Perplexity is `exp(mean cross-entropy loss)` in nats/token; the confidence interval is a percentile bootstrap over per-batch losses with 2,000 resamples.

| Metric | Value | 95% CI |
|---|---:|---:|
| Loss (nats/token) | 2.0573 | 2.0362–2.0794 |
| Perplexity | 7.83 | 7.66–8.00 |
| Tokens evaluated | 204,800 | — |
| Batches | 50 (32 × 128) | — |

## Name-extraction task

**Method.** What is the name of the character? The task contains 2,792 training and 327 evaluation examples (153 unique eval names). The model generates the answer greedily and the extracted name is compared by exact match; target loss and perplexity are computed on the answer tokens.

**Model:** kind `lora`, adapter `checkpoints/phase3/lora/adapter.pt`, 65,536 trainable parameters.

| Metric | Value |
|---|---:|
| Accuracy | 96.3% |
| 95% CI | 94.2%–98.2% |
| Correct / examples | 315 / 327 |
| Target loss | 0.1039 |
| Target perplexity | 1.11 |
| Majority baseline accuracy | 1.5% |
| Baseline accuracy | 0.0% |
| Eval examples | 327 |
| Train examples | 2,792 |
| Unique eval names | 153 |

**Lift over majority baseline:** +94.8 percentage points.

## Generation and LLM judge

**Method.** 16 prompts were continued with sampling (up to 48 new tokens, temperature 0.80, top-k 50, top-p 0.95) using sampling seeds [1337, 1338, 1339]. Each continuation is scored 1–5 by a judge on several quality dimensions; the judge score is the mean across all judged generations and dimensions, with a bootstrap confidence interval over generations.

**Judge backend:** deterministic rubric (`rubric`) — the LLM judge was unavailable: no valid LLM judge API key configured; deterministic rubric judge used. Scores come from the deterministic rubric fallback rather than an LLM judge.

**Judge score:** 3.79 / 5.00 (95% CI 3.66–3.91, n = 48, 2,000 bootstrap resamples).

**Dimension means.**

| Dimension | Mean score |
|---|---:|
| coherence | 2.81 |
| completeness | 3.02 |
| creativity | 4.32 |
| grammar | 4.99 |

**Sample generations.**

| Prompt | Continuation | Score | Rationale |
|---|---|---:|---|
| One day, a girl named Ann went to the store with her mom. | She liked to play with her big, blue ball. She loved to play with her ball, but… | 3.29 | ends mid-sentence; no keyword overlap with prompt |
| One day, a little girl named Sue went outside to play. | She liked to play with her ball, and sleep all day. She had a great day in her… | 3.75 | ends mid-sentence |
| Once upon a time, there was a messy kitchen. | He loved to play with his friends, and sing a big ball. One day, the kitchen wa… | 3.88 | ends mid-sentence |
| Once upon a time, there was a furry cat named Fluffy. | Fluffy loved to play with his friends. They would run and jump together, the bi… | 3.82 | ends mid-sentence |
| One day, a brave boy named Tim went on a walk. | He liked to play with his big, red ball. He loved to play with his ball, but he… | 3.23 | ends mid-sentence; no keyword overlap with prompt |
| One sunny day, Tom and Sam went to play. | They liked to play with sack, and laugh. They ran to the park and the zoo were… | 3.77 | ends mid-sentence |
| One day, an elderly man was walking down the street when he… | He was very happy and waiting for his day. The old man was so proud of himself… | 3.52 | ends mid-sentence; no keyword overlap with prompt |
| Mom and Dad were very excited. | He asked her mom, "Mom, can we get a same too circle in the distant pieces!". S… | 3.62 | ends mid-sentence; no keyword overlap with prompt |

_Showing first 8 of 48 generations._

## Calibration

**Next-token calibration.**

| Metric | Value |
|---|---:|
| ECE | 0.008 |
| MCE | 0.024 |
| Mean confidence | 0.514 |
| Top-1 accuracy | 0.522 |
| NLL | 2.0264 |
| Tokens | 50,000 |
| Bins | 10 |

**Next-token reliability bins.**

| Bin | Confidence range | Count | Accuracy | Confidence | Gap |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00–0.10 | 1,804 | 0.077 | 0.077 | +0.000 |
| 2 | 0.10–0.20 | 6,267 | 0.158 | 0.153 | +0.005 |
| 3 | 0.20–0.30 | 7,061 | 0.255 | 0.249 | +0.005 |
| 4 | 0.30–0.40 | 6,473 | 0.356 | 0.349 | +0.007 |
| 5 | 0.40–0.50 | 5,290 | 0.452 | 0.450 | +0.002 |
| 6 | 0.50–0.60 | 4,224 | 0.561 | 0.548 | +0.013 |
| 7 | 0.60–0.70 | 3,671 | 0.651 | 0.650 | +0.001 |
| 8 | 0.70–0.80 | 3,466 | 0.772 | 0.748 | +0.024 |
| 9 | 0.80–0.90 | 3,594 | 0.869 | 0.852 | +0.017 |
| 10 | 0.90–1.00 | 8,150 | 0.970 | 0.963 | +0.007 |

**Task calibration.**

| Metric | Value |
|---|---:|
| ECE | 0.026 |
| MCE | 0.556 |
| Mean confidence | 0.960 |
| Accuracy | 0.963 |
| Examples | 327 |
| Bins | 10 |

**Task reliability bins.**

| Bin | Confidence range | Count | Accuracy | Confidence | Gap |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00–0.10 | 4 | 0.000 | 0.055 | +0.055 |
| 2 | 0.10–0.20 | 0 | 0.000 | 0.000 | +0.000 |
| 3 | 0.20–0.30 | 1 | 0.000 | 0.271 | +0.271 |
| 4 | 0.30–0.40 | 2 | 0.000 | 0.352 | +0.352 |
| 5 | 0.40–0.50 | 2 | 0.000 | 0.456 | +0.456 |
| 6 | 0.50–0.60 | 2 | 0.000 | 0.556 | +0.556 |
| 7 | 0.60–0.70 | 2 | 1.000 | 0.691 | +0.309 |
| 8 | 0.70–0.80 | 2 | 0.500 | 0.750 | +0.250 |
| 9 | 0.80–0.90 | 8 | 1.000 | 0.869 | +0.131 |
| 10 | 0.90–1.00 | 304 | 1.000 | 0.990 | +0.010 |

![Calibration reliability diagram](phase5_calibration.png)

## Failure taxonomy

**Failure rates:** Name task: 12 / 327 failures (3.7%); Generation: 42 / 48 failures (87.5%); Combined: 54 / 375 failures (14.4%).

**How categories are assigned.** Name-task failures are classified deterministically from the prediction (empty, repetition, partial match, truncation, non-name output, wrong name). Generation failures are heuristic flags: `truncated` means the continuation stopped mid-sentence at the token budget, `off_topic` means it shares no content word with the prompt, `repetition` flags repeated n-grams, and `low_judge_score`/`incoherent` reflect the judge score and surface-form heuristics. A generation can be flagged while still scoring reasonably on the rubric.

**Name-task failures.**

| Category | Count | Rate | Example |
|---|---:|---:|---|
| wrong_name | 10 | 3.1% | prompt: made everyone feel scared. Hurricane wanted to make friends, but nobody would accept it bec… |
| partial_match | 2 | 0.6% | prompt: One day, a dog named Chewy loved to chew on things. Question: What is the name of the chara… |

**Generation failures.**

| Category | Count | Rate | Example |
|---|---:|---:|---|
| truncated | 35 | 72.9% | prompt: One day, a girl named Ann went to the store with her mom. → She liked to play with her big,… |
| off_topic | 25 | 52.1% | prompt: One day, a girl named Ann went to the store with her mom. → She liked to play with her big,… |

![Failure taxonomy category counts](phase5_failures.png)

## Seed variance

**Method.** The same eval suite was run on checkpoints trained from 3 seeds (1337, 1338, 1339) for up to 3,000 training steps each. The table reports per-seed metrics and the mean, standard deviation, and 95% confidence interval across seeds.

**Per-seed metrics.**

| Seed | Checkpoint | Perplexity | Accuracy | ECE | Judge score |
|---:|---|---:|---:|---:|---:|
| 1,337 | `checkpoints/phase5/seed_1337/best.pt` | 7.83 | — | 0.008 | 3.61 |
| 1,338 | `checkpoints/phase5/seed_1338/best.pt` | 7.80 | — | 0.006 | 3.77 |
| 1,339 | `checkpoints/phase5/seed_1339/best.pt` | 7.62 | — | 0.007 | 3.71 |

**Across-seed summary.**

| Metric | Mean | Std | 95% CI | N |
|---|---:|---:|---:|---:|
| Perplexity | 7.75 | 0.11 | 7.47–8.03 | 3 |
| ECE | 0.007 | 0.001 | 0.005–0.009 | 3 |
| Judge score | 3.70 | 0.08 | 3.50–3.90 | 3 |

![Seed variance across seeds](phase5_seeds.png)

## What failed / caveats

- **LLM judge unavailable:** no valid LLM judge API key configured; deterministic rubric judge used. Generation scores come from the deterministic rubric judge (`rubric`), which is reproducible but does not capture semantic quality as well as an LLM judge.
- **Small sample sizes:** metrics are estimated from 327 name-task examples, 16 generation prompts, 50,000 next-token predictions; bootstrap confidence intervals are correspondingly wide and do not capture training-seed variance.
- **Seed sweep budget:** 3 seed(s) were trained for at most 3,000 training steps each, so seed variance reflects short runs rather than fully converged models.
- **Tiny model:** the evaluated model is tiny (940,800 parameters, ~940k), so absolute quality, calibration, and failure modes may not transfer to larger models.
- **Single dataset:** all evals use cleaned TinyStories and one synthetic name-extraction task, so results may not generalize to other domains or task formats.

## Next steps

- **Keep calibration honest:** re-measure ECE on harder tasks and after any fine-tuning, and try temperature scaling if it drifts above 0.1.
- **Add an LLM judge:** wire up an LLM judge backend and measure its agreement with the deterministic rubric so generation quality is scored semantically as well as mechanically.
- **More seeds and longer runs:** expand the seed sweep to more seeds and full training budgets to tighten the variance estimates.
- **Harder and broader evals:** add tasks beyond name extraction (story continuation, multiple-choice, arithmetic) and evaluate on held-out TinyStories splits with longer contexts.
- **Scale up:** repeat the eval suite on a larger checkpoint to see whether accuracy, calibration, and failure modes improve with scale.
