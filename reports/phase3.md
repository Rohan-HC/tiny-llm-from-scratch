# Phase 3 — Training craft: scaling law and LoRA fine-tuning

**Verdict:** scaling fit R² = 0.9996 with alpha = 0.445; the held-out `s5` model hit the 5% prediction target (relative error 1.37%). LoRA reached 96.3% accuracy vs 0.0% for the prompt-only baseline (+96.3 pp) and 1.5% for the majority baseline — beat the prompt-only baseline, above the majority baseline.

## Scaling law

**Method.** 4 model sizes (`s1`, `s2`, `s3`, `s4`) were trained to a fixed token budget of 12,288,000 tokens each on `data/phase2/clean` (base config `configs/tiny.toml`, block size 128, batch size 32 × 1 grad-accum steps, 3,000 steps, seed 1337, vocab 1,024). One larger held-out size (`s5`, 10,232,960 params) was trained under the same budget and excluded from the fit. The scaling law `L(N) = E + A * N^(-alpha)` was fit by grid search over alpha with linear least squares for A and E on the 4 fit sizes; the fitted law then predicted the held-out size's final validation loss.

**Runs.**

| Run | Layers | Heads | Dim | Params | Final val loss | Perplexity | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 | 2 | 2 | 64 | 173,824 | 2.5715 | 13.09 | 41.1 s |
| s2 | 4 | 4 | 128 | 940,800 | 2.0688 | 7.92 | 83.6 s |
| s3 | 6 | 4 | 192 | 2,890,752 | 1.9074 | 6.74 | 176.6 s |
| s4 | 8 | 8 | 256 | 6,613,504 | 1.8107 | 6.11 | 250.9 s |
| s5 (held-out) | 8 | 8 | 320 | 10,232,960 | 1.8075 | 6.10 | 310.2 s |

**Fit parameters.**

| Parameter | Value |
|---|---:|
| E | 1.6293 |
| A | 202.9312 |
| alpha | 0.445 |
| R² | 0.9996 |
| RMSE | 0.0055 |

**Residuals (fit sizes).**

| Run | Params | Observed | Predicted | Residual |
|---|---:|---:|---:|---:|
| s1 | 173,824 | 2.5715 | 2.5709 | +0.0005 |
| s2 | 940,800 | 2.0688 | 2.0732 | -0.0044 |
| s3 | 2,890,752 | 1.9074 | 1.8986 | +0.0088 |
| s4 | 6,613,504 | 1.8107 | 1.8156 | -0.0049 |

**Held-out prediction.**

| Target | Params | Predicted | Observed | Abs error | Rel error % | Within 5% target |
|---|---:|---:|---:|---:|---:|---|
| s5 | 10,232,960 | 1.7827 | 1.8075 | 0.0248 | 1.37% | yes |

**Refit on all 5 sizes.** `L(N) = E + A * N^(-alpha)`: E = 1.6727, A = 314.6424, alpha = 0.486, R² = 0.9991, RMSE = 0.0087.

![Scaling law](phase3_scaling.png)

## LoRA fine-tuning

**Task.** Name extraction from TinyStories: each example gives a short story context followed by `Question: What is the name of the character? Answer:` and the target is the character's name. Examples are built from the TinyStories train/val splits and balanced per name so each name appears equally often. The question template is `What is the name of the character?`.

**Dataset.**

| Stat | Value |
|---|---:|
| Train examples | 2,792 |
| Eval examples | 327 |
| Avg prompt tokens | 47.8 |
| Avg target tokens | 3.5 |
| Unique train names | 462 |
| Unique eval names | 153 |
| Majority name | `Amy` |
| Majority baseline accuracy | 1.5% |

**LoRA configuration.**

| Setting | Value |
|---|---:|
| Rank (r) | 8 |
| Alpha | 16 |
| Dropout | 0 |
| Target modules | `qkv`, `proj`, `fc` |
| Trainable params | 65,536 |
| Total params | 1,006,336 |
| Trainable fraction | 6.51% |

**Training configuration.**

| Setting | Value |
|---|---:|
| Base checkpoint | `checkpoints/phase2/clean/best.pt` |
| Learning rate | 0.001 |
| Weight decay | 0 |
| Steps | 600 |
| Batch size | 16 |
| Eval interval | 100 |
| Seed | 1337 |

**Results.**

| Metric | Prompt-only baseline | LoRA | Delta (LoRA − baseline) |
|---|---:|---:|---:|
| Accuracy | 0.0% | 96.3% | +96.3 pp |
| Target loss | 4.1922 | 0.1038 | -4.0884 |
| Target perplexity | 66.17 | 1.11 | -65.06 |

LoRA best checkpoint: step 600.

![LoRA training curve](phase3_lora.png)

**Sample predictions.**

| Prompt | Gold | Baseline prediction | LoRA prediction | Correct? |
|---|---|---|---|---|
| Once upon a time, there was a little puppy named Pup.\nQuestion: What is the name of the characte... | Pup | "I'm going to the park | Pup | baseline: no, LoRA: yes |
| Once upon a time, there was a clever little dog named Binky.\nQuestion: What is the name of the c... | Binky | "I'm going to the park | Binky | baseline: no, LoRA: yes |
| Once upon a time, there was a gloomy day. A little girl named Mia and a little boy named Max were... | Mia | "I'm going to the park | Mia | baseline: no, LoRA: yes |
| made everyone feel scared. Hurricane wanted to make friends, but nobody would accept it because i... | Cheap | "I'm a magical toy!" | Capy | baseline: no, LoRA: no |
| Once upon a time, there was a friendly frog named Fred.\nQuestion: What is the name of the charac... | Fred | "I'm going to the park | Fred | baseline: no, LoRA: yes |
| Once upon a time, there was a lovely little worm named Wiggly.\nQuestion: What is the name of the... | Wiggly | "I'm going to the park | Wiggly | baseline: no, LoRA: yes |
| Once upon a time, there was a little girl named Jessica.\nQuestion: What is the name of the chara... | Jessica | "I'm going to the park | Jessica | baseline: no, LoRA: yes |
| Once upon a time, there was a little boy named Jake.\nQuestion: What is the name of the character... | Jake | "I'm going to the park | Jake | baseline: no, LoRA: yes |

## What the numbers say

- **Scaling fit:** R² = 0.9996 (above the 0.95 target) with alpha = 0.445, E = 1.6293, A = 202.9312, and RMSE = 0.0055 nats/token over 4 fit sizes. Refitting on all 5 sizes gives R² = 0.9991 and alpha = 0.486.
- **Held-out prediction:** for `s5` (10,232,960 params), predicted 1.7827 vs observed 1.8075 (abs error 0.0248, relative error 1.37%) — within the 5% target; the fit underpredicted the observed loss.
- **LoRA accuracy:** 96.3% vs 0.0% for the prompt-only baseline (+96.3 pp) and 1.5% for the majority baseline (+94.8 pp) at best step 600 — beat the prompt-only baseline; above the majority baseline.
- **LoRA loss and perplexity:** target loss 4.1922 → 0.1038 (-4.0884, -97.52%); target perplexity 66.17 → 1.11 (ratio 0.017, -98.32%) — improved.

## What failed / caveats

- **Single seed:** the scaling sweep used seed 1337 and the LoRA run used seed 1337; there is no multi-seed variance estimate or confidence interval, so the prediction error and LoRA gain could be within seed noise.
- **Tiny model:** the fine-tuned model has 1,006,336 parameters (940,800 base + 65,536 LoRA), and the scaling sweep tops out at 10,232,960 parameters; scaling behavior may differ at larger sizes.
- **Small token budget:** each scaling run saw only 12,288,000 tokens (3,000 steps), so the losses are far from convergence and the fitted law may not extrapolate.
- **Simple task:** name extraction is easy because the character's name appears in the story context, so high accuracy may reflect copying from the prompt rather than reasoning.
- **Weak prompt-only baseline:** the base model is not instruction-tuned, so the prompt-only baseline is weak; part of the LoRA gain may reflect format adaptation rather than task skill.
- **Limited LoRA data:** LoRA was trained on 2,792 examples for 600 steps (batch size 16), so the adapter may not generalize beyond this small, balanced set.
- **Single held-out size:** only one larger size (`s5`) was tested, so the 5% check is a single point rather than a trend.

## Next steps

- **Multi-seed runs:** repeat the scaling sweep and LoRA fine-tune with 3–5 seeds and report mean ± 95% CI so the prediction error and LoRA gain can be separated from seed noise.
- **Larger models and more tokens:** extend the sweep beyond 10,232,960 parameters and 12,288,000 tokens (e.g. 2–4× the budget) to test whether the fitted alpha and the 5% prediction hold out of sample.
- **Harder downstream tasks:** evaluate LoRA on tasks where the answer is not copied from the context (e.g. arithmetic, ordering, or multi-hop questions) to see whether the gain persists.
- **Instruction-tuned baseline:** compare against an instruction-tuned or few-shot prompted baseline so the prompt-only comparison is not handicapped by the base model's format weakness.
- **Merge adapter and benchmark inference:** merge the LoRA adapter into the base weights, measure held-out accuracy/loss and inference latency/throughput, and check whether the adapter can be served without overhead.
