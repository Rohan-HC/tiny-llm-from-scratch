# Phase 2 — Data curation: raw vs cleaned TinyStories

**Verdict:** cleaned TinyStories had the lower held-out validation loss — 2.0355 vs 2.0390 nats/token for raw (raw − clean = +0.0035 nats/token, +0.17%), and final perplexity fell from 7.68 to 7.66 (raw/clean ratio 1.004, 0.35% lower).

## Provenance and licensing

- **Corpus:** TinyStories (Ronen Eldan and Yuanzhi Li, 2023, arXiv:2305.07759).
- **File:** `TinyStoriesV2-GPT4-valid.txt` from the HuggingFace dataset `roneneldan/TinyStories`.
- **License:** CDLA-Sharing-1.0 (Community Data License Agreement – Sharing, Version 1.0).
- **Generation:** the corpus is synthetically generated (GPT-4), not human-authored.
- **Scope:** this experiment uses the valid split only; the raw file is split locally into train and validation, and cleaning is applied to the training split only.

## Method

**Split and cleaning scope.** The raw corpus (`data/cleaned`) was split into train and validation with `val_fraction = 0.1` and `seed = 1337`: 27,354 training documents (raw + injected noise) and 2,763 validation documents (30,117 total). Cleaning was applied to the training split only; the validation split (2,763 documents, 2,248,723 chars) was left untouched, so both runs are scored on the same raw held-out text.

**Noise-injection ablation.** This run is a controlled ablation: 2,487 synthetic noise documents (10.0% of the raw training split — exact duplicates, near-duplicates, boilerplate, truncated stories, and repetitive text) were injected into the raw training split before cleaning. The validation split is the same untouched held-out split, so the comparison isolates how well cleaning recovers the injected noise.

**Cleaning stages (training split).**

| Stage | Input docs | Dropped | Remaining |
|---|---:|---:|---:|
| length_filter | 27,354 | 0 | 27,354 |
| truncation_filter | 27,354 | 455 | 26,899 |
| boilerplate_filter | 26,899 | 518 | 26,381 |
| repetition_filter | 26,381 | 373 | 26,008 |
| exact_dedup | 26,008 | 744 | 25,264 |
| near_dedup | 25,264 | 497 | 24,767 |

**Cleaning parameters.**

| Parameter | Value |
|---|---:|
| min_words | 30 |
| max_words | 1000 |
| near_dup_threshold | 0.8 |
| shingle_size | 5 |
| num_hashes | 128 |
| bands | 16 |
| rows | 8 |

**Tokenizer and training controls.** One byte-level BPE tokenizer (`vocab_size = 1,024`) was trained on the raw training split and reused for both runs, so token counts and losses are directly comparable. Both runs used the same model config (`configs/tiny.toml`: 4 layers, 4 heads, 128 embedding dim, block size 128, dropout 0.0, tie_weights True), the same seed (1337), the same number of steps (3,000), and the same number of tokens seen (12,288,000). Identical-compute checks: `same_seed = True`, `same_steps = True`, `same_val_set = True`.

**Evaluation protocol.** Validation loss is the mean cross-entropy over 50 batches × 32 sequences × 128 tokens = 204,800 tokens, evaluated every 250 steps. Final metrics are reported at step 3,000.

## Results

| Metric | Raw | Cleaned | Delta (raw − clean) |
|---|---:|---:|---:|
| Train tokens | 6,851,228 | 6,241,350 | +609,878 |
| Chars/token | 3.211 | 3.211 | +0.000 |
| Bytes/token | 3.212 | 3.212 | +0.000 |
| Best val loss | 2.0350 | 2.0325 | +0.0025 |
| Final val loss | 2.0390 | 2.0355 | +0.0035 |
| Final perplexity | 7.68 | 7.66 | +0.03 |
| Wall time | 86.2 s | 133.7 s | -47.5 s |

The Delta column is raw − clean, matching `delta_definition` in `phase2_results.json`: `raw - clean; positive means cleaned data gave lower val loss`. For loss, perplexity, and wall time, a positive delta favors the cleaned run. Best val loss was reached at step 3,000 (raw) and step 3,000 (cleaned).

![Validation loss: raw vs cleaned](phase2_noise_val_curve.png)

**Validation loss by eval step.**

| Step | Raw val loss | Clean val loss |
|---:|---:|---:|
| 250 | 3.4073 | 3.4095 |
| 500 | 2.9552 | 2.9642 |
| 750 | 2.7030 | 2.7089 |
| 1000 | 2.5333 | 2.5354 |
| 1250 | 2.4130 | 2.4083 |
| 1500 | 2.3114 | 2.3136 |
| 1750 | 2.2355 | 2.2378 |
| 2000 | 2.1790 | 2.1686 |
| 2250 | 2.1219 | 2.1211 |
| 2500 | 2.0817 | 2.0802 |
| 2750 | 2.0503 | 2.0512 |
| 3000 | 2.0350 | 2.0325 |

## What the numbers say

- **Removed fraction:** cleaning removed 2,587 of 27,354 training documents (9.46%), leaving 24,767 documents (20,039,611 chars vs 21,998,563 raw). The largest single stage was `exact_dedup`, which dropped 744 documents (2.72% of raw training docs).
- **Compression:** Cleaned text compressed worse under the shared tokenizer: 3.212 bytes/token vs 3.212 for raw (-0.00%), meaning more tokens per byte of text.
- **Val-loss delta:** final val loss changed by +0.0035 nats/token (+0.17%) under the raw − clean convention (positive favors cleaned) — cleaned is lower (better). This is a single-seed comparison, so there is no estimate of run-to-run evaluation noise; treat the sign as suggestive rather than statistically established.
- **Train–val gap (overfitting check):** at the final eval step (step 3,000), raw gap = +0.0470 nats/token (train 1.9880, val 2.0350) and cleaned gap = +0.0343 (train 1.9982, val 2.0325). Both gaps are small, so neither run shows meaningful overfitting at this budget.

## What failed / caveats

- **Stages with zero effect:** `length_filter` dropped 0 documents; that filter had no effect on this corpus.
- **Near-duplicate detection:** 504 candidate pairs yielded 504 duplicate pairs (100.00%) in 490 clusters, removing 497 documents.
- **Single seed:** both runs use seed 1337; there is no multi-seed variance estimate or confidence interval, so the delta could be within seed noise.
- **Single corpus:** only TinyStories (`TinyStoriesV2-GPT4-valid.txt`) is evaluated; the result may not transfer to other corpora or domains.
- **Raw validation set:** the validation split is drawn from the raw corpus and is not cleaned, so both runs are scored on raw held-out text; performance on a cleaned validation set is not measured.
- **Small model and short budget:** 4 layers, 4 heads, 128-dim, block size 128, 3,000 steps and 12,288,000 tokens seen; the effect may differ at larger scale or longer training.

## Next steps

- **Multi-seed confidence intervals:** repeat both 3,000-step runs with at least 3–5 seeds and report mean ± 95% CI (or a bootstrap CI) on final val loss to separate the cleaning effect from seed noise.
- **Cleaned validation set:** build a held-out validation split cleaned with the same pipeline (or a separately curated clean set) and compare both models on clean and raw validation text.
- **Larger model / longer training:** rerun the comparison with a larger config (more layers or width) and a longer token budget than 12,288,000 tokens to see whether the delta grows or shrinks with scale.
- **Per-corpus tokenizers:** train separate BPE tokenizers on the raw and cleaned training splits and compare compression (bytes/token) and downstream loss against the shared tokenizer used here.
- **Extend the corpus:** add the TinyStories training split or another licensed corpus to test whether the cleaning effect generalizes beyond this single valid split.
