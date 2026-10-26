# Phase 2 — Data curation: raw vs cleaned TinyStories

**Verdict:** raw TinyStories had the lower held-out validation loss — 2.0455 vs 2.0577 nats/token for cleaned (raw − clean = -0.0122 nats/token, -0.60%): cleaning made held-out loss worse, and final perplexity rose from 7.73 to 7.83 (raw/clean ratio 0.988, 1.23% higher).

## Provenance and licensing

- **Corpus:** TinyStories (Ronen Eldan and Yuanzhi Li, 2023, arXiv:2305.07759).
- **File:** `TinyStoriesV2-GPT4-valid.txt` from the HuggingFace dataset `roneneldan/TinyStories`.
- **License:** CDLA-Sharing-1.0 (Community Data License Agreement – Sharing, Version 1.0).
- **Generation:** the corpus is synthetically generated (GPT-4), not human-authored.
- **Scope:** this experiment uses the valid split only; the raw file is split locally into train and validation, and cleaning is applied to the training split only.

## Method

**Split and cleaning scope.** The raw corpus (`data/raw/tinystories.txt`) was split into train and validation with `val_fraction = 0.1` and `seed = 1337`: 24,867 training documents and 2,763 validation documents (27,630 total). Cleaning was applied to the training split only; the validation split (2,763 documents, 2,248,723 chars) was left untouched, so both runs are scored on the same raw held-out text.

**Cleaning stages (training split).**

| Stage | Input docs | Dropped | Remaining |
|---|---:|---:|---:|
| length_filter | 24,867 | 0 | 24,867 |
| truncation_filter | 24,867 | 79 | 24,788 |
| boilerplate_filter | 24,788 | 21 | 24,767 |
| repetition_filter | 24,767 | 0 | 24,767 |
| exact_dedup | 24,767 | 0 | 24,767 |
| near_dedup | 24,767 | 0 | 24,767 |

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
| Train tokens | 6,291,959 | 6,239,776 | +52,183 |
| Chars/token | 3.207 | 3.212 | -0.005 |
| Bytes/token | 3.208 | 3.213 | -0.004 |
| Best val loss | 2.0526 | 2.0688 | -0.0162 |
| Final val loss | 2.0455 | 2.0577 | -0.0122 |
| Final perplexity | 7.73 | 7.83 | -0.10 |
| Wall time | 79.4 s | 123.2 s | -43.8 s |

The Delta column is raw − clean, matching `delta_definition` in `phase2_results.json`: `raw - clean; positive means cleaned data gave lower val loss`. For loss, perplexity, and wall time, a positive delta favors the cleaned run. Best val loss was reached at step 3,000 (raw) and step 3,000 (cleaned).

![Validation loss: raw vs cleaned](phase2_val_curve.png)

**Validation loss by eval step.**

| Step | Raw val loss | Clean val loss |
|---:|---:|---:|
| 250 | 3.4187 | 3.4225 |
| 500 | 2.9744 | 3.0028 |
| 750 | 2.7263 | 2.7596 |
| 1000 | 2.5496 | 2.5817 |
| 1250 | 2.4415 | 2.4620 |
| 1500 | 2.3323 | 2.3633 |
| 1750 | 2.2549 | 2.2700 |
| 2000 | 2.1928 | 2.2048 |
| 2250 | 2.1422 | 2.1537 |
| 2500 | 2.0982 | 2.1122 |
| 2750 | 2.0679 | 2.0859 |
| 3000 | 2.0526 | 2.0688 |

## What the numbers say

- **Removed fraction:** cleaning removed 100 of 24,867 training documents (0.40%), leaving 24,767 documents (20,039,214 chars vs 20,178,345 raw). The largest single stage was `truncation_filter`, which dropped 79 documents (0.32% of raw training docs).
- **Compression:** Cleaned text compressed better under the shared tokenizer: 3.213 bytes/token vs 3.208 for raw (+0.14%), meaning fewer tokens per byte of text.
- **Val-loss delta:** final val loss changed by -0.0122 nats/token (-0.60%) under the raw − clean convention (positive favors cleaned) — cleaned is higher (worse). This is a single-seed comparison, so there is no estimate of run-to-run evaluation noise; treat the sign as suggestive rather than statistically established.
- **Train–val gap (overfitting check):** at the final eval step (step 3,000), raw gap = +0.0434 nats/token (train 2.0092, val 2.0526) and cleaned gap = +0.1008 (train 1.9680, val 2.0688). The cleaned run has the larger gap (modest at this budget).

## What failed / caveats

- **Stages with zero effect:** `length_filter`, `repetition_filter`, `exact_dedup`, `near_dedup` dropped 0 documents; those filters had no effect on this corpus.
- **Near-duplicate detection:** 0 candidate pairs were found, so near-duplicate removal had nothing to act on (0 clusters, 0 documents removed).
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
