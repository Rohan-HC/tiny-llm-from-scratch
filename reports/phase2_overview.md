# Phase 2 — Data curation: overview

Phase 2 asked whether cleaning the training corpus moves held-out loss under identical compute. We built a six-stage cleaning pipeline (normalization, length, truncation, boilerplate, repetition, exact dedup, MinHash/LSH near dedup), a controlled experiment harness that trains raw and cleaned models with the same tokenizer, seed, steps, and validation set, and a report generator. We then ran three arms on TinyStories (`TinyStoriesV2-GPT4-valid.txt`, CDLA-Sharing-1.0): the real corpus, and two noise-injection ablations that add controlled junk to the training split so the pipeline has something to remove.

## Headline results

All arms: 940,800-parameter GPT (`configs/tiny.toml`), 3,000 steps × 4,096 tokens = **12,288,000 tokens seen**, seed 1337, shared untouched validation set (2,763 docs, 703,630 tokens), final eval over 204,800 tokens. Delta is raw − clean, so a positive delta favors cleaning.

| Arm | Docs removed | Raw val loss | Clean val loss | Delta (nats/token) | Raw ppl → Clean ppl |
|---|---:|---:|---:|---:|---:|
| Real corpus (no injected noise) | 100 (0.40%) | 2.0455 | 2.0577 | **−0.0122 (−0.60%)** | 7.73 → 7.83 |
| Noise ablation, 10% injected | 2,587 (9.46%) | 2.0390 | 2.0355 | **+0.0035 (+0.17%)** | 7.68 → 7.66 |
| Noise ablation, 50% injected | 12,534 (33.60%) | 2.0532 | 2.0341 | **+0.0192 (+0.93%)** | 7.79 → 7.65 |

## What the numbers say

- **The real TinyStories valid split is already clean.** Cleaning removed 100 of 24,867 training documents (0.40%): 79 truncated endings and 21 boilerplate hits. Exact dedup, near dedup, length, and repetition filters found nothing to remove (0 candidate pairs, 0 duplicates). Cleaning did not improve held-out loss — the cleaned run was 0.0122 nats/token (0.60%) worse, which is within single-seed noise.
- **The pipeline recovers injected noise almost perfectly.** At 10% noise it removed 2,587 docs (all 2,487 injected noise docs plus the 100 originally dirty docs) and returned exactly 24,767 clean docs. At 50% noise it removed 12,534 docs (33.6%) and again returned 24,767 docs. Every stage fired as designed: truncation, boilerplate, repetition, exact dedup (744 / 3,716 drops), and near dedup (497 / 2,476 drops).
- **Downstream, the effect is small at this scale.** +0.0035 nats/token (+0.17%) at 10% noise is indistinguishable from noise; +0.0192 nats/token (+0.93%, perplexity 7.79 → 7.65) at 50% noise is a real but modest gain. The model is small (940k params) and sees only ~2 epochs of the corpus, so wasted capacity on junk costs little; expect larger effects with more epochs or parameters.
- **Tokenizer compression barely changes.** Bytes/token: 3.208 raw vs 3.213 cleaned on the real corpus; 3.226 vs 3.207 at 50% noise. Removing junk slightly improves compression, as expected.

## What failed / caveats

- **Keyword filters misfire on children's stories.** The first boilerplate list included `cookie`, which dropped 362 legitimate stories about cookies. We removed it; boilerplate drops fell from 383 to 21. Keyword blocklists need corpus-specific review.
- **Near-dedup threshold 0.8 found nothing on the real corpus.** A more sensitive probe (256 hashes, 64 bands × 4 rows) found a maximum exact Jaccard of 0.094 between candidate pairs, so the corpus genuinely has no near-duplicates at 0.8 with 5-word shingles. The noise ablation confirms the implementation works when duplicates exist.
- **Single seed, single corpus, small model.** Every delta is one seed (1337); there are no confidence intervals. The validation set is raw held-out text, not cleaned. Wall-clock times varied with machine load and are not a quality signal.
- **Cleaning an already-clean corpus can hurt slightly.** Removing 0.4% of docs reduced training data without removing meaningful noise, and the cleaned run showed a larger train–val gap (0.10 vs 0.04 nats/token).

## Reproduce

```bash
PYTHONPATH=src python -m tiny_llm.download tinystories
PYTHONPATH=src python -m tiny_llm.clean --input data/raw/tinystories.txt --out-dir data/cleaned
PYTHONPATH=src python -m tiny_llm.experiment --cleaned-dir data/cleaned --max-steps 3000 --eval-batches 50
PYTHONPATH=src python -m tiny_llm.report

# noise-injection ablation (10% and 50%)
PYTHONPATH=src python -m tiny_llm.corrupt --cleaned-dir data/cleaned --out-dir data/corrupted --noise-rate 0.10
PYTHONPATH=src python -m tiny_llm.experiment --cleaned-dir data/corrupted --work-dir data/phase2_noisy --out-dir checkpoints/phase2_noisy --results reports/phase2_noisy_results.json --max-steps 3000 --eval-batches 50
PYTHONPATH=src python -m tiny_llm.report --results reports/phase2_noisy_results.json --cleaning-report data/corrupted/cleaning_report.json --out reports/phase2_noise_ablation.md --chart reports/phase2_noise_val_curve.png
```

## Files

- [phase2.md](phase2.md) — full report for the real corpus ([chart](phase2_val_curve.png), [results JSON](phase2_results.json))
- [phase2_noise_ablation.md](phase2_noise_ablation.md) — 10% noise ablation ([chart](phase2_noise_val_curve.png), [results JSON](phase2_noisy_results.json))
- [phase2_noise_ablation_50.md](phase2_noise_ablation_50.md) — 50% noise ablation ([chart](phase2_noise50_val_curve.png), [results JSON](phase2_noisy50_results.json))
- `data/cleaned/cleaning_report.json`, `data/corrupted/cleaning_report.json`, `data/corrupted_50/cleaning_report.json` — stage-by-stage cleaning counts (gitignored artifacts)

## Next steps

- Multi-seed runs (3–5 seeds) with confidence intervals to separate the cleaning effect from seed noise.
- A cleaned validation set in addition to the raw one, to measure whether cleaning helps on clean held-out text specifically.
- Larger model / longer training (more epochs) to test whether the data-quality effect grows with scale.
- Per-corpus tokenizers (trained separately on raw and cleaned) to compare against the shared-tokenizer design.
- Extend to the full TinyStories training split or a noisier real-world corpus where cleaning has more to remove.
