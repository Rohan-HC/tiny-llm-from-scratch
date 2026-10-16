# Phase 1 — From-scratch core

**Verdict:** the from-scratch stack trains end to end on TinyShakespeare: validation loss **3.536 nats/token (perplexity 34.3)** at step 1,500, below the 3.7 target, with a 940,800-parameter GPT (4 layers, 4 heads, 128 dim, block 128) trained in **58.7 s** on an RTX 3050 laptop GPU. Samples read as English-like Shakespearean dialogue.

## Setup

- **Corpus:** TinyShakespeare, tokenized with a 1024-vocab byte-level BPE learned from scratch (`data/processed/tokenizer.json`).
- **Model:** decoder-only GPT with pre-norm blocks, causal multi-head self-attention, weight tying, GPT-2 initialization — 940,800 parameters (793,344 excluding embeddings).
- **Config:** `configs/tiny.toml` — 4 layers, 4 heads, 128 dim, block 128, batch 32, 1,500 steps, AdamW with cosine schedule (lr 3e-3 → 3e-4, 50 warmup steps), weight decay 0.1, grad clip 1.0, seed 1337.
- **Reproduce:** `python -m tiny_llm.download --corpus tinyshakespeare`, `python -m tiny_llm.prepare`, `python -m tiny_llm.train --config configs/tiny.toml`, `python -m tiny_llm.generate --checkpoint checkpoints/best.pt --tokenizer data/processed/tokenizer.json --prompt "ROMEO:"`.

## Numbers

| Step | Train loss | Val loss | LR | Elapsed (s) |
|---:|---:|---:|---:|---:|
| 250 | 4.052 | 4.219 | 2.88e-3 | 9.1 |
| 500 | 3.605 | 3.915 | 2.41e-3 | 16.0 |
| 750 | 3.298 | 3.722 | 1.73e-3 | 22.1 |
| 1,000 | 3.084 | 3.608 | 1.02e-3 | 29.8 |
| 1,250 | 2.944 | 3.574 | 4.95e-4 | 49.6 |
| 1,500 | 2.859 | **3.536** | 3.00e-4 | 58.7 |

- Final validation loss **3.536 nats/token** → perplexity **34.3** (target: val loss < 3.7, perplexity < 40).
- Final train loss 2.859; the train–val gap of 0.68 nats is expected for a 940k model on a small corpus.
- Throughput: 1,500 steps × 32 sequences × 128 tokens = 6.14M tokens in 58.7 s (~105k tokens/s on the laptop GPU).

## Samples

Prompt `ROMEO:` (temperature 0.8, top-k 50, seed 1337):

> ROMEO:
> But, if I, thou, I will bess thee boy?
>
> Nurse:
> Ay, I shall be, thou tell thee, thou not now thou know'st;
> For that beauty of thy mother.
>
> ROMEO:
> Pail it

Prompt `JULIET:` (temperature 0.8, top-k 50, seed 7):

> O, then, then I speak; thou cry 'Ay:
> I do not pass it, but thyself must not.
>
> ROMEO:
> Farewell!
>
> ROMEO:
> Faith, gentle hearti

Prompt `First Citizen:` (temperature 0.8, top-k 50, seed 42):

> Hear you hence to me, sir.
>
> CORIOLANUS:
> This is the people: no; I would he had
> courtices with him.
>
> COMINIUS:
> I do we hear my

## What failed / notes

- The model is tiny (940k parameters) and trained for only 1,500 steps: local phrasing, speaker labels, and line breaks are learned, but long-range coherence and spelling degrade after a few lines ("bess", "hearti", "courtices").
- Validation loss is still improving at step 1,500 (3.608 → 3.574 → 3.536 over the last 500 steps), so the run is compute-limited rather than converged.
- The explicit attention implementation (no fused SDPA) was kept for readability and as the PyTorch baseline for the Phase 4 Triton kernel.

## Next steps

- Phase 2: clean and deduplicate a larger corpus (TinyStories) and measure the raw-vs-cleaned validation-loss delta under identical compute.
