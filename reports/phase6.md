# Phase 6 — Interpretability: finding a circuit in a tiny GPT

**Verdict:** copying advantage +17.1 pp (95% CI +15.2 to +19.1 pp) on 128 held-out sentences (clean 54.2% [95% CI 51.9%–56.6%] vs corrupt 37.1% [95% CI 35.0%–39.3%]); top induction heads L2H3 (0.142), L3H3 (0.171); top previous-token heads L0H1 (0.353), L0H3 (0.290); patching the clean residual into the corrupt run at first-copy positions recovers 0.83 of the gap after block 0; second-copy patching peaks at 1.00 after block 3; candidate-set ablation cuts copying advantage from +17.1 pp to +8.5 pp (95% CI +7.1 to +10.0 pp) (Δ -8.6 pp) versus +15.5 pp (95% CI +13.5 to +17.4 pp) (Δ -1.6 pp) for control heads; circuit: Previous-token heads L0H1, L0H3 feed induction-like heads L3H3, L2H3; ablating the candidate set changes the copying advantage from +0.171 to +0.085 (control set +0.155), and patching the clean first-copy residual after block 0 recovers 83% of the copying accuracy.

## Behavior task

**Method.** Repeated-sentence copying on 128 held-out sentences from the cleaned TinyStories validation split. Each sentence `s` (8–40 tokens) is fed as a clean prompt `[s][s]` (the sentence repeated twice) or a corrupt prompt `[s2][s]` (the first copy replaced by a different sentence `s2` padded or truncated to the same length, with the second copy unchanged). The metric is top-1 accuracy on the second copy: the fraction of second-copy positions where the model's argmax matches the next token of `s`. Copying advantage is clean accuracy minus corrupt accuracy; confidence intervals are percentile bootstraps over sentences.

**Setup:** checkpoint `checkpoints/phase2/clean/best.pt`, tokenizer `data/phase2/tokenizer.json`, 940,800 parameters, block size 128, device `cuda`, dtype `bfloat16`, seed 1,337.

| Metric | Value | 95% CI |
|---|---:|---:|
| Clean accuracy (`[s][s]`) | 54.2% | 51.9%–56.6% |
| Corrupt accuracy (`[s2][s]`) | 37.1% | 35.0%–39.3% |
| First-copy accuracy | 41.9% | — |
| Copying advantage (clean − corrupt) | +17.1 pp | +15.2 to +19.1 pp |
| Sentences | 128 | — |

## Attention-pattern analysis

**Method.** For each layer and head we score attention on the clean repeated sentences (`[s][s]`). The **previous-token score** is the average attention weight from query position `i` to key `i−1`. The **induction score** is the average attention weight from a query in the second copy to the key immediately after the same token's previous occurrence in the first copy (the position that predicts the next token). The **copy score** is the average attention weight from a query in the second copy to the previous occurrence of the same token in the first copy. 1,947 positions were scored.

**Top induction heads:** L2H3 (0.142), L3H3 (0.171). **Top previous-token heads:** L0H1 (0.353), L0H3 (0.290).

**Per-head scores.**

| Head | Prev-token | Induction | Copy |
|---|---:|---:|---:|
| L0H0 | 0.048 | 0.046 | 0.037 |
| L0H1 | 0.353 | 0.009 | 0.009 |
| L0H2 | 0.044 | 0.093 | 0.037 |
| L0H3 | 0.290 | 0.006 | 0.005 |
| L1H0 | 0.058 | 0.035 | 0.032 |
| L1H1 | 0.119 | 0.019 | 0.014 |
| L1H2 | 0.092 | 0.032 | 0.022 |
| L1H3 | 0.139 | 0.014 | 0.008 |
| L2H0 | 0.234 | 0.007 | 0.007 |
| L2H1 | 0.175 | 0.016 | 0.009 |
| L2H2 | 0.198 | 0.013 | 0.004 |
| L2H3 | 0.034 | 0.142 | 0.065 |
| L3H0 | 0.168 | 0.032 | 0.016 |
| L3H1 | 0.166 | 0.032 | 0.018 |
| L3H2 | 0.109 | 0.035 | 0.016 |
| L3H3 | 0.037 | 0.171 | 0.060 |

![Head scores: induction vs previous-token](phase6_head_scores.png)

![Attention patterns for top heads](phase6_attention.png)

## Activation patching

**Method.** We compare the clean prompt `[s][s]` with the corrupt prompt `[s2][s]` and patch the residual stream after each transformer block. In the clean→corrupt direction, the clean residual at either the first-copy or second-copy positions is written into the corrupt run; recovery is `(patched − corrupt) / (clean − corrupt)`, so 1.0 means the clean accuracy is fully restored and 0.0 means no change from corrupt. In the reverse direction, the corrupt residual is patched into the clean run; drop is `(clean − patched) / (clean − corrupt)`, so 1.0 means the copying advantage is fully destroyed.

**Baseline:** clean accuracy 54.2%, corrupt accuracy 37.1%, n = 128 sentences.

**Recovery by layer and patched position.**

| Layer | First-copy acc | First-copy recovery | Second-copy acc | Second-copy recovery | Corrupt→clean first drop | Corrupt→clean second drop |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 51.4% | 0.83 | 43.2% | 0.36 | 0.13 | 0.07 |
| 1 | 50.1% | 0.76 | 44.0% | 0.40 | 0.11 | 0.07 |
| 2 | 43.1% | 0.35 | 48.7% | 0.68 | 0.05 | 0.12 |
| 3 | 37.1% | 0.00 | 54.2% | 1.00 | 0.00 | 0.17 |

**Headline:** first-copy patching recovers 0.83 after block 0; second-copy patching peaks at 1.00 after block 3.

![Activation patching recovery](phase6_patching.png)

## Ablation

**Method.** Ablation mode: `zero` — each ablated head's output is zeroed before its output projection (`proj`), and the behavior task is re-run on the same sentences. Candidate heads are the induction-like heads nominated by the attention-pattern analysis; control heads are matched heads that do not show the induction pattern; random and all-head ablations are included as additional baselines. Copying advantage is clean accuracy minus corrupt accuracy; Δ clean and Δ advantage are the ablated values minus the unablated baseline.

**Candidate heads:** L3H3, L2H3. **Control heads:** L2H0, L2H2, L1H3, L2H1.

**Baseline:** clean accuracy 54.2%, corrupt accuracy 37.1%, copying advantage +17.1 pp, n = 128 sentences.

**Ablation results.**

| Ablation | Heads | Clean acc | Corrupt acc | Copying advantage | Δ clean | Δ advantage |
|---|---|---:|---:|---:|---:|---:|
| baseline | — | 54.2% | 37.1% | +17.1 pp | — | — |
| L3H3 | L3H3 | 48.6% | 37.3% | +11.3 pp | -5.6 pp | -5.8 pp |
| L2H3 | L2H3 | 51.3% | 37.7% | +13.6 pp | -2.9 pp | -3.5 pp |
| L2H0 | L2H0 | 52.5% | 35.7% | +16.8 pp | -1.7 pp | -0.3 pp |
| L2H2 | L2H2 | 53.3% | 36.2% | +17.2 pp | -0.9 pp | +0.1 pp |
| L1H3 | L1H3 | 53.3% | 36.8% | +16.4 pp | -0.9 pp | -0.6 pp |
| L2H1 | L2H1 | 53.7% | 36.2% | +17.5 pp | -0.5 pp | +0.4 pp |
| candidate set | L3H3, L2H3 | 45.9% | 37.3% | +8.5 pp | -8.4 pp | -8.6 pp |
| control set | L2H0, L2H2, L1H3, L2H1 | 48.1% | 32.6% | +15.5 pp | -6.1 pp | -1.6 pp |
| all heads | L0H0, L0H1, L0H2, L0H3, L1H0, L1H1, L1H2, L1H3, L2H0, L2H1, L2H2, L2H3, L3H0, L3H1, L3H2, L3H3 | 14.6% | 14.6% | +0.0 pp | -39.6 pp | -17.1 pp |
| random set | L3H2, L3H1 | 52.9% | 36.3% | +16.6 pp | -1.3 pp | -0.5 pp |

**Candidate vs control:** Candidate ablation leaves copying advantage +8.5 pp (95% CI +7.1 to +10.0 pp) (Δ -8.6 pp); Control ablation leaves copying advantage +15.5 pp (95% CI +13.5 to +17.4 pp) (Δ -1.6 pp).

![Ablation effect on copying advantage](phase6_ablation.png)

## Circuit explanation

**Circuit summary:** Previous-token heads L0H1, L0H3 feed induction-like heads L3H3, L2H3; ablating the candidate set changes the copying advantage from +0.171 to +0.085 (control set +0.155), and patching the clean first-copy residual after block 0 recovers 83% of the copying accuracy.

**Stage 1 — previous-token heads in layer 0.** L0H1 (0.353), L0H3 (0.290) attend from each position to the token immediately before it. Their outputs write token-identity information into the residual stream, so a later position can recover which token preceded it. This is the key/value signal that the induction heads read.

**Stage 2 — induction-like heads in layers 2–3.** L2H3 (0.142), L3H3 (0.171) attend from a token in the second copy to the token after its previous occurrence in the first copy and copy that token's value into the prediction. That is the mechanism that reproduces the second copy of a repeated sentence.

**Patching evidence.** patching the clean residual into the corrupt run at first-copy positions recovers 0.83 of the accuracy gap after block 0 (accuracy 51.4%); patching at second-copy positions peaks at 1.00 after block 3; in the reverse direction, patching the corrupt residual into the clean run reduces accuracy by 0.13 of the clean–corrupt gap after block 0.

**Ablation evidence.** zeroing the candidate induction heads (L3H3, L2H3) reduces clean accuracy from 54.2% to 45.9% (Δ -8.4 pp) and copying advantage from +17.1 pp to +8.5 pp (Δ -8.6 pp); control heads (L2H0, L2H2, L1H3, L2H1) leave copying advantage at +15.5 pp (Δ -1.6 pp).

**Scope.** The effect is modest and partial: the copying advantage is +17.1 pp, and the identified circuit explains only part of it. The remaining accuracy comes from other heads and general language-modeling skill. Head scores are correlational; patching and zero ablation provide the causal evidence, and both interventions are partial.

## What failed / caveats

- **Modest effect size:** copying advantage is only +17.1 pp (clean 54.2% vs corrupt 37.1%), so the circuit explains a real but partial share of the behavior.
- **Natural-text task:** the behavior uses held-out TinyStories sentences repeated twice rather than synthetic random tokens, so token statistics and sentence lengths are natural and the induction signal is weaker and noisier than in the classic synthetic induction-head setup.
- **Small sample:** 128 held-out sentences; bootstrap confidence intervals are wide and do not capture training-seed variance.
- **Single model:** one checkpoint (`checkpoints/phase2/clean/best.pt`); no seed sweep or scaling comparison, so the circuit may not transfer to other models.
- **Crude ablation:** `zero` ablation zeroes a head's output before `proj`, which removes the head completely and can push later layers off-distribution; mean ablation or path patching would isolate the head's computation more sharply.
- **Head scores are correlational:** high attention weight to the induction pattern does not by itself prove that a head implements induction; causal evidence comes from patching and ablation, which are themselves partial.
- **Tiny model:** the model is tiny (940,800 parameters) with a block size of 128, so absolute effects and circuit structure may not transfer to larger models.
- **No true synthetic induction-head circuit:** the task is natural-text repeated sentences, not synthetic repeated random tokens where induction heads are cleanly defined, so the identified circuit is induction-like and partial.

## Next steps

- **Synthetic induction task:** evaluate on repeated random token sequences (`[a b c ... a b c ...]`) where induction heads have a clean, high-signal definition, and compare head scores and ablation effects against the natural-text task.
- **Sharper causal interventions:** add mean/activation patching, path patching, and a full head-by-head ablation sweep with bootstrap CIs to separate the circuit's contribution from off-distribution effects.
- **More sentences and seeds:** expand beyond the current held-out set and repeat on other checkpoints/seeds to tighten CIs and test whether the circuit is stable.
- **Layer-wise patching sweep:** patch at every block and position combination (including per-head and per-token-position) to localize where the copied token is read and written.
- **Scale up:** repeat the analysis on a larger model or longer training run to see whether induction heads sharpen and the copying advantage grows.
