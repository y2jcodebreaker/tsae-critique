# Experiment A — results

Run 23 Oct 2026. Pre-registration: `expA-preregistration.md`, written before any
activations existed. Read that first; this file does not restate its limits.

## Setup as run

```
model          google/gemma-2-2b, layer 12 residual stream (post-layer), bfloat16
data           monology/pile-uncopyrighted, refs/convert/parquet branch
               (main branch ships zstd shards this environment cannot read;
                identical content)
sequences      100 documents, first 500 tokens, BOS position dropped -> 499
T-SAE          alex-oesterling/temporal-saes trainer_0/ae.pt
               (note: byte-identical to its own ae_40000.pt while config
                says steps=200000)
baseline       gemma-scope-2b-pt-res layer_12/width_16k/average_l0_22
               chosen because l0=22 is the closest available match to T-SAE's k=20
hardware       M1 Pro, MPS, ~10 min end to end
```

## Gates

| Gate | Result | |
|---|---|---|
| G2 split validity | max relative reconstruction error **2.37e-07** | PASS |
| G2 energy balance | median slow/fast energy 2.30, cut at frequency 66 of 250 | — |
| G3 encoder sanity | T-SAE FVE **0.772** on our activations (paper: 0.75) | **PASS** |
| G4 power | CI width on the key cell **0.022** (wanted < 0.40) | PASS |
| G1 sanity | CKA(raw,slow)=0.633, CKA(raw,fast)=0.542 (wanted both > 0.8) | **FAIL** |

**G1 failed and the fault is the gate, not the setup.** The >0.8 threshold was set
before thinking the arithmetic through. If `x = slow + fast` with the halves
orthogonal in frequency and carrying comparable energy, CKA from `x` to either half
has a ceiling near 0.71. Demanding >0.8 was impossible by construction. The threshold
is left as written rather than moved after the fact. The check it was meant to perform
— that the decomposition is exact and both halves are present in `x` — is carried by
G2 (2.37e-07) and by `raw` sitting near-equidistant from the two halves.

**G3 is the one that mattered** and it passed. Had our activation extraction point
been wrong, the SAE would have been fed an off-distribution input and the run would
have been void.

## Result

Linear CKA, mean over 100 documents, 95% bootstrap interval over documents.

| representation | slow | fast |
|---|---|---|
| raw activations | 0.633 [0.622, 0.645] | 0.542 [0.531, 0.554] |
| Gemma Scope 16k (baseline) | 0.383 [0.365, 0.404] | 0.538 [0.527, 0.547] |
| T-SAE full (16384) | 0.600 [0.591, 0.611] | 0.362 [0.353, 0.370] |
| T-SAE low block (13108) | 0.339 [0.328, 0.350] | 0.445 [0.436, 0.455] |
| **T-SAE high block (3276)** | **0.685 [0.675, 0.695]** | **0.169 [0.163, 0.175]** |

### External check on the reimplementation

Their analysis code is not released, so this was rebuilt from §6.1 of
[Priors in Time](https://arxiv.org/abs/2511.01836). Our baseline landed at
**0.383 / 0.538**; they report **0.35 / 0.54** for standard SAEs. Agreement within
~0.03 on a method reimplemented from prose is better than budgeted, and suggests our
numbers sit on roughly their scale after all.

For reference, their own predictive stream scores 0.75 / 0.18.

### Which pre-registered row fired

`C_slow(baseline) = 0.383 < C_slow(high) = 0.685 < 0.70` — **row 3**, "partial: buys
some slowness, consistent with a capacity trade, not proof of one." The upper
bootstrap bound (0.695) sits below 0.70, so row 1 is excluded.

## Error in the pre-registration, recorded rather than fixed

The pre-registered table mapped row 1 to *"our running-summary hypothesis is wrong."*
**That mapping was incoherent.** "The high block is a slow context summary" and "the
high block captures the slow component" are the same proposition; a high slow-CKA is
what our hypothesis predicts, not what refutes it. The falsifier was mis-specified.

The original wording is left in `expA-preregistration.md` unaltered. What this
experiment can settle is the **mechanism**. It cannot by itself settle whether that
mechanism amounts to semantic structure (their reading) or a capacity trade (ours).

## What the numbers support

1. **The contrastive loss does what it claims to the high-level block.** 0.685 slow
   against a baseline of 0.383 — a gap of 0.30 with non-overlapping intervals. This is
   a point in the paper's favour and should be reported as one. T-SAE reaches most of
   the way to a method built specifically for this (0.685 vs 0.75) with a much simpler
   loss.

2. **The cost is large and is now measured, not inferred.** Fast-component alignment
   falls from 0.538 at baseline to **0.169** — a 69% reduction. The high-level block
   has given up most of its token-local content. This is the quantitative form of the
   −0.15 to −0.21 syntax drop we read off their appendix figures, and it is the
   clearest evidence yet for the trade.

3. **The low-level block is not a clean untouched control.** At 0.339 / 0.445 it is
   shifted away from the baseline's 0.383 / 0.538, despite carrying no contrastive
   term. The two blocks are coupled through the shared sparsity budget, which is worth
   remembering for any experiment that treats the low block as a control.

4. **The high block dominates the full code's temporal character.** T-SAE full sits at
   0.600 slow, far closer to the high block (0.685) than to the low block (0.339),
   even though the low block holds four times as many features.

## Limits

- Reimplementation of a measurement whose reference code is unreleased. The baseline
  agreement is reassuring but is not the same as running their code.
- Gemma Scope is a JumpReLU SAE; T-SAE is Matryoshka BatchTopK. Same model, layer and
  width, matched sparsity, different gating. A properly matched control needs
  Experiment C.
- One released checkpoint. Variation here is over documents, not over training seeds.
  Nothing in this experiment speaks to the seed-stability question.
- 100 documents from one corpus.
