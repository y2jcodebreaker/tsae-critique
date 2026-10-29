# Experiment A — pre-registration

**Written 23 Oct 2026, before any activations were collected.** Criteria and
falsifier below are fixed. Any amendment must be dated and justified *above* the
results, not folded in silently.

## Claim under test

Temporal SAEs ([arXiv:2511.05541](https://arxiv.org/abs/2511.05541)) state that a
contrastive loss on adjacent tokens makes a designated 20% of the dictionary carry
slow-moving, semantic information. Their evidence is a *smoothness* score
(mean per-feature Lipschitz constant) plus k-sparse probing accuracy.

[Priors in Time](https://arxiv.org/abs/2511.01836) (ICLR 2026, same model and layer)
measures the thing that score is a proxy for: it splits activations into a slow and a
fast spectral component and reports CKA between each component and a method's latent
codes. Standard SAEs land at 0.35 slow / 0.54 fast; their own predictive stream at
0.75 slow / 0.18 fast. **T-SAE is absent from that comparison.**

We place T-SAE's two blocks on that axis.

## Pre-registered prediction

Let `C_slow(R)` be CKA between representation `R` and the slow component, and let
`B` be our Gemma Scope baseline measured under the *same* implementation.

| Outcome | Reading |
|---|---|
| `C_slow(high) >= 0.70` and clearly above `C_slow(low)` | T-SAE genuinely captures the slow component. **Our running-summary/capacity-trade hypothesis is wrong and we report that.** |
| `C_slow(high) ≈ C_slow(B)` within error | The smoothness score improved while the slow content did not. Measurement artifact. |
| `C_slow(B) < C_slow(high) < 0.70` | Partial: buys some slowness. Consistent with a capacity trade, not proof of one. |

We commit to the middle row being a real possibility and to reporting it.

## Falsifier

The hypothesis that T-SAE's high-level block is a slow context summary is **falsified**
if `C_slow(high)` exceeds 0.70 and exceeds `C_slow(low)` by more than the bootstrap
interval. We will say so plainly.

## What this experiment cannot establish

- Their CKA/spectral code is **not released** (repo has training code and a demo
  notebook only). We reimplement from §6.1. **Our absolute numbers are therefore not
  comparable to their Table 4.** All comparisons must be internal to our run, against
  our own baseline.
- Gemma Scope is a JumpReLU SAE; T-SAE is Matryoshka BatchTopK. Same model, layer and
  width (16k), different sparsity mechanism. It is a reference point, not a matched
  control. A matched control needs Experiment C.
- One released checkpoint, no training seeds. Variation reported is over documents
  (bootstrap), not over training runs.
- The released `ae.pt` is byte-identical to the 40,000-step checkpoint while its config
  says 200,000 steps. Whatever we measure describes *that* checkpoint.

## Gates (run in this order; stop if one fails)

1. **G1 — sanity.** CKA(raw activations, slow) and CKA(raw, fast) must both be high
   (> 0.8). The raw activations contain both components by construction. If not, the
   spectral split is wrong and nothing downstream is interpretable.
2. **G2 — split validity.** Slow and fast components must reconstruct the original
   (`slow + fast ≈ x`, relative error < 1e-4) and carry approximately equal energy by
   construction of the critical frequency.
3. **G3 — encoder sanity.** T-SAE reconstruction on our activations must reach FVE
   within ~0.05 of the 0.75 the paper reports for Gemma. If our activation extraction
   does not match theirs, the SAE is being fed the wrong distribution and the
   experiment is void. **This is the gate most likely to fail.**
4. **G4 — power.** Bootstrap interval on `C_slow(high)` must be narrower than the gap
   we are trying to detect (0.35 vs 0.75 ≈ 0.40). If not, add documents.

## Fixed configuration

```
model            google/gemma-2-2b, layer 12 residual stream, bfloat16
                 (layer from their config/precompute/precompute_gemma.yaml;
                  paper §6.1 says 15, which is a typo)
data             monology/pile-uncopyrighted, train split, streaming
context length   500 tokens (their config value)
sequences        100, first 500 tokens, documents of >= 500 tokens only
representations  T-SAE high (3276), T-SAE low (13108), T-SAE full (16384),
                 Gemma Scope 16k, raw activations
spectral split   FFT over token axis per sequence per channel; critical frequency
                 chosen so energy below == energy above; slow = inverse FFT of low
                 band, fast = inverse FFT of high band
similarity       linear CKA between Gram matrices, computed per sequence then averaged
error bars       1000 bootstrap resamples over sequences
```

## Decision rule for the report

All three outcomes are reportable. We write down the number, the interval, the gates
that passed, and which row of the prediction table fired — before interpreting it.
