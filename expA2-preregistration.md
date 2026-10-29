# Experiment A2 — per-block reconstruction, decomposed by frequency band

**Written 23 Oct 2026, before running.** This is a falsifier for *our own* claim.

## Why this exists

The paper's defence of "no cost" is a single reconstruction number: FVE 0.94 on Pythia,
0.75 on Gemma, within ~0.01 of the baselines. Our capacity-trade hypothesis says the
high-level block gave up token-local content, which that single number cannot see
because the low-level block absorbs the slack.

Note the asymmetry in their Table 1: **smoothness is broken out Full / High / Low,
reconstruction is one number.** The per-group machinery exists in their trainer
(`temporal_sequence_top_k.py` accumulates `l2_losses` per group and reports only the
mean) and was never pointed at reconstruction.

## What we cannot do, stated first

The matched comparison — T-SAE's first group against a *non-temporal nested* SAE's
first group — **is not runnable today.** The only Matryoshka BatchTopK SAE released for
Gemma-2-2b layer 12 (`chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`) has
`matryoshka_steps: [128, 512, 2048, 8192, 32768]` at width 32768 and k=40, against
T-SAE's two groups at width 16384 and k=20. Double the width, double the sparsity,
five nested prefixes instead of two. Reconstruction quality depends directly on width
and sparsity, so that comparison would be uninformative and we are not making it.
**The matched control requires Experiment C.**

## What this experiment does instead

Decompose the reconstruction *error* by frequency band, using the same spectral split
as Experiment A. The FFT is linear, so `slow(x - x_hat) = slow(x) - slow(x_hat)` and the
decomposition is exact.

For each representation, with reconstruction `x_hat`:

```
FVE_total = 1 - Var(x - x_hat) / Var(x)
FVE_slow  = 1 - Var(slow(x) - slow(x_hat)) / Var(slow(x))
FVE_fast  = 1 - Var(fast(x) - fast(x_hat)) / Var(fast(x))
```

Representations:

| | reconstruction | why it is valid |
|---|---|---|
| T-SAE high block alone | `b_dec + f_high @ W_dec_high` | the nested objective trains this prefix to reconstruct `x` standalone |
| T-SAE full | both groups | — |
| Gemma Scope full | its own decoder | not nested, so no prefix exists; only its full reconstruction is comparable |

## Pre-registered prediction

Our capacity-trade claim predicts the high block's error is **concentrated in the fast
band**: it reconstructs the slowly-varying part of the signal well and the token-local
part poorly, more lopsidedly than its total FVE suggests.

| Outcome | Reading |
|---|---|
| `FVE_slow(high) - FVE_fast(high)` is large and positive, and clearly larger than the same gap for Gemma Scope full | supports the trade: the high block kept slow content and shed fast content |
| the gap for the high block is similar to Gemma Scope's | the high block is not unusually lopsided; **our trade story loses its reconstruction-side evidence and we report that** |
| `FVE_fast(high) >= FVE_slow(high)` | the trade runs the opposite way to our claim; **flatly refuted** |

## Falsifier

The reconstruction-side evidence for the capacity trade is **falsified** if
`FVE_slow(high) - FVE_fast(high)` does not exceed the corresponding gap for Gemma Scope
full by at least 0.10, with non-overlapping bootstrap intervals.

## Gates

1. **G1 — totals reproduce.** T-SAE full FVE must land near the 0.772 measured in
   Experiment A on this same activation set. A different number means something changed
   between runs.
2. **G2 — decomposition exact.** `slow(x) + fast(x)` must equal `x` to within 1e-4
   relative error, and likewise for the reconstructions.
3. **G3 — nesting sanity.** `FVE_total(high) < FVE_total(full)`. If the high block alone
   reconstructed as well as both groups together, the low block would be doing nothing
   and the setup would be suspect.

## Configuration

Reuses Experiment A's activations exactly: Gemma-2-2b layer 12, 100 Pile documents,
499 tokens each, BOS dropped. Same spectral split (critical frequency balancing non-DC
energy, DC assigned to slow). 1000 bootstrap resamples over documents.
