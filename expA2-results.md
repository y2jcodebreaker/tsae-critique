# Experiment A2 — results

Run 23 Oct 2026, on Experiment A's activations. Pre-registration:
`expA2-preregistration.md`.

Gates: G1 totals reproduce (T-SAE full FVE 0.772, matching Experiment A exactly) PASS ·
G2 decomposition exact (max relative error 2.37e-07) PASS · G3 nesting sanity
(high < full on 100/100 sequences) PASS.

## Result

FVE by frequency band, mean over 100 documents, 95% bootstrap interval over documents.

| reconstruction | total | slow band | fast band |
|---|---|---|---|
| Gemma Scope, full dictionary | 0.785 [0.779, 0.790] | 0.831 [0.827, 0.834] | 0.595 [0.590, 0.600] |
| T-SAE, full dictionary | 0.772 [0.767, 0.778] | 0.829 [0.823, 0.834] | 0.590 [0.583, 0.596] |
| **T-SAE, high block alone** | **0.639 [0.632, 0.646]** | **0.719 [0.709, 0.728]** | **0.322 [0.310, 0.333]** |

Slow-minus-fast gap, the quantity under test:

| | gap |
|---|---|
| Gemma Scope, full | +0.236 [+0.233, +0.239] |
| T-SAE, full | +0.239 [+0.236, +0.242] |
| **T-SAE, high block** | **+0.397 [+0.392, +0.404]** |

**High-block gap minus baseline gap: +0.161 [+0.155, +0.167]** — above the
pre-registered threshold of +0.10, interval excluding it. Pre-registered criterion:
**supported**.

## Two readings, and the paper gets the first one

**At the whole-dictionary level, their "no cost" claim holds.** T-SAE full and Gemma
Scope full are near-identical on every band: 0.772 vs 0.785 total, 0.829 vs 0.831 slow,
0.590 vs 0.595 fast. Whatever the contrastive loss costs, it does not show up in the
summed reconstruction. That is exactly what the paper reports and we reproduce it.

**Inside the dictionary, the loss is paid asymmetrically.** Measured against the
baseline's full reconstruction, the high block retains:

```
slow band   0.719 / 0.831 = 86.5%
fast band   0.322 / 0.595 = 54.1%
```

It keeps most of the slowly-varying signal and loses nearly half the token-local
signal. This is the capacity trade on the reconstruction side, and it matches
Experiment A's finding from the representation side (fast-component CKA falling
0.538 -> 0.169).

## The weakness in my own falsifier, stated plainly

The pre-registered comparison was **high block versus Gemma Scope's full dictionary**,
and Gemma Scope is **not nested**. So the +0.161 conflates two things:

1. the effect of the contrastive loss, which is what we want to measure
2. the effect of being a 20% *prefix* of a nested dictionary — nested prefixes are
   trained to reconstruct standalone and naturally grab dominant, high-variance,
   slow-moving directions

**A non-temporal Matryoshka SAE's first group might show a similar gap for reason 2
alone.** This experiment cannot rule that out. The pre-registration's "what we cannot
do" section says the matched control requires Experiment C; the falsifier itself then
used the unmatched comparison anyway, which is a specification weakness on my part and
is recorded rather than patched.

So: **supportive, not conclusive.** The claim this licenses is "the high block's
reconstruction deficit is concentrated in the fast band," which is solid. The claim it
does *not* yet license is "the contrastive loss caused that concentration."

## Why we did not use the available Matryoshka SAE

`chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40` exists for Gemma-2-2b
layer 12, but its config reads `matryoshka_steps: [128, 512, 2048, 8192, 32768]` at
width 32768 and k=40 — against T-SAE's two groups at width 16384 and k=20. Double the
width, double the sparsity, five nested prefixes instead of two. Reconstruction quality
depends directly on both width and sparsity, so the comparison would have been
uninformative. We are criticising this paper for unmatched comparisons and will not
make one ourselves.

## What Experiment C now has to deliver

Train a Matryoshka BatchTopK SAE at **width 16384, k=20, group_fractions [0.2, 0.8]** —
identical to T-SAE in everything but the contrastive term — and repeat this
measurement. That single run converts "supportive" into "conclusive", and it is the
same run the seed replication needs. One more reason Experiment C is the centrepiece
rather than a chore.
