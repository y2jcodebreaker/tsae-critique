# Experiment B — results

Run 23 Oct 2026. Pre-registration and Amendment 1 in `expB-preregistration.md`.

**Headline: our memorisation account of the context probe is largely wrong, and we
report that.** The detail is below.

## Setup as run

```
activations   Gemma-2-2b layer 12, last 25 tokens of each document
documents     320 Pile documents (>= 500 tokens), 160 train / 160 disjoint test
T-SAE         alex-oesterling/temporal-saes trainer_0/ae.pt
baseline      gemma-scope-2b-pt-res layer_12/width_16k/average_l0_22
runtime       3 minutes
```

Gates: G2 disjointness PASS (overlap 0), G3 balance PASS (0.500),
G1 replication PASS (T-SAE B1 0.954 vs chance 0.0063),
G4 baseline PASS (Gemma Scope B1 0.702).

## Results

| representation | B1 their split (160-way) | B2 doc-disjoint probe | B3 cosine AUC | B4 near (gap 1-3) | B4 far (gap 15-24) |
|---|---|---|---|---|---|
| Gemma Scope (baseline) | 0.7020 | 0.6937 | 0.7748 | 0.8664 | 0.6932 |
| T-SAE full | 0.9410 | 0.7595 | 0.9285 | 0.9844 | 0.8764 |
| T-SAE low block | 0.3870 | 0.5604 | 0.6541 | 0.7437 | 0.5900 |
| **T-SAE high block** | **0.9540** | **0.7760** | **0.9294** | **0.9860** | **0.8768** |

Margin over baseline:

| | B1 | B2 | B3 | B4 near | B4 far |
|---|---|---|---|---|---|
| T-SAE high | **+0.2520** | +0.0823 | +0.1545 | +0.1196 | **+0.1837** |
| T-SAE low | −0.3150 | −0.1334 | −0.1207 | −0.1227 | −0.1032 |

## B4 is the decisive arm, and it goes against us

Near-minus-far drop in AUC:

```
Gemma Scope baseline   0.8664 - 0.6932 = 0.1732
T-SAE high block       0.9860 - 0.8768 = 0.1092
```

The contrastive loss acts on **adjacent tokens only**. The local-smoothing account
predicts T-SAE's advantage should shrink sharply once the two tokens are far apart.
It does the opposite: **T-SAE's margin is larger at a 15-24 token gap (+0.1837) than
at a 1-3 token gap (+0.1196)**, and its near-to-far degradation is *smaller* than the
baseline's.

Per Amendment 1's table, this is the second row: genuine document-level structure, not
local smoothing. T-SAE's codes carry document identity in a way that survives both to
unseen documents and well beyond the window the loss operates on.

## Against the pre-registered falsifier

The falsifier was: *"the memorisation account is falsified if T-SAE's margin in B2 and
B3 is at least half its margin in B1."*

- B2 retains 32.6% — below half, does not falsify
- B3 retains 61.3% — above half, **falsifies**
- B4 far retains 72.9% — above half, **falsifies**

Two of three informative arms fire the falsifier, and the arm that does not (B2) is the
one with the known confound below. **We take the account as falsified for the context
probe and will say so in the report.**

## A methodological caveat on our own margin arithmetic

"Margin retention %" across arms is **not a well-defined quantity.** B1 is a 160-way
task with chance 0.0063; B2-B4 are binary with chance 0.5. An accuracy gap of +0.25 on
one and +0.08 on the other are not on the same scale, and the percentages above should
not be read as if they were. We pre-registered the comparison in that form and are
keeping it visible, but the clean comparison is **B4 near versus B4 far** — identical
task, identical metric, identical arm, with only the token gap changing. That is why
B4 carries the conclusion.

Separately, **B2 has a confound we should have caught before running it.** Its feature
selection reimplements their `quiver_arrows` on the *training* documents, so the
selected features discriminate those particular 160 documents and need not transfer to
held-out ones. That depresses B2 for every method and makes it the weakest arm, not
the strongest. It is reported, not relied on.

## What survives of the critique

**Still true and still worth reporting:** their split is token-level
(`probing.py:84-89`), every one of the 160 documents lands in training
(P(absent) ≈ 9e-16), and the paper never says so. That is an accurate description of
the evaluation.

**No longer supported:** the inference we drew from it — that the +0.12 to +0.17
context margin is *caused by* fingerprint memorisation. It largely transfers to unseen
documents, and it strengthens rather than weakens with token distance.

**Untouched:** the capacity trade. Experiment A's measurement (fast-component
alignment 0.538 at baseline falling to 0.169 in the high block) and the −0.15 to −0.21
syntax drop in their own appendix figures are unaffected by this result.

## Incidental findings

1. **Their probes very likely do not converge.** Our 160-way logistic regression hit
   the iteration limit at `max_iter=1000`. Their code calls bare `LogisticRegression()`,
   whose default is `max_iter=100`. Checkable, and separate from everything above.
2. **The low-level block is worse than the baseline on every arm** (−0.32 on B1,
   −0.10 to −0.13 elsewhere) despite carrying no contrastive term. With Experiment A's
   finding that it also shifts off baseline on the slow/fast axis, the two blocks are
   clearly coupled through the shared sparsity budget. Any design that treats the low
   block as an untouched control is unsound.

## Limits

- Gemma Scope is JumpReLU; T-SAE is Matryoshka BatchTopK. Matched on model, layer,
  width and approximate sparsity, not on gating.
- One released checkpoint, no training seeds.
- Pile documents, not their MMLU/FineFineWeb/Wikipedia probe inputs — two of those
  three loaders do not run in the released code.
- B1 and B2 fit probes and are too slow to bootstrap this way, so they are reported
  **without intervals**. B3 and B4 are bootstrapped over documents (below).


---

## Bootstrap (added 23 Oct 2026, same day)

Resampling is over **held-out documents**, which is the sampling unit; resampling
pairs would ignore within-document correlation and understate the intervals. Each
replicate draws one document resample and evaluates every representation on it, so
comparisons between representations are **paired**. 1000 replicates, 4000 pairs per
stratum. Similarity matrices are precomputed once (4000 x 4000 per representation),
which is why this takes 20 seconds rather than hours.

Script: `scratchpad/scripts/bootstrap_b4.py`

### AUC with 95% intervals

| representation | near (gap 1-3) | far (gap 15-24) |
|---|---|---|
| Gemma Scope (baseline) | 0.8668 [0.8541, 0.8781] | 0.6911 [0.6665, 0.7163] |
| T-SAE full | 0.9843 [0.9805, 0.9877] | 0.8742 [0.8475, 0.8982] |
| T-SAE low block | 0.7400 [0.7243, 0.7562] | 0.5884 [0.5717, 0.6047] |
| **T-SAE high block** | **0.9855 [0.9817, 0.9890]** | **0.8742 [0.8475, 0.8983]** |

### Near-minus-far degradation

| | degradation |
|---|---|
| Gemma Scope | 0.1757 [0.1516, 0.1997] |
| T-SAE full | 0.1100 [0.0866, 0.1356] |
| T-SAE low block | 0.1516 [0.1349, 0.1685] |
| T-SAE high block | 0.1113 [0.0882, 0.1382] |

### The paired test the conclusion rests on

`delta = (representation degradation) - (baseline degradation)`; negative means it
degrades *less* with distance than the baseline.

| | delta | |
|---|---|---|
| T-SAE full | −0.0657 [−0.0883, −0.0409] | **excludes 0** |
| T-SAE low block | −0.0241 [−0.0489, +0.0001] | spans 0 |
| **T-SAE high block** | **−0.0644 [−0.0873, −0.0396]** | **excludes 0** |

### Margin over baseline at each gap

| | near | far |
|---|---|---|
| T-SAE full | +0.1175 [+0.1063, +0.1296] | +0.1832 [+0.1566, +0.2077] |
| T-SAE low block | −0.1268 [−0.1432, −0.1105] | −0.1027 [−0.1280, −0.0788] |
| **T-SAE high block** | **+0.1187 [+0.1074, +0.1313]** | **+0.1831 [+0.1569, +0.2070]** |

### Verdict

The near and far margin intervals for the high block **do not overlap**
(+0.107 to +0.131 against +0.157 to +0.207). The margin genuinely *grows* with token
distance, and the paired degradation difference of −0.0644 excludes zero.

**The local-smoothing account is refuted decisively, not marginally.** Our memorisation
hypothesis for the context probe is wrong and the report will state it as a refuted
prediction.

One consistency check that came out right: the low block's delta spans zero
(−0.0241 [−0.0489, +0.0001]), i.e. it degrades with distance at roughly the baseline
rate. That is what a block carrying no contrastive term should do, and it makes the
high block's −0.0644 easier to attribute to the contrastive loss rather than to
anything about our pipeline.
