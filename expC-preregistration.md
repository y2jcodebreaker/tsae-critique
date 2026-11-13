# Experiment C — matched non-temporal control, across seeds

**Written 8 Nov 2026, before any SAE has been trained and before the A100 instance has
been launched.** Criteria and falsifiers below are fixed. Any amendment must be dated
and justified *above* the results, not folded in silently.

This is the only experiment in the project that spends GPU budget, and the only one of
the three open findings that is still unresolved.

## Why this is the next experiment, and why now

Experiments A, A2 and B all ran against **one released checkpoint, trained with one
seed**, and all three compared T-SAE against a baseline that differs from it in more
than one variable. That is the open layer. C does not go deeper into any of them — it
adds the arm and the seeds that A/A2/B were missing, which is breadth, and it is what
every one of their "honest limit" paragraphs points at.

Three findings depend on it:

| finding | status after A/A2/B | what C adds |
|---|---|---|
| **smoothness reversal** (Pythia) | strong, unresolved | 5 seeds, so the ordering can be attributed to the method or to noise |
| **capacity trade** (A2's 0.161) | supportive, not conclusive | a *nested* control, so the effect can be attributed to the contrastive loss or to nesting |
| **reconstruction cost** (Gemma) | strong, unresolved | **not settled by the primary design — see "What this cannot establish"** |

## The spec

Train a **Matryoshka BatchTopK SAE identical to T-SAE in every respect except the
contrastive term**, and train T-SAE alongside it under the same conditions, five paired
seeds each.

```
model            EleutherAI/pythia-160m, residual stream, d_model 768
layer            8   <-- TO BE VERIFIED IN THEIR CONFIG AT G0, NOT ASSUMED
                      (their Gemma config says layer 12 where the paper's prose says 15;
                       the same discrepancy may exist here)
width            16384            (= T-SAE's)
sparsity         k = 20           (= T-SAE's)
group fractions  [0.2, 0.8]       (= T-SAE's)
steps            40,000           (NOT the config's 200,000 -- see below)
data             monology/pile-uncopyrighted, streamed, never cached to disk
arms             arm T: contrastive term ON   (alpha = 1.0, their §4.1 value)
                 arm M: contrastive term OFF  (everything else byte-identical)
seeds            5 paired seeds, init seed and data seed split apart
```

### Why 40,000 steps and not 200,000

The released `ae.pt` is byte-identical to `ae_40000.pt` (SHA256 `2f9cab2c…`) while its
config claims 200,000 steps. 40,000 matches the checkpoint A, A2 and B actually
measured, so it is both the correct comparison and 5x cheaper. **The discrepancy is
recorded as a finding; we are not silently adopting either number as theirs.**

### Why the seeds must be paired

Their `demo_config.py:62` has `random_seeds = [0]` — one global seed driving both weight
init and data order. For a paired contrastive-vs-not comparison, arm T and arm M at
index *i* must share **init and token order**, so the contrastive term is the only
difference. This needs the data seed split out from the init seed: a small patch,
committed **before** the first real run, not after.

## Pre-registered predictions

### C1 — the smoothness ordering on Pythia

The paper reports high 0.09 / low 0.17 (lower = smoother, so the high block is smoother
— this is their central claim). Persistent SAEs ([arXiv:2607.17117](https://arxiv.org/abs/2607.17117))
reports 0.18 / 0.11 at a setup verified to match on model, layer, data, width, sparsity
and split. One of these is wrong, or neither is stable.

Let `S_high` and `S_low` be mean smoothness across our 5 seeds, with standard errors.

| Outcome | Reading |
|---|---|
| `S_high < S_low`, intervals disjoint, sign stable in all 5 seeds | the paper's direction replicates. The replication's reversal is an implementation difference, not noise, and must be hunted rather than assumed. **T-SAE's central claim stands on this axis and we say so.** |
| `S_high > S_low`, intervals disjoint, sign stable in all 5 seeds | the replication is right and **the paper's headline ordering does not hold**. Largest possible finding. |
| intervals overlap, **or** the sign flips across seeds | the ordering is **not determined by the method**. A single-seed result cannot support the claim in either direction — which is the strongest available statement about a paper that ran one seed. |

We commit to the third row being a real possibility and to reporting it as a result
rather than as a failure.

### C2 — is A2's capacity trade the contrastive loss, or just nesting?

A2 measured T-SAE's high block at a slow-minus-fast FVE gap **0.161 wider** than an
ordinary non-nested SAE's. The confound A2 stated in advance: the first 20% of *any*
nested dictionary naturally grabs the large slow-moving directions, so a plain
Matryoshka first group might show the same thing.

Let `G_T` = slow-minus-fast FVE gap for arm T's high block, `G_M` the same for arm M's
first group. Both measured with A2's exact spectral decomposition.

| Outcome | Reading |
|---|---|
| `G_T - G_M >= 0.08` with disjoint intervals | the contrastive loss causes the lopsidedness. **A2 becomes conclusive.** |
| `G_T - G_M < 0.08`, intervals overlapping | the effect is **nesting, not the contrastive term**. Our capacity-trade attribution is wrong and we report it, and A2 is downgraded the way the context-probe finding was. |
| in between | partial. Report the decomposition and attribute no more than the measured share. |

The 0.08 threshold is half of A2's measured 0.161, following the "at least half the
margin" rule already used as Experiment B's falsifier.

### C3 — the Gemma reconstruction gap

Paper: T-SAE 0.75 vs BatchTopK 0.76 on Gemma-2-2b, i.e. no cost. Replication: 0.62 vs
0.72, i.e. a 0.10 cost. **The primary Pythia design does not test this.** If the Gemma
arm runs (budget permitting, see below), the prediction is:

| Outcome | Reading |
|---|---|
| T-SAE FVE within 0.02 of arm M's | no reconstruction cost; the paper's number is right and the replication's is not |
| T-SAE FVE below arm M's by >= 0.05 | a real reconstruction cost the paper reports as zero |

## Falsifiers

**The "it is seed noise" account of the replication's disagreement is falsified** if the
high/low smoothness ordering is stable in sign across all five seeds with disjoint
intervals. In that case the discrepancy has a cause we have not found, and saying "one
seed is not enough" would be the wrong conclusion.

**The attribution of A2's capacity trade to the contrastive loss is falsified** if
`G_T - G_M < 0.08` with overlapping intervals — i.e. a plain nested SAE's first group is
about as lopsided as T-SAE's high block.

## What this experiment cannot establish

Stated first, before any result exists.

- **The two disagreements live on different models.** The smoothness reversal is on
  Pythia-160m; the reconstruction gap is on Gemma-2-2b. The primary design is Pythia, so
  it settles C1 and C2 and **leaves C3 open**. Merging the two into one claim is the
  single easiest thing to get caught on in this project.
- **A2 was measured on Gemma-2-2b layer 12.** C2 tests A2's confound **on Pythia**.
  Whether the Gemma number carries the same confound is a model transfer we are not
  directly establishing unless the Gemma arm runs. This is a genuine weakening of
  "C makes A2 conclusive" and the report must say so in those words.
- **No released Pythia T-SAE exists**, so arm T is our training run, not theirs. C1 is a
  reproduction of their *procedure*, not of their *numbers*, exactly as B1 was.
- **Five seeds bounds training-run variance only.** Data-order variance is deliberately
  held fixed within a pair; variance over corpora, layers and models is not measured.
- Two of their three probing dataset loaders do not run, so C's evaluation uses
  FineFineWeb and our own Pile activations, not their full probe suite.

## Gates — run in this order, stop if one fails

| # | gate | cost | failure branch |
|---|---|---|---|
| **G0** | **Verify Pythia layer, width, k, alpha and lr against their config file**, not the paper prose | minutes, no GPU | if the config disagrees with the paper, record it as a finding and use the config, as Experiment A did for Gemma |
| **G1** | **Arm validity.** Assert in code that arm M's contrastive loss term is absent from the graph and that arms T and M differ in no other config key. Diff the two resolved configs and commit the diff | minutes | if the arms differ anywhere else, there is no matched control and C is void |
| **G2** | **Pairing.** Assert arm T and arm M at seed *i* see identical first-batch token ids and identical initial weights | minutes | if unpaired, the comparison carries data-order variance and the seed budget is wasted |
| **G3** | **Timing.** One seed, arm T, 40k steps, full A100. Replace the placeholder estimate with the measured number | ~2 h, 128 credits | if projected total exceeds budget, drop to 3 seeds (the guide's stated minimum) and record what the smaller design can no longer support |
| **G4** | **Positive control.** Arm T's Pythia FVE must land near the paper's reported 0.94. | one run | if we cannot reproduce their reconstruction number, our training setup differs from theirs and nothing downstream is interpretable. **This is the gate most likely to fire.** |
| **G5** | **Power.** The across-seed standard error must be smaller than the effects being detected: ~0.09 for C1, 0.08 for C2 | after 3 seeds | if not, report under-powered rather than reporting absence |

A gate that fails is a result about the setup and gets written up as one.

## Budget

| stage | machine | est. hours | est. credits |
|---|---|---|---|
| setup, reproduce pipeline, debug | 10 GB slice | 20 | 320 |
| **G3 timing gate** | full A100 | 2 | 128 |
| 5 seeds x 2 arms | full A100 | 15 | 960 |
| re-run A2 and B against all checkpoints | 10 GB slice | 4 | 64 |
| Gemma arm for C3, **only if G1–G5 all pass and credits remain** | full A100 | 10 | 640 |
| **committed** | | **51** | **≈2,110** |

Of 10,000 credits. The slack is for mistakes, not for extra experiments. Billing is per
hour the instance **exists**, so `js2 stop` is part of the protocol, not an afterthought.

## What is explicitly unchanged

Width 16384, k = 20, group fractions [0.2, 0.8], alpha = 1.0, 40,000 steps, their
learning rate and schedule, Experiment A's spectral split (critical frequency balancing
non-DC energy, DC assigned to slow), A2's FVE definitions, 1000 bootstrap resamples. No
threshold, grid or endpoint below is to be adjusted after seeing a number.

## Disclosure — what we had already seen when writing this

- The paper's Table 1, including the Pythia 0.09 / 0.17 smoothness pair and all six FVE
  numbers. **Read personally.**
- The four Persistent SAEs numbers (0.18 / 0.11, 0.62 / 0.72). *Verify against that PDF
  directly before the report* — currently one reading, and it is load-bearing for C1.
- Experiment A2's measured 0.161 gap. **C2's 0.08 threshold is derived from a number we
  had already seen**, so it is a halving rule applied to known data, not a blind
  prediction. C1's predictions are blind — no Pythia SAE has been trained.
- The claim "nobody has run multiple seeds" comes from our reading of the eight papers
  in the reading list. It is a novelty claim and must be re-checked before submission,
  since acceptance and preprint lists move.

## Provenance

Commit before launching. The ledger must point at code that exists:

1. commit the seed-split patch, the resolved configs for both arms, and the G1 config diff
2. record the commit SHA in this file before the first real run
3. never edit tracked code mid-run
4. `js2 pull-results` to a results directory committed from a local machine, not the instance

Nothing on the Jetstream2 instance survives grading.
