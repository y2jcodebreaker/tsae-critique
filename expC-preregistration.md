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

## Amendment 1 — 17 Nov 2026, after gate G0, before any training run

Gate G0 ("verify the config, do not assume the prose") was run against a fresh clone of
`github.com/AI4LIFE-GROUP/temporal-saes` at commit `8daecb2ab39be81b7bc0f26ae62160f5fb38e822`
(committed 2025-11-14). No GPU, no ACCESS account, no credits spent.

**G0 fired.** Four of the spec's assumptions were wrong, one of them fatally. The original
spec above is left intact; this amendment supersedes it where they disagree.

### Confirmed correct — no change

| spec line | where it is actually set | status |
|---|---|---|
| layer 8 | `train_temporal.py:109` argparse default | confirmed |
| width 16384 | `train_temporal.py:160`, hardcoded | confirmed — `--expansion-factor` is dead |
| k = 20 | `train_temporal.py:114` argparse default | confirmed |
| group fractions `[0.2, 0.8]` | `train_temporal.py:193`, hardcoded | confirmed, **and `group_weights` is also `[0.2, 0.8]`** — we had not recorded the weights |
| Pile, streamed | `train_temporal.py:163`, hardcoded | confirmed |
| lr 3e-4 | `train_temporal.py:181`, hardcoded | confirmed |

### G0-1 — the contrastive weight is 0.1, not 1.0

`--temp_alpha` defaults to `0.1` (`train_temporal.py:117`). The loss is

```
loss = mean_l2_loss + auxk_alpha * auxk_loss + temp_alpha * temp_loss
```

The spec's "alpha = 1.0, their §4.1 value" is a tenfold error. Use **0.1**, and record that
the paper's prose and the released default disagree if §4.1 does state 1.0.

### G0-2 — arm M did not exist as specified. This is the fatal one.

`temporal_sequence_top_k.py:310-324`:

```
temp_loss = (|f - f_temp| * x_temp_similarity * group_weights[0]).mean()
if self.contrastive:
    temp_loss = (CE(logits_per_curr_t, labels) + CE(logits_per_cumsum_t, labels)) / 2
```

The contrastive branch **overwrites** `temp_loss`. It does not add to it. Therefore
`--contrastive` off does *not* give a non-temporal SAE — it gives a different temporal SAE
whose alignment term is an L1 distance weighted by cosine similarity, still scaled by
`temp_alpha`. The `--temporal` flag defaults to the string `"r"`, which is truthy, so the
temporal path stays on regardless.

Had arm M been run as written, Experiment C would have measured *contrastive versus
L1-temporal* while the report claimed *temporal versus not*. The falsifiers would have been
evaluated against the wrong contrast.

The true non-temporal control cannot run through `train_temporal.py` at all: its `loss()`
reaches `print("ERROR: must be temporal")` and then dereferences an undefined `f`. It must
run through `train_baseline.py`, which builds `MatryoshkaBatchTopKTrainer` with the same
width, group fractions, group weights, lr, warmup, dataset and `ctx_len`.

### G0-3 — 40,000 steps must be reached on a 200,000-step schedule

`train_temporal.py:216-221` saves at `[0.04, 0.08, 0.2, 0.32, 0.4] x max_steps`, with
`--max-steps` defaulting to 200,000. So `ae_40000.pt` is the **0.2 checkpoint of a
200,000-step run**, not the end of a 40,000-step run — consistent with the released `ae.pt`
being byte-identical to it (SHA256 `2f9cab2c...`): the released artifact is a 20%-trained
checkpoint published under the name of the final model.

This matters because the LR schedule is a function of `steps`: `decay_start = 0.8 * steps`.

| how we run it | decay begins | LR at step 40,000 |
|---|---|---|
| `--max-steps 40000` (the original spec) | step 32,000 | decayed — **wrong model** |
| `--max-steps 200000`, stop at 40,000 | step 160,000 | still at peak 3e-4 — matches |

**Revision: run `--max-steps 200000` and take the 40,000-step checkpoint.** Identical
compute, different model. The original spec would have produced a model that is not the one
we are comparing against, and nothing in the results would have revealed it.

### G0-4 — the temporal pairing is random, not adjacent

`buffer.py:312-336` implements two pairing modes, and `--temporal` defaults to `"r"`:

| mode | pairs token at position t with |
|---|---|
| `"p"` | position t-1 — the adjacent predecessor |
| `"r"` (default) | a uniformly random earlier position j < t |

If the paper describes the method as aligning a token with its predecessor, the released
default aligns it with a random earlier token anywhere in the context. **Check this against
the paper before the report.** It bears directly on Experiment B, whose finding was that the
margin *grows* with token distance — mode `"r"` samples all distances, which is the regime B
probed, while `"p"` would not be.

### G0-5 — dead arguments that will mislead anyone reading the CLI

Both are parsed, neither is read. Record them so we do not cite them as configuration:

| argument | its default | what is actually used |
|---|---|---|
| `--lr` | `1e-3` | `3e-4`, hardcoded in `trainer_cfg` |
| `--dataset` | `["fineweb", "lmsys_chat"]` | `monology/pile-uncopyrighted`, hardcoded |

An earlier reading of this file treated the `--dataset` default as a real train/eval mismatch.
It is not. Retired.

### Revised design — three arms, not two

Since the true control and the contrastive-ablated model are *different objects*, keep both.
The cost is 5 extra runs and the comparison decomposes cleanly:

| arm | entrypoint | flags |
|---|---|---|
| **T** | `train_temporal.py` | `--temporal r --contrastive --temp_alpha 0.1` |
| **M2** | `train_temporal.py` | `--temporal r --temp_alpha 0.1` (no `--contrastive`) |
| **M1** | `train_baseline.py` | plain Matryoshka, no temporal term |

| contrast | isolates | role |
|---|---|---|
| **T vs M1** | the whole temporal apparatus | **PRIMARY** — C1, C2 and all falsifiers are evaluated on this contrast and no other |
| T vs M2 | the contrastive form specifically | secondary, descriptive |
| M2 vs M1 | the temporal machinery minus the contrastive form | secondary, descriptive |

**Multiple-comparison discipline.** Three arms give three contrasts, and a pre-registration
that lets any of them fire a falsifier is a pre-registration that cannot fail. Only T vs M1
is confirmatory. The two secondary contrasts are reported with intervals and may not be used
to rescue a failed primary or to sink a passing one. This is fixed now, before any data.

### Revised gates

G0 is closed with the findings above. The rest are amended as follows:

| gate | amendment |
|---|---|
| **G1** | Now diffs **three** resolved configs. Because M1 runs from a different script, assert explicitly that width, group fractions, group weights, lr, warmup, `ctx_len`, `n_ctxs`, dataset, layer and k match across both entrypoints rather than trusting defaults — `train_baseline.py` defaults `--max-steps` to 50,000, not 200,000. Also measure tokens consumed per step in each arm: the temporal buffer yields *pairs*, so equal steps may not mean equal tokens. If they differ, report both and say which is held fixed |
| **G2** | Pairing now spans three arms: seed *i* must share init and token order across T, M2 and M1 |
| **G3** | Timing gate unchanged (2 h, one seed, arm T) but the projection is now over 15 runs. Fallback on overrun: drop to 3 seeds across all three arms before dropping an arm |
| **G4** | Unchanged, and still the gate most likely to fire |
| **G5** | Power is now assessed on the T vs M1 contrast only |

### Revised budget

| stage | machine | est. hours | est. credits |
|---|---|---|---|
| setup, reproduce their pipeline, debug | 10 GB slice | 20 | 320 |
| G3 timing gate | full A100 | 2 | 128 |
| 3 arms x 5 seeds | full A100 | 22.5 | 1,440 |
| re-run A2 and B against all checkpoints | 10 GB slice | 4 | 64 |
| **committed** | | **48.5** | **≈1,952** |
| Gemma arm for C3, only if G1–G5 pass and credits remain | full A100 | 10 | 640 |
| **ceiling** | | | **≈2,592 of 10,000** |

The third arm costs ~480 credits, under 5% of the allocation. Credits were never the binding
constraint; calendar is.

### What changed about what C can claim

Nothing is weakened. The three-arm design is strictly more informative than the two-arm one:
the original would have reported a contrast it had mislabelled. One limit is added — with
three arms and five seeds the secondary contrasts are under-powered by design, and will be
reported as descriptive rather than tested.

## Amendment 2 — 18 Nov 2026, after verifying reference [4], before any training run

Ref [4] (Persistent SAEs, arXiv:2607.17117, Luo, Espinosa Zarlenga & Jamnik, submitted
19 Jul 2026, v2 2 Sep 2026) was read directly, as Amendment 1's disclosure required. The
numbers check out. The *description* of them in our draft does not.

### The numbers are confirmed

Their Table 1, Pythia, row "Temporal": FVE 0.93, cosine 0.95, **fraction alive 0.79**,
smoothness **full 0.13 / high 0.18 / low 0.11**, autointerp 0.87 / 0.87 / 0.89.

| our draft said | verified | verdict |
|---|---|---|
| Pythia smoothness 0.18 / 0.11 | 0.18 / 0.11 | exact |
| ordering reversed vs the paper's 0.09 / 0.17 | reversed | holds |
| Gemma reconstruction gap 0.10, "0.62 vs 0.72" | Temporal 0.62, BatchTopK 0.72, **Matryoshka 0.71** | see below |

**Correction.** T-SAE is a Matryoshka variant, so the matched baseline is Matryoshka at
0.71, a gap of **0.09**, not BatchTopK at 0.72. Quote "0.09 against the nested baseline,
0.10 against BatchTopK" and stop quoting the single number.

**New supporting datum, not previously used.** Their Pythia fraction-alive is 0.79 for
Temporal against 0.96 for Matryoshka. A 17-point drop in living features is a capacity cost
measured by a third party on the model our C1 targets, and it is independent support for the
capacity-trade hypothesis.

### Two mischaracterisations to fix in the report

**1. It is not a replication.** It is a competing method's paper that retrains T-SAE as one
of four baselines ("We train four SAE families for comparison", Appendix B.1). Nowhere do
they compare their Temporal numbers against the T-SAE paper's, or remark on the
disagreement — they appear not to have noticed it. Calling it "an independent replication"
overstates it and invites the obvious objection about who retrained whose baseline. Call it
what it is: a matched-setup baseline retrain in a rival method's paper, which is weaker on
independence and stronger on matching than the word "replication" conveys.

**2. The setup is not verified-matching.** Their Appendix B.1: *"the Temporal SAE uses
**adjacent** token pairs."* Gate G0-4 established that the released T-SAE code defaults to
`--temporal r`, a **uniformly random earlier token**, while the paper's main text describes
the adjacent token. So:

```
T-SAE paper text     describes ADJACENT pairing   reports Pythia high 0.09 / low 0.17
T-SAE released code  defaults to RANDOM earlier   (presumed source of the above)
Persistent SAEs      retrains with ADJACENT       reports Pythia high 0.18 / low 0.11
```

The two smoothness numbers differ on an axis nobody has controlled. **Seed instability is no
longer the leading explanation of the disagreement; pairing mode is.** That the smoothness
metric itself is defined over *adjacent* tokens makes the direction worth measuring rather
than assuming.

That the T-SAE paper's 0.09/0.17 came from mode `"r"` is an **inference** from the code
default, not something either paper states. C can settle it directly.

### Design change — a fourth arm

C1 as written cannot speak to the disagreement it was built for: both its arms use `"r"`, so
whatever it finds, the pairing confound survives. Add:

| arm | entrypoint | flags |
|---|---|---|
| **T** | `train_temporal.py` | `--temporal r --contrastive --temp_alpha 0.1` |
| **Tp** | `train_temporal.py` | `--temporal p --contrastive --temp_alpha 0.1` |
| **M2** | `train_temporal.py` | `--temporal r --temp_alpha 0.1` |
| **M1** | `train_baseline.py` | plain Matryoshka |

This is a matched control for the exact comparison C1 adjudicates, not an extra question. It
is the one deeper run Amendment 1's breadth-first rule permits: the objection most likely to
sink the claim.

### C1 restated

The confirmatory contrast for C1 is now **T vs Tp on high-block smoothness**, across 5
paired seeds. T vs M1 remains confirmatory for C2 and the capacity trade.

| outcome | reading |
|---|---|
| Tp reproduces high > low (less smooth) and T does not, intervals disjoint | the disagreement is **pairing mode**. The paper's headline smoothness result holds only under the pairing its code uses, not the one its text describes. This is the strongest available finding |
| both arms agree with each other but disagree with one of the two published numbers | pairing is not the explanation; the residue is seed variance or a setup difference we have not found |
| the orderings overlap within seed variance | the ordering is not determined by the method. Report as under-determined, not as a reversal |
| Tp fails G4's positive control while T passes | mode `"p"` is not what either paper trained; report and stop |

**Falsifier.** If T and Tp give high-block smoothness within one across-seed standard error
of each other, pairing mode does not explain the disagreement and this amendment's
hypothesis is wrong. Say so.

### Revised budget

| stage | machine | hours | credits |
|---|---|---|---|
| setup, debug | 10 GB slice | 20 | 320 |
| G3 timing gate | full A100 | 2 | 128 |
| **4 arms x 5 seeds** | full A100 | 30 | 1,920 |
| re-run A2 and B | 10 GB slice | 4 | 64 |
| **committed** | | **56** | **≈2,432** |
| Gemma arm, conditional | full A100 | 10 | 640 |
| **ceiling** | | | **≈3,072 of 10,000** |

The fourth arm costs ~480 credits, under 5% of the allocation.

### Disclosure

The pairing discrepancy was found by reading their Appendix B.1 against gate G0-4 on 18 Nov,
before any training. The direction of the predicted effect was **not** known in advance and
is not derivable from either paper: both report a single number per cell with no pairing
ablation. C1's prediction above is blind.

---

## Amendment 3 — 14 Dec 2026, before any training run

**This amendment is forced by resources, not by evidence.** Nothing we have
learned about T-SAE motivates it. Recording that plainly is the point of writing
it down before the runs rather than after.

### What happened

1. **Jetstream2 became unusable for this experiment.** Its A100/L40S/H100 flavors
   have been at or near capacity since 28 Oct 2026 (incident still open on
   14 Dec, no ETA, text warns that launching or unshelving scarce GPU flavors
   "may result in errors"). The shared class allocation stands at 25/25
   instances, so no new instance can be created. Compute moved to rented
   hardware: **RunPod, RTX 4090 24 GB**, not the A100 the course provides.
2. **Gate G3 fired.** Measured 4.03 GPU-h per 40,000-step run against the
   pre-registered estimate of 1.50 — a 2.68x overrun, from two timed runs whose
   rates agree to 0.02 it/s.
3. **A hard budget of US$25** applies, this being out-of-pocket rather than
   allocation compute.

### The change

| | pre-registered | now |
|---|---|---|
| arms | T, M2, Tp, M1 | **T, M1** |
| seeds | 5 | **3** (the course guide's stated minimum) |
| steps | 40,000 | **40,000, unchanged** |
| pairing | shared init and token order | unchanged |
| hardware | A100 40 GB (Jetstream2) | RTX 4090 24 GB (RunPod) |

The seed reduction is the fallback this pre-registration already committed to:
*"drop to 3 seeds across all arms before dropping an arm."* The arm reduction
goes beyond it and is new here.

### Why these two arms and not others

**T vs M1 is the confirmatory contrast for C2**, and C2 is the matched test of
our alternative hypothesis. Experiment A2 found the capacity trade (slow-minus-
fast FVE gap +0.161) but our own Results section records why that is not yet
conclusive: Gemma Scope is not nested, so the gap mixes the contrastive effect
with the effect of being the first 20% of a nested dictionary. M1 is a nested
Matryoshka with no temporal term. It is the control that separates them.

**40,000 steps is retained deliberately**, at the cost of arms. G0-3 established
that the released checkpoint *is* the 40k snapshot of a 200k-step schedule, so
40k is what makes gate G4's positive control — reproducing the paper's Pythia
FVE — mean anything. Since G0 found four places where the released code
disagrees with the paper, the fidelity of our own pipeline is contestable, and
the positive control is how we defend it. A cheaper design at fewer steps would
have bought more arms and forfeited that defence.

### What this costs us

- **C4 is not tested.** The pairing-mode explanation of the Persistent SAEs
  smoothness reversal (random-earlier vs adjacent) remains a stated hypothesis
  with a cited basis (their App. B.1) and no experiment of ours behind it. The
  report must present it as such and must not imply otherwise.
- **M2 is not run**, so the contrastive form cannot be separated from the
  temporal machinery. Both contrasts involving it were already declared
  descriptive, so no confirmatory claim is lost.
- **Three seeds, not five.** The secondary contrasts were under-powered at five
  and are more so at three. Only C2 is reported as confirmatory.
- **Different hardware** from the course allocation. Arms remain matched to each
  other, which is what the contrast requires, but absolute timings and any
  numerical comparison with the authors' runs inherit this difference.

### Stretch, pre-committed now so it cannot be chosen after seeing results

If and only if both budget and clock survive the six confirmatory runs, add
**Tp x 3 seeds** for C4. If added, C4 is reported with its own interval and may
not be used to rescue or undermine C2. If not added, C4 is reported as untested.

### Disclosure

Written on 14 Dec 2026 after G1, G2 and G3 had run and before any 40k training
run. At the time of writing we had seen: the gate results in
`expC-gates-G1-G2.md`, the measured 4.03 GPU-h/run, and the RunPod price list.
We had seen **no** 40k-step training output of any arm.

### Amendment 3a — 14 Dec 2026, stretch arm triggered at launch

The stretch condition in Amendment 3 was *"if and only if both budget and clock
survive the six confirmatory runs."* It is being exercised **before** those runs
rather than after, on budget arithmetic alone.

Gate G3 was re-run on the rented RTX 4090 and measured **2.25 GPU-h per 40k run**
(0.200 s/step; 1100 steps 333 s, 1500 steps 413 s), against 4.03 on the A100.
The 4090 is ~1.8x faster here at 43% of the price, so **$2.00 per run**:

| design | runs | GPU-h | nominal | +15% margin |
|---|---|---|---|---|
| 4 arms x 3 seeds | 12 | 27.0 | $24.03 | $27.63 — **breaches the cap** |
| **T, M1, Tp x 3 seeds** | **9** | **20.2** | **$18.02** | **$20.73 — adopted** |
| T, M1 x 3 seeds | 6 | 13.5 | $12.02 | $13.82 |

A 15% margin is applied because the two timing runs disagreed (3.46 vs
3.73 it/s), unlike the A100 pair which agreed to 0.02. M2 stays dropped; it was
declared descriptive in Amendment 1 and nothing here revives it.

**C4 is therefore tested after all**, and the earlier statement in Amendment 3
that it would be reported as untested no longer applies. The decision was made
with no 40k training output of any arm in existence, so it cannot have been
influenced by how C2 turned out. Both C2 and C4 are confirmatory, as originally
specified; the multiple-comparison discipline of Amendment 1 is unchanged.

## Amendment 4 — Experiment C terminated by credit exhaustion, 15 Dec 2026

**This amendment is forced by resources, not by evidence.** It is written after
the fact, which Amendments 1-3a were not, and that difference is stated plainly
rather than hidden.

### What happened

Both RunPod pods were terminated when the account's credit ran out, between
01:50 UTC (last successful status check, both pods alive and training) and the
discovery shortly after. Termination destroys the pod volume. Of the nine
planned runs:

| run | state |
|---|---|
| `T_seed0` | **complete, held locally** (11,610 s, ok) |
| `M1_seed0` | **complete, held locally** (6,362 s, exit-code artefact only) |
| `T_seed1` | completed 00:54:20 UTC, saved to a destroyed volume — **lost** |
| `Tp_seed0`, `Tp_seed1` | in flight, **lost** |
| `M1_seed1`, `T_seed2`, `Tp_seed2`, `M1_seed2` | never started |

### What survives, and why it was not selected on its outcome

`T_seed0` and `M1_seed0` were transferred off the pods at ~23:58 UTC on 14 Dec,
before `T_seed1` had finished and before any metric of any kind had been
computed on any checkpoint. They were chosen because they were the only two
runs then complete, not for anything about their contents. The only quantities
derived from them before the loss were tensor shapes, dtypes, `k`,
`group_sizes`, `threshold`, and a diff of the two `config.json` files — nothing
bearing on either hypothesis. Integrity of the surviving sample is therefore not
a function of its results. Verified on arrival:

```
T_seed0   100,734,544 B   sha256 c756ea6b981fe4c0...
M1_seed0  100,734,544 B   sha256 88337b11cbe184f0...
```

### Consequences for the pre-registered claims

**C2 survives at one seed.** The surviving pair is a matched contrast: the two
`config.json` files differ in exactly `trainer_class`, `dict_class`, `temporal`
and the run label, and agree on all 19 other trainer keys and the entire buffer
block, including `seed: 0`. G2 separately certified identical initialisation
and identical token order. So the pair isolates the intervention as designed —
what it loses is replication, not matching.

C2 can therefore support a **directional** statement about the seed-0 pair. It
cannot support any statement about reliability across seeds, effect-size
confidence intervals across runs, or the significance tests Amendment 1
specified, all of which assumed n = 3 paired seeds. Those are reported as
not performed, not as null results. Any per-sequence bootstrap reported from
this pair quantifies variability **across sequences within one pair of runs**,
which is a different and much weaker population than the one pre-registered;
wherever such an interval appears it must name that population explicitly.

**C4 is untested.** No Tp run reached a checkpoint. This restores the position
of Amendment 3 ("C4 reported as untested") and withdraws Amendment 3a, whose
stretch arm the budget never actually delivered. Amendment 3a's reasoning was
sound when written and is left in place unedited; it simply did not survive
contact with the hardware.

### What is not claimed

No result here is strengthened by the loss. The single surviving pair was not
chosen, the lost runs were not discarded, and no arm was dropped because its
numbers were unwelcome. The budget cap of $25 was set before launch and held;
what failed was the projection of how much compute that cap bought (see
`expC-runlog.md`, where G3's two-point timing method is shown to have
understated the temporal arms by 43% and to have missed a 17.8% difference
between the two hosts).

## Amendment 5 — seed 2 recovered on Jetstream2, 17 Dec 2026

**Written after the runs finished and before any metric was computed on
them.** Like Amendment 4 this is a post-hoc amendment, and like Amendment 4
it says so rather than hiding it. Unlike Amendment 4, the thing it records is
a gain rather than a loss, which makes the ordering below load-bearing: the
only guarantee that seed 2 was not added because of what it shows is that
this text was committed before `block_fve.py` was pointed at it.

### What happened

The Jetstream2 allocation freed an instance on 16 Dec and the two remaining
seed-2 arms were trained there overnight, at the pre-registered 40,000 steps,
through the same patched entrypoints and the same `-temporal r` pairing as
seeds 0 and 1.

| run | wall | state |
|---|---|---|
| `T_seed2` | 18,237 s (5 h 04 m) | complete, exit 0 |
| `M1_seed2` | 13,355 s (3 h 43 m) | trained 40000/40000, process exited non-zero |

`M1_seed2`'s non-zero exit is Incident 1 again: `train_baseline.py` finishes
training and saves, then its hardcoded post-training evaluation path ignores
`--save-path` and raises `FileNotFoundError` on
`../../checkpoints/M1_seed2/trainer_0/config.json`. The one-line patch that
skipped that evaluation on the rented hosts was not present on this host. The
failure is after `trainSAE` returns and cannot affect the trained artefact. A
separate evaluation pass over the saved checkpoint subsequently ran to
completion, which is the direct evidence that the checkpoint is intact.

The run-log status column disagrees with all of this: it records `T_seed2` as
`ok`, `M1_seed2` as `FAIL(rc=1)`, and the successful evaluation as
`FAIL(rc=0)`. The column reports the harness's exit-code handling, not whether
a run produced a usable checkpoint. The logs, not the column, are the record.

### What changes, and the condition on it

If the gate below passes, Experiment C reports **three** paired seeds instead
of two, and the Limitations text stating that seed 2 did not complete is
retired. Nothing else changes: the arms, the step count, the pairing mode, the
analysis script and criterion C2's +0.08 bar are all as pre-registered.

**Gate G6 (new, and the only new gate): pairing on this host.** Seeds 0 and 1
were paired by initial-parameter hashes matched across arms and across hosts.
No initial-parameter hashes were logged for the seed-2 runs, so that evidence
does not exist for them and cannot be manufactured after the fact. What can be
established is that the mechanism holds in this environment: run
`code/scripts/g2_pairing.py` on the Jetstream2 instance, which constructs the arms
through the same trainer classes and checks that one seed gives one
initialisation across arms. It is CPU-only and costs seconds. **If G6 fails,
seed 2 is reported as completed-but-unpaired and is excluded from Table 4.**

The gate is needed because this is a third host with a different torch and
Triton build, and `torch.manual_seed` is reproducible within a build but not
guaranteed across builds.

Cross-host comparability is *not* required and is not claimed. C2's contrast is
within-seed and paired on a single host; seeds enter as exchangeable draws. Seed
2's initialisation almost certainly differs from what seed 2 would have been on
the RunPod 4090s, and that is irrelevant to a within-seed contrast. What would
matter, and what G6 tests, is T and M1 at seed 2 disagreeing with each other.

### What is pre-committed

Seed 2 is reported whatever it shows. If its contrast disagrees with the
+0.010 and +0.009 of seeds 0 and 1, that disagreement is reported with the same
prominence, and the across-seed spread is described rather than averaged away.
Seed 2 will not be dropped, re-run, or relabelled on the basis of its value.
Criterion C2's threshold stays at +0.08 and is not touched.

If the analysis cannot be completed before the submission deadline, Experiment
C is reported at n=2 exactly as drafted, with a one-line note that seed 2
trained to completion and was not analysed in time. That is the default, and it
requires no further decision.
