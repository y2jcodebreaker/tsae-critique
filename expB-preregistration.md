# Experiment B — pre-registration

**Written 23 Oct 2026, before any Experiment B data existed.** Criteria and falsifier
are fixed. Amendments go above the results, dated, not folded in.

## What we are testing

The context probe is T-SAE's largest reported win (+0.12 to +0.17 over the strongest
non-temporal baseline). We read their code
(`src/experiments/probing.py:84-89`, `src/data.py:105`) and found:

- the probe uses **160 documents x 25 tokens** = 4000 rows, label = document index
- the train/test split is a **token-level** shuffle, 3000/1000
- so each document scatters ~19 tokens into train and ~6 into test
- probability a document is absent from training: `0.25^25 ≈ 9e-16`

The task therefore grades the probe on held-out tokens from documents it has already
memorised. The task genuinely cannot be done without having seen the document — that
is inherent to how it is posed — so this is not cheating. The claim we test is
narrower: **a task built this way measures recognition of a memorised per-document
fingerprint, and the reported margin does not survive a split that forbids
memorisation.**

## Three arms

| Arm | Split | Purpose |
|---|---|---|
| **B1 replication** | token-level, 3000/1000, 160-way | reproduce their setup and confirm the high accuracy is real |
| **B2 document-disjoint** | 160 train docs vs 160 **disjoint** test docs, pairwise same-document classification | the discriminating test |
| **B3 training-free** | held-out documents only, same-document retrieval AUC, no fitting at all | removes the probe as a confound entirely |

B2 reframes the task because predicting an unseen document's ID is impossible by
construction: given two token representations, decide same document or not.

Every arm is run on **T-SAE high / low / full and the Gemma Scope baseline**, because
the claim under test is a *margin*, not an absolute number.

## Pre-registered prediction

Let `M = accuracy(T-SAE high) - accuracy(Gemma Scope baseline)` in each arm.

| Outcome | Reading |
|---|---|
| `M` large in B1 **and** holds in B2/B3 | the representation has a general notion of "same context". Their claim stands; **our memorisation account is wrong and we say so.** |
| `M` large in B1 but **collapses toward zero** in B2/B3 | the margin was recognition of memorised fingerprints, not transferable context structure |
| `M` small in B1 too | we have failed to reproduce their setup; B1 is a gate, so stop and debug |

## Falsifier

The memorisation account is **falsified** if T-SAE's margin over the baseline in B2
and B3 is at least half its margin in B1, with non-overlapping bootstrap intervals.

## Gates (stop if one fails)

1. **G1 — replication.** B1 accuracy for T-SAE must be far above the 1/160 = 0.625%
   chance level and broadly consistent with the paper's reported range. If B1 does not
   reproduce, nothing downstream is interpretable.
2. **G2 — disjointness.** Train and test document sets in B2/B3 must share zero
   documents. Asserted in code, not assumed.
3. **G3 — balance.** B2's positive and negative pair classes must be balanced, so
   accuracy is comparable to a 50% chance level.
4. **G4 — baseline validity.** The Gemma Scope baseline must beat chance in B1. If the
   baseline cannot do the task at all, there is no margin to measure.

## Fixed configuration

```
activations    Gemma-2-2b layer 12, last 25 tokens of each document
               (their src/activations.py:27 reads the LAST tokens)
documents      320 Pile documents of >= 500 tokens, context 500, BOS dropped
               -> 160 for the train set, 160 disjoint for the test set
               (160 chosen to match their 4000 // 25)
probe          sklearn LogisticRegression, default settings, seed fixed
B2 pair features  elementwise |x1 - x2| concatenated with x1 * x2
B2 pairs       20,000 train / 20,000 test, balanced
B3 metric      ROC AUC of cosine similarity for same-document vs different-document
               token pairs, held-out documents only
error bars     1000 bootstrap resamples over documents
```

## Known limits, stated in advance

- Gemma Scope is JumpReLU, T-SAE is Matryoshka BatchTopK. Matched on model, layer,
  width and approximate sparsity; not on gating. A matched control needs Experiment C.
- One released checkpoint, no training seeds.
- Our documents are Pile documents, not their MMLU/FineFineWeb/Wikipedia inputs — and
  note that two of those three loaders **do not run** in the released code, so an exact
  reproduction of their probe inputs is not currently possible.
- B1 is a reproduction of their *procedure* on our data, not of their *numbers*.

---

## Amendment 1 — 23 Oct 2026, before the 320-document run

**Added arm B4, and downgraded B3.**

A smoke test on 50 train / 50 held-out documents (from the Experiment A activations)
showed B2 and B3 disagreeing: the T-SAE margin retained 6.4% of its B1 value in B2 but
77.4% in B3.

On inspection **B3 is weak evidence and should not have been pre-registered as
discriminating.** It asks whether tokens from the same sequence have similar codes,
which is what the contrastive loss directly optimises. T-SAE winning there is close to
tautological and speaks to whether the loss works, not to whether the context probe
measures transferable structure. B3 is retained and reported, but is no longer treated
as a test of the memorisation account.

**B4** is added because it does discriminate. The contrastive loss acts on *adjacent*
tokens only, so:

- if the advantage is **local smoothing**, it should shrink sharply for token pairs
  far apart within a document
- if it is genuine **document-level** structure, it should hold at any gap

B4 is the same training-free cosine AUC as B3, on held-out documents only, stratified
by gap: near pairs (1-3 tokens apart) versus far pairs (15-24 apart). Negatives are
drawn from different documents in both strata and matched in count.

**Added prediction.** `AUC_near - AUC_far` for T-SAE's high block, relative to the same
quantity for the baseline:

| Outcome | Reading |
|---|---|
| T-SAE's near-minus-far drop is much larger than the baseline's | the advantage is local smoothing, consistent with the memorisation account |
| T-SAE's drop matches the baseline's, advantage held at both gaps | genuine document-level structure; the memorisation account is wrong for B4 |

The original B1-B3 criteria above are unchanged and remain the primary record.
