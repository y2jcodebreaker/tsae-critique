# T-SAE project — brainstorm + plan

Working doc. Informal on purpose. Updated 22 Oct 2026.

Paper: Bhalla, Oesterling, Mayrink Verdun, Lakkaraju & Calmon, *Temporal Sparse
Autoencoders*, ICLR 2026 (Oral). arXiv:2511.05541.
Code: `github.com/AI4LIFE-GROUP/temporal-saes` (cloned, it's small — 34 Python files).

---

## What the paper says

A sparse autoencoder takes a language model's internal activations and tries to split
them into human-readable "features". The standard complaint is that SAEs mostly find
surface stuff — punctuation, word shapes, "the word 'The' at the start of a sentence" —
instead of meaning.

T-SAE adds one term to the loss. It reserves 20% of the dictionary as "high-level"
features and pushes those to stay consistent across neighbouring tokens. The intuition
is nice: meaning changes slowly across a passage, grammar changes every word. So if you
force some features to be slow, they should end up semantic.

Their claim: this separates meaning from grammar for free, no labels, and it doesn't
hurt reconstruction.

The idea is genuinely good. It's an ICLR oral and it deserves to be. We're not here to
dunk on it.

**One thing that makes our life easy:** their Matryoshka baseline uses the *same* nested
objective and the *same* 20/80 split (§4.1). So T-SAE minus Matryoshka = the contrastive
term and nothing else. Clean comparison, and it means any explanation we propose has to
be about that term specifically.

---

## Stuff we noticed

### 1. The syntax cost is way bigger than they let on

Their text (§4.2) says there's "little-to-no performance drop for syntactic
information." Then you open the appendix figures and read the bars. T-SAE vs the best
non-temporal baseline, k=10:

| Probing dataset | Semantics | Context | Syntax |
|---|---|---|---|
| FineFineWeb | +0.06 | +0.17 | **−0.15** |
| MMLU | +0.065 | +0.13 | **−0.16** |
| Wikipedia | +0.045 | +0.12 | **−0.21** |

The thing they lose is 2-4x the thing they gain, in every dataset, at every sparsity
level, and it's described as basically free. This is probably our single strongest
observation.

(Numbers are read off the rendered figures, so ±0.02. We should pull exact values from
the repo before anything goes in writing.)

Credit where due — Chris called the syntax drop before we had the numbers.

### 2. The "context" probe is measuring something much dumber than it sounds

This one took reading the actual code. They run three probes, and two of them are fine:

| Probe | Rows | Documents | Tokens per doc |
|---|---|---|---|
| Semantics | 4000 | 4000 | 1 (the last one) |
| Syntax | 4000 | 4000 | 1 (the last one) |
| **Context** | 4000 | **160** | **25** (the last 25) |

Semantics and syntax take one token from each of 4000 different documents. No leakage
possible, every row is its own document. Fine.

Context is 160 documents × 25 tokens, and the label is literally "which of these 160
documents did this token come from." They shuffle at the **token** level and cut
3000/1000 (`src/experiments/probing.py:84-89`). So each document drops ~19 tokens into
train and ~6 into test. Odds that any document is missing from training: about 1 in
10^15.

So the probe memorises all 160 documents and then gets graded on held-out tokens from
documents it already knows.

We should NOT call this cheating. The task genuinely can't be done without seeing the
document — that's inherent to how it's posed. The fair version of the criticism is:
a task built this way measures "can you recognise a document fingerprint," not anything
about context or meaning, the paper never says so, and **it's their biggest win**
(+0.12 to +0.17).

### 3. Seeds

We'd thought there were none at all. Not quite — the code does seed, but:

```python
# dictionary_learning/demo_config.py:62
random_seeds = [0]
```

A list with one entry, and every training script reads index 0. So the plumbing for
multiple seeds is already sitting there and exactly one seed was ever used.

Good news for us: turning that into `[0,1,2,3,4]` is a one-line change.

The probing script has no seed at all (bare `np.random.shuffle`, bare
`LogisticRegression()`), so their probe splits aren't even reproducible run to run.

### 4. Their smoothness metric doesn't measure what it's being used for

Table 2, the "No Contrastive" row (which swaps the contrastive loss for a plain L2
temporal penalty): **smoother by 0.07**, but **worse on semantics by 0.07** and
**worse on context by 0.10**.

So smoothness and semantic quality move in opposite directions in their own ablation —
yet the headline evidence for the semantic claim is a smoothness gap (0.03 on Pythia,
0.05 on Gemma over Matryoshka's high-level split). Good material for the critique
section. Not a hypothesis on its own.

### 5. Possible sign error — needs checking

§4.6's prose says the random-contrast variant gives "a large increase in performance on
the context task and a large decrease in performance on the syntax task." Figure 11
shows the opposite, and the magnitudes (0.11, 0.10) match Table 2 exactly. Looks like a
flipped sign convention between the caption and the prose. **Verify in their eval code
before we put this in writing.**

---

## Ideas we considered and dropped

Writing these down so nobody re-proposes them in three weeks.

**Contamination (Chris's).** Wikipedia really is inside the Pile, so the SAE did train on
the eval text — the instinct was sound. Two problems though. First, fixing it means
retraining every SAE from scratch (filter the corpus, re-extract activations for both
models, retrain all three SAE types across seeds) which is our entire 100 GPU-hours
before we probe anything, and the LM underneath stays contaminated regardless since we
aren't retraining Pythia or Gemma. Second and worse: contamination hits all three SAEs
equally, so it can't explain why T-SAE beats Matryoshka — and that gap is the whole
thing we're trying to account for. Checked it against their own figures too: if
contamination drove the gain it should be biggest on Wikipedia. It's the same there as
on MMLU and FineFineWeb, slightly smaller even. Keep as one line in limitations.

**"It's the 20/80 split."** Dead. Matryoshka uses the same split, and §4.6 already
ablates 50:50 and 10:90.

**"T-SAE keeps more features alive."** Dead on the numbers. Fraction Alive, T-SAE vs
Matryoshka: 0.87 vs 0.89 on Pythia, 0.78 vs 0.76 on Gemma. Matched, and *worse* on
Pythia.

**"Smoothness is circular."** Refuted by their own Table 2, see point 4 above.

**Chris's snapping-windows / recurring-theme-layers idea.** Genuinely interesting, but
the project guide says outright we're not meant to invent a new method. Park it as an
extension if we finish early.

---

## Our hypothesis

Their probes read the **last** tokens of each document (`src/activations.py:27`). Their
loss makes high-level features persist across neighbouring tokens. Put those together
and the high-level block at the final token is a **running summary of what came before**,
not a description of the current token.

That one fact predicts all three results and their relative sizes:

| Probe | What the label is | What a running summary does |
|---|---|---|
| Semantics | document topic, read off the last token | helps → **+0.05** |
| Context | which of 160 docs, all seen in training | is a near-constant per-document fingerprint, exactly what a memorised lookup wants → **+0.12 to +0.17** |
| Syntax | part of speech of that one token | says nothing about *this* token → **−0.15 to −0.21** |

So: the contrastive loss reallocates 20% of the dictionary from describing tokens to
summarising context. That buys document-level labels and costs token-level ones. It's a
capacity trade, not the discovery of semantic structure — and the paper reports the trade
as near-free.

**The objection to have ready:** reconstruction barely moves (FVE within ~0.01), which
looks like it breaks a capacity-trade story. It doesn't — the other 80% reconstructs the
residual, so the total holds up while the high-level block gets less useful per token.
A TA will ask this first.

---

## Plan of action

### Experiment 1 — pooling control (no GPU, no retraining)

**Updated 22 Oct after checking what they actually released.** They put exactly one SAE
on HuggingFace (`alex-oesterling/temporal-saes`): the Gemma-2-2b T-SAE they advocate —
layer 12, 16384 features, k=20, `group_fractions [0.2, 0.8]`, and `"seed": null` right
there in its config. No baselines, nothing for Pythia, none of the ablation variants.

So we can't pool "a vanilla SAE" of theirs — they didn't ship one. Pulling a BatchTopK
from SAEBench would work but it wouldn't share their data stream, which breaks
*change one thing at a time*.

Better design, using their own model. T-SAE has two blocks: the 20% high-level block
carries the contrastive loss, the 80% low-level block carries **none**. And `probing.py`
already accepts `--chunk 0` (high), `--chunk 1` (low), `--chunk 2` (both).

| Condition | Contrastive loss? | Pooled? |
|---|---|---|
| high block, unpooled | yes | no |
| **low block, pooled over w tokens** | **no** | **yes** |

Same SAE, same training run, same data, same activations — a perfectly matched control
with zero retraining. Sweep w in {1, 2, 4, 8, 16}.

|  | If the paper's right | If we're right |
|---|---|---|
| Semantics | pooling the low block stays at baseline — the gain needs the contrastive loss | pooled low block matches the high block at some w |
| Syntax | — | pooled low block keeps good syntax, because pooling at probe time doesn't burn dictionary capacity |

If pooling the untouched low-level block reproduces the gains, pooling is *sufficient*
and the contrastive loss is not *necessary*. That's the hypothesis, tested for free.

### Experiment 2 — document-disjoint context probe (no GPU)

Re-split the context probe by document instead of by token. Since predicting an unseen
document's ID is impossible by construction, reframe as a pairwise task: *given two
tokens, same document or not?* — trained on one set of documents, tested on completely
unseen ones.

|  | If the paper's right | If we're right |
|---|---|---|
| Context margin | survives in some form — the representation has a general notion of "same context" | collapses — the fingerprint was memorised, not learned |

### Experiment 3 — seeded replication (this is where the GPU goes)

Change `random_seeds` to five entries, retrain T-SAE + Matryoshka + BatchTopK on
Pythia-160m, re-run the full eval. Report means and standard errors instead of points.
Then the ablation grid if hours remain.

Guide says minimum 3 seeds, 5 preferred. Start with Pythia, only add Gemma if the budget
allows — Gemma2-2b is above the ~1B comfortable scale for a single 40GB A100 anyway.

### Order

1 and 2 first, because they need no GPU and could have results before the check-in.
3 after, because it's the expensive one and we want the harness trustworthy first.

### Budget sanity

100 A100-hours total. Guide's suggested split: ~15 setup/reproduce, ~35 replicate the key
figure across settings and seeds, ~35 our own experiment, rest for things going wrong.
Experiments 1 and 2 cost ~0, which leaves most of it for 3.

---

## Dates (these are the course's, not ours)

| When | What |
|---|---|
| **Fri 30 Oct**, discussion section | Check-in. One-page summary, central claim in a sentence, key experiments described, **draft alternative hypothesis**, code located and set up. Not separately graded but the TAs' feedback is how we find out if we're off. |
| Fri 20 Nov, discussion section | Full draft + preliminary results |
| ~Thu 17 Dec | Final report — **4 pages**, excl. references and appendix |

Report is 4 pages, not 8. The 8-page thing in the guide refers to the paper you pick.

Grading: understanding the claim 20% · critical examination 25% · alternative hypothesis
15% · experimental design 20% · execution & reporting 15% · clarity 5%.

All three outcomes score the same — paper's right, we're right, or inconclusive. We're
graded on reasoning and honesty, not on the direction of the result.

---

## To do before the 30th

- [ ] Pull exact probing numbers from the repo so the syntax table isn't eyeballed
- [ ] Check the Table 2 sign convention in their eval code
- [ ] Get the A100 / NSF ACCESS account set up (announced on Piazza, October discussion section)
- [ ] Decide who owns which experiment
- [ ] Write the one-pager

## Open questions

- Does `α` (temporal loss weight) get swept anywhere? §4.1 says 1.0 for everything and
  the ablation table doesn't vary it. If not, that's a tuning-asymmetry angle we haven't
  used yet.
- Can we get a Pythia-160m baseline cheaply? Nothing is released for Pythia, but it's a
  160m model so training SAEs for it is the cheap end of Experiment 3.

---

## Reproducibility gaps in their repo

Their README documents four experiments and ships two.

| Experiment | Status |
|---|---|
| Probing | `src/experiments/probing.py` — present |
| TSNE | `src/experiments/tsne.py` — present |
| Dataset understanding (§4.5) | README gives a full command line for `src/experiments/alignment_study.py`. **The file is not in the repo.** |
| Sequence interpretability (Figs 1, 4) | "(Under construction!)" |
| Steering (Appendix B.2, Table 7) | "(Under construction!)" |

The alignment-study one is the sharpest — they document how to run it, with an example
invocation, and the script doesn't exist. Worth a line in the report, though it's a
side-point, not the argument.
