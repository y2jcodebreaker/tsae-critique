# CSCI 567 — Final Project Topic Submission

**Fall 2026** · Submitted 2026-10-09

---

## [1] Team members

| # | Full name | USC email |
|---|---|---|
| 1 | Kedar Vijay Joshi | kedarvij@usc.edu |
| 2 | Ellie Solhjou Khah | solhjouk@usc.edu |
| 3 | Chris Aument | aument@usc.edu |

Three members (the limit is four).

---

## [2] Project topic

### Area

Interpretability — specifically, whether a **temporal inductive bias** improves the
features recovered by sparse autoencoders (SAEs) trained on language-model
activations.

### Paper under analysis

Usha Bhalla, Alex Oesterling, Claudio Mayrink Verdun, Himabindu Lakkaraju and
Flavio P. Calmon.
*Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for
Interpretability.*
ICLR 2026 (Oral). arXiv:2511.05541.
Code: `github.com/AI4LIFE-GROUP/temporal-saes`.

### The paper's central claim

A standard SAE treats each token's residual-stream activation as an independent
sample, so the dictionary it learns mixes together features that describe the
current token's surface form (syntax, position, literal identity) with features
that describe the passage's ongoing meaning (topic, entity, discourse state).
T-SAE adds a contrastive term that encourages a designated subset of latents —
the "high-level" ones — to fire consistently across *adjacent* tokens, while
leaving the rest free to change token by token.

The claim is that this single architectural change buys a **self-supervised
separation of semantic from syntactic features** — no labels, no probing
classifier — and that it costs nothing in reconstruction quality.

### Why the claim deserves scrutiny

The paper's evidence is **single-run throughout**. We checked the manuscript and
the released code: the word `seed` does not appear anywhere in either, and
neither do `p-value`, `bootstrap`, `stderr` or `replicate`. Every number in the
paper is one training run of one configuration.

That matters because the load-bearing effects are small:

- The smoothness gaps over the strongest baseline (Matryoshka, high-level split)
  are **0.03** on Pythia-160m and **0.05** on Gemma2-2b.
- The high-vs-low feature-split separation that the paper leans on is **0.08**
  (Pythia) and **0.05** (Gemma) for T-SAE; for Matryoshka it is **+0.01** and
  **−0.03**, i.e. it reverses sign on Gemma.
- The ablation grid (Table 2, 4 variants × 6 metrics) reports effects spanning
  **0.00 to 0.11**, and **two ablated variants beat the configuration the paper
  advocates** on its own semantics and context metrics.

With no variance estimate anywhere, there is no way for a reader to tell which of
these differences a second random seed would survive. This is not a criticism of
the idea — the idea is a good one — it is a gap in the evidence for it.

### What we will do

1. **Seeded replication of the core result.** Retrain T-SAE and the baselines
   from the authors' released code with five random seeds each, on Pythia-160m
   and (budget permitting) Gemma2-2b, and report every headline metric as a
   mean with a standard error rather than a point. This tells us which of the
   reported gaps are separable from training-run noise.

2. **Seeded replication of the ablation study.** The same treatment for the
   seven configurations in the ablation grid, so we can answer the question the
   single-run table cannot: **is the configuration the paper ships actually its
   best one**, or is the apparent ordering of variants within seed noise?

3. **A resolution floor for future work.** Because multiple seeds give us the
   run-to-run variance directly, we can report how many seeds are needed to
   resolve an effect of a given size on each metric — a concretely reusable
   standard for ablation studies in this subfield. We will also check whether
   the temporal loss itself makes training *more* or *less* stable across
   seeds, which is an interesting question about the method in its own right and
   is not addressed in the paper.

### Why this is the right size for the course

The authors' code runs, the models are small, and the metrics are already
implemented, so the engineering risk is in re-running and re-harnessing rather
than in reimplementation. The dominant cost is roughly **forty SAE training
runs**, which fits the stated budget of about 100 A100-hours per team. The
analysis — variance estimation, hypothesis testing across the grid, and the
power calculation — is new work done for this course and is where the
intellectual contribution sits.

The result is informative **either way**. If the effects survive five seeds, the
paper's claim is strengthened and we have supplied the error bars it is missing.
If they do not, we have identified which specific conclusions in an ICLR oral
are under-supported, and why. Neither outcome depends on our experiment
succeeding in any particular direction.

---

## Checkpoint plan

| Date | Milestone |
|---|---|
| 2026-10-17 | Code running end to end; task split finalized |
| 2026-10-20 | One timed Pythia-160m training run; extrapolate the compute budget and freeze scope |
| — | Full seeded sweep, then analysis and write-up |

---

*AI tool usage will be disclosed in the report appendix as required. AI tools were
used here to help read the paper and check the released code for seed handling;
the critical analysis, the experimental design and all conclusions are our own.*
