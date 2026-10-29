# CSCI 567 Final Project — Reading Packet

**Our paper:** Bhalla, Oesterling, Mayrink Verdun, Lakkaraju & Calmon,
*Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability*,
**ICLR 2026 (Oral)**.

- arXiv: https://arxiv.org/abs/2511.05541
- Code + trained SAEs: https://github.com/AI4LIFE-GROUP/temporal-saes

**Their claim.** Standard SAEs treat tokens independently and so recover token-local, noisy features.
Adding a *temporal contrastive loss* — pushing high-level latents to activate consistently across
adjacent tokens — lets an SAE disentangle **semantic** from **syntactic** features self-supervised,
recovering smoother, more coherent concepts without hurting reconstruction.

**Setup.** Pythia-160m (layer 8) and Gemma2-2b (layer 12); 16k-wide SAEs, BatchTopK, k=20, with a
20%/80% high/low feature split. Trained on Pile subsets; evaluated on MMLU, Wikipedia, FineFineWeb.
Baselines: BatchTopK SAEs and Matryoshka SAEs.

---

## Our angle — which of the paper's reported effects survive seeding?

**The paper reports no random seeds.** Verified by exhaustive search of the full text (4,216 lines):
`seed` 0 hits, `random seed` 0, `multiple runs` 0, `p-value` 0, `bootstrap` 0, `replicate` 0,
`stderr` 0. **Every number is a single training run.** The twelve `±` symbols are standard
deviations *across latents* for autointerpretability scores, not across training runs.

**Table 2 is the ablation table, and it is where the project lives.** Differences between each
ablation and the normal T-SAE, Pythia-160m:

| ablation | FVE | Frac Alive | Smooth (High) | Semantics | Context | Syntax |
|---|---|---|---|---|---|---|
| Random Contrastive | 0.0 | −0.05 | 0.0 | −0.02 | **+0.11** | −0.10 |
| 50:50 Split | −0.01 | +0.01 | 0.0 | **+0.02** | **+0.09** | −0.08 |
| 10:90 Split | 0.0 | −0.07 | −0.02 | −0.01 | +0.01 | +0.01 |
| No Contrastive | +0.01 | +0.06 | +0.07 | −0.07 | −0.10 | +0.01 |

Three observations:

1. **24 effects, all single-seed**, ranging from 0.00 to 0.11.
2. **Two ablations beat the advocated configuration on its own metrics** — Random Contrastive on
   Context (+0.11), and 50:50 Split on both Context (+0.09) and Semantics (+0.02). The authors note
   this for Random Contrastive but ship the other configuration.
3. **Several effects sit at the resolution limit** — Smooth(High) is `0.0, 0.0, −0.02, +0.07`.
   Without seeds, three of those four are indistinguishable from zero.

### The objective

**Produce a seeded version of Tables 1 and 2.** Establish which of the paper's design claims are
distinguishable from training noise, and whether the configuration it advocates is in fact the best
of the five.

```
  configs   T-SAE, No-Contrastive, Random-Contrastive, 50:50, 10:90, Matryoshka, BatchTopK
  seeds     N per config
  models    Pythia-160m (primary), Gemma2-2b (confirmatory, budget permitting)
  outputs   seeded Table 1 + seeded Table 2, with intervals
```

| outcome | what we report |
|---|---|
| most effects survive | The paper's design choices are **validated** at a level it never demonstrated. A real contribution. |
| the small effects wash out | We identify **which** of the 24 reported effects are not separable from noise — the most consequential outcome. |
| ablation ordering changes | The advocated configuration is **not** the best; we say which is, and under which metric. |

> We are **not** out to discredit an ICLR Oral. Single-seed reporting is near-universal in SAE work;
> we are measuring something the field routinely omits, on a paper whose core idea is good enough
> that people will build on it. "How much and where", not "yes or no".

### Two additions that cost no extra compute

**1. How many seeds does an SAE ablation study need?** Once we have $N$ runs per config we have the
variance for free, so we can answer: *to resolve an effect of size $0.08$ at this noise level you
need $k$ seeds.* **This is a power calculation on data we already generated** — zero extra compute —
and it turns "this paper's evidence is thin" into **"here is the standard the field should use."**

**2. Is T-SAE more or less seed-stable than the baselines?** If the temporal loss *reduces*
run-to-run variance, that is a **positive** finding for the paper even if the mean gap is noisy.
Also free, and it makes the report read as measurement rather than prosecution.

### Scope freeze — decided 2026-10-09

> ⚠️ **Do not add anything beyond the above until (a) one Pythia-160m training run has been timed
> and (b) we know who is actually working.** In particular **skip the paper's own future-work
> suggestion** (multiple temporal hierarchies / a 3-way feature split): genuinely interesting and
> cheap on Pythia-160m, but it is **a new method, not an analysis of theirs**, and the assignment
> asks for the latter.
>
> **Revisit on 10/20** with data about the team rather than hope. Ambitious-and-unfinished scores
> below tight-and-complete.

### Pre-registration

Before any runs, we write down what interval width would make us call an effect real. This keeps
the analysis honest given that we **like** this paper.

## Why this paper, and why now

- **ICLR 2026 Oral** — focused, main-conference, very recent.
- **Positive claim** — much better critique target than a negative result.
- **Small models** — Pythia-160m means ~30 SAE trainings fit inside our 100 A100-hour budget.
  The experiment and the budget match.
- **Code and trained SAEs released**, so reproduction starts from a working pipeline.

## Budget sketch (~100 A100-hours/team)

| hours | task |
|---|---|
| ~15 | set up repo, reproduce Table 1 single-seed |
| ~35 | multi-seed training: 3 methods × N seeds on Pythia-160m |
| ~35 | seed sweep on Gemma2-2b if Pythia shows an effect; probing-split replication (App. C.1) |
| ~15 | slack |

---

## What to read

| # | Paper | Depth | Why |
|---|---|---|---|
| 1 | **Temporal Sparse Autoencoders** — https://arxiv.org/abs/2511.05541 | **Read properly** | The target. Focus on §4.3 Table 1 and the ablations in §4.6 / Table 2. |
| 2 | **Gemma Scope** — Lieberum et al. (2024) — https://arxiv.org/abs/2408.05147 | **Skim intro + §2** | Background on what SAEs are and how they are trained/evaluated. |
| 3 | **Are Sparse Autoencoders Useful? A Case Study in Sparse Probing** — Kantamneni et al., ICML 2025 — https://arxiv.org/abs/2502.16681 | **Skim** | The strongest sceptical result on SAEs, and a model of careful baseline design. Useful context for why "does this effect survive scrutiny" is the live question in this field. |
| 4 | **Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers** — Heap et al. — https://arxiv.org/abs/2501.17727 | **Optional** | Precedent for critiquing SAE claims with proper controls. |

## Before anyone proposes an angle — check these first

| idea | status |
|---|---|
| "the contrastive loss isn't doing the work" | **Already ablated** — Table 2, "No Contrastive" row |
| "adjacent-token pairs are arbitrary" | **Already ablated** — Table 2, "Random Contrastive" row |
| "the 20/80 feature split is tuned" | **Already ablated** — Table 2, 50:50 and 10:90 rows |
| "reconstruction quality is worse" | Authors acknowledge it; Table 1 is framed as a sanity check, not a win |

**All four are ablated — but every one at N=1.** That is the point: the ablations exist, they are
just not resolved. Our contribution is resolution, not novelty of question.
