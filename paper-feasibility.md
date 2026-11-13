# Can this become a paper?

Novelty-and-contradiction check run **Oct 30, 2026**, on the specific claim, before
Experiment C is designed — the ordering `experiment-discipline` requires. Recorded
here so the pre-registration can point at it.

## Verdict

Yes, as a **TMLR paper with the Reproducibility Certification**, targeting the
**NeurIPS MLRC track** afterwards. Not a main-track paper. And not before Dec 17.

## The literature check changed the shape of the claim

Two follow-ups to T-SAE already exist, and one of them touches our headline.

**Spatio-Temporal SAEs for video** ([arXiv 2604.03919](https://arxiv.org/abs/2604.03919))
extends T-SAE from text to video, cites Bhalla et al. explicitly, and reports the
same direction we found:

| | R² | lag-1 autocorr | monosem. | probe |
|---|---|---|---|---|
| Standard SAE | 0.454 | 0.277 | 0.359 | 19.1% |
| Temporal + Matryoshka | 0.334 | 0.360 | 0.334 | 20.4% |

So "the contrastive term trades reconstruction for temporal coherence" is **no longer
ours to claim**. It is published, in another modality, independently.

**Residualized Temporal SAEs for diffusion**
([arXiv 2605.27813](https://arxiv.org/abs/2605.27813)) argues a temporal SAE on raw
activations "may spend capacity modeling linearly predictable, redundant information."
Adjacent in spirit, but it does not cite T-SAE, runs diffusion only, and never pairs
reconstruction against coherence numerically.

### What survives, and is now sharper

The video paper shares our exact weakness and does not fix it. Verified against its
full text:

1. **No matched control anywhere in the literature.** "Every +M variant includes a
   contrastive term." Standard-vs-Temporal+M differs in *both* Matryoshka grouping and
   the contrastive loss — the identical confound logged in `expA2-results.md`. So
   Experiment C would be the **first matched isolation of the contrastive term's cost
   in any modality**, not a chore.
2. **No per-block reconstruction.** They report no R² for the nested prefix separately
   from the full dictionary. Our A2 does, and finds the cost localises to the high
   block (0.639 vs 0.785 total).
3. **No frequency-band decomposition.** Absent from both papers. Our slow/fast split is
   new instrumentation: the high block keeps 86.5% of baseline slow-band fidelity but
   only 54.1% of fast-band.
4. **The code and checkpoint findings are entirely unscooped.**

## The one-sentence finding the design has to be able to fail to show

> The reconstruction cost of T-SAE's contrastive term is not spread across the
> dictionary — it is paid almost entirely by the high-capacity block, and within that
> block almost entirely in the fast-frequency band; and every published comparison that
> appears to show this cost, the video extension included, confounds it with the
> Matryoshka nesting none of them controlled for.

Incremental test: **passes.** The falsifier is real — if the matched λ=0 baseline shows
the same per-block, per-band profile, the trade is *nesting*, not the contrastive term,
and the headline dies, leaving a reproducibility note.

## Two things that could kill it, both checkable in days

1. **Their repo may already be fixed.** The code-level findings — `temp_alpha` CLI
   default 0.1 against the paper's 1.0, the contrastive branch overwriting `temp_loss`
   and dropping the `group_weights[0]` scaling, `balance_dataset` defined and never
   called, probes at the sklearn default `max_iter=100` — were read a week ago and
   **we hold no local checkout**. A critique of a bug fixed since the ICLR Oral is dead
   on arrival. Re-verify against a pinned commit SHA with line numbers before any of
   this is load-bearing.
2. **The checkpoint discrepancy needs confirming, not just asserting.** Released `ae.pt`
   is byte-identical to `ae_40000.pt` (SHA256 `2f9cab2c…`) while the config says 200,000
   steps. If true this means the released checkpoint was not trained as described, which
   is the strongest finding we have. It is also the one most likely to have an innocent
   explanation. Ask the authors.

## Venue notes (verified Oct 30, 2026)

- **TMLR** — rolling, no deadline. Accepts on "claims supported by evidence" plus "some
  part of its audience would care"; novelty explicitly not required. The Reproducibility
  Certification goes to reproduction-purposed papers that "add significant value through
  additional baselines, analysis, ablations, or insights" — we would have all four. A
  plain re-run with no generalizable insight gets rejected, so the instrument and the
  matched control are what make it acceptable.
  [acceptance criteria](https://www.jmlr.org/tmlr/acceptance-criteria.html)
- **NeurIPS MLRC** — now a full official NeurIPS track, built on TMLR acceptance; the
  2026 edition required TMLR acceptance by Sept 30, 2026, so this is an MLRC 2027 path.
  [announcement](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/)
- **ICLR 2027 Blogposts** — **due Dec 1, 2026**, decisions Mar 1, 2027. The track
  explicitly wants posts that "review past work and highlight some shortcomings."
  Feasible on the reproducibility findings alone, with no Experiment C. **Declined**:
  32 days out, compute not live until ~Nov 1, and it collides with the graded Dec 17
  report. [call](https://iclr.cc/Conferences/2027/CallForBlogPosts)

## Sequence

| window | deliverable |
|---|---|
| now → Dec 17 | Experiment C, then the 4-page course report. Exp C is needed for the grade regardless — it is 20% design + 15% execution. |
| Dec 17 → Feb | expand to ~10 pages for TMLR: related work incl. both follow-ups, a method section for the frequency-banded instrument, 5-seed statistics |
| on TMLR acceptance | MLRC 2027 |

Before anything is written: settle co-authorship with Ellie and Chris, and email the
T-SAE authors. TMLR reviewers ask whether the latter happened.
