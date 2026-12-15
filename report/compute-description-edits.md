# Proposed edits to report.tex — compute description only

Drafted 15 Dec 2026. **Description of what ran, not analysis.** Every number
below is measured and traceable to `expC-runlog.md`. No claim about what C
*shows* appears here; those sentences are left for whoever writes the C results.

Six places in `report/report.tex` now describe compute that did not happen. They
are listed in file order with exact before/after text.

---

## 1. Abstract, line 43 (last sentence)

The report currently promises an experiment as future work when it has partly run.

**Before**
> The decisive seeded, matched-baseline experiment (C) is pre-registered and awaiting GPU time.

**After (n = 2; swap "two" for "three" if seed 2 lands)**
> The decisive seeded, matched-baseline experiment (C) was pre-registered and then run in reduced form: two arms at two paired seeds rather than four arms at five, after the GPU allocation fell through and a self-funded replacement exhausted its credit mid-run.

---

## 2. Experiment C design, line 90

Two factual errors now: the arm count and the budget. The committed-budget
sentence describes an allocation that was never used.

**Before**
> ... with five \emph{paired} seeds (shared initialisation and token order) ... Committed budget $\approx$2{,}430 of 10{,}000 credits ($\approx$3{,}070 if the optional Gemma arm runs).

**After**
> ... with \emph{paired} seeds (shared initialisation and token order). Resource amendments reduced this to two arms, \textbf{T} and \textbf{M1}, at 40{,}000 steps: T vs.\ M1 is the confirmatory contrast and the only one the available compute could buy (Amendments 3, 3a, 4). Training ran on a single rented RTX 4090 at \$0.89/GPU-hour under a \$25 self-imposed cap, not on the NSF ACCESS allocation.

---

## 3. Experiment C status, line 163

**Before**
> Status at submission of this draft: pre-registered; G0 closed; G1--G5 pending GPU access.

**After**
> Status at submission: G0--G3 closed; G1 and G2 passed, G3 fired and its fallback was adopted. T and M1 were trained at 40{,}000 steps on paired seeds; the arms' saved configurations differ in exactly the intervention (\texttt{trainer\_class}, \texttt{dict\_class}, \texttt{temporal}) and agree on all nineteen other trainer keys and the entire activation-buffer configuration, including the seed. G5 (power) is not applicable at the achieved sample size; the T$_{\text{adj}}$ arm reached no checkpoint and is reported as untested.

---

## 4. Limitations, line 173 — two new items

Insert after (v). Renumber (vi) accordingly.

> (vi) C was pre-registered for five paired seeds and delivered two. Three of nine launched runs reached a checkpoint and two were transferred off the rented machines before the credit ran out and the machines were destroyed; the pre-registered significance tests over seeds are therefore reported as not performed rather than as null. Per-sequence intervals from the surviving pairs describe variability across sequences within a pair of runs, not across runs.
>
> (vii) Our timing gate G3 projected 2.25 GPU-hours per 40{,}000-step run from a two-point slope at 1{,}100 and 1{,}500 steps on one arm and one host. Measured: 3.22 h for the temporal arm, 1.77 h for the baseline, and a 17.8\% difference between two nominally identical RTX 4090 hosts. The gate's arithmetic was right and its method was not, which is why the budget bought fewer runs than planned.

---

## 5. Acknowledgements, line 180

**This one is a correctness issue, not a style one.** The allocation was
obtained and set up but supplied none of the compute reported here. Thanking it
for compute it did not provide would be false.

**Before**
> Compute was provided through NSF ACCESS allocation CIS262089 on Jetstream2 at Indiana University. We thank the CSCI 567 course staff.

**After**
> An NSF ACCESS allocation (CIS262089) on Jetstream2 at Indiana University was obtained and configured for this project, but no GPU instance became available within the project window; the Experiment C runs reported here were trained on self-funded rented hardware instead. We thank the CSCI 567 course staff.

If the allocation did supply anything at all — a login node, test instances,
A/A2/B work — say so specifically rather than dropping the acknowledgement.
Fatemeh's setup work should stay credited in the contributions line either way,
since it was done and the failure was not hers.

---

## 6. Appendix table, line 208

**Before**
> Experiment C (planned) & ... 4 arms $\times$ 5 paired seeds; one A100 (NSF ACCESS CIS262089)

**After**
> Experiment C (as run) & Pythia-160m layer 8; width 16{,}384 (hardcoded, not the $32\times$ expansion the CLI advertises); $k{=}20$; split and group weights [0.2, 0.8]; lr $3\times10^{-4}$ (hardcoded); 40k steps; $\alpha{=}0.1$; 2 arms $\times$ 2 paired seeds; one RTX 4090, self-funded

Change the row label from "planned" to "as run".

---

## Two things for the team to decide

**Width.** `--expansion-factor 32` is dead in both entrypoints; `dict_size` is
hardcoded to 16{,}384, so the real expansion on Pythia-160m's 768 dimensions is
21.33$\times$. The table already says 16{,}384, so it is right -- but if the
prose anywhere says "32$\times$ expansion", that is wrong.

**AI disclosure, line 231.** The current wording covers understanding the paper,
writing and debugging experiment code, GPU setup, and polishing prose. The gate
records, the amendments and the run log in this repository were drafted with the
same assistance and are factual records rather than analysis, but if the report
quotes or relies on them, the disclosure should say so explicitly. That is a
call for the three of you, not for me.
