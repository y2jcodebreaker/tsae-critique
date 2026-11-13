# Compute plan — NSF ACCESS / Jetstream2

Source: course announcement @224, "GPU Compute for Course Project" (Oct 30, 2026).
Allocation: NSF ACCESS project **CIS262089**, Jetstream2 (Indiana University).
Guide: `github.com/Saipraneet/jetstream2-guide`.

## Standing obligations

- **Register (all three of us, today).** ACCESS ID at
  `identity.access-ci.org/new-user`, institution USC, log in with NetID. Then
  submit the ACCESS username at `forms.gle/8iYymq2PkgfhabPC7`. A TA adds the
  account within a day, plus up to four hours to activate.
- **One instance for the team.** Everyone does the client setup; exactly one
  person runs `js2 launch`. After that anyone can `js2 start` / `js2 stop` / log in.
- **`js2 stop` when you stop working.** This is the whole budget discipline.
- **Acknowledge NSF ACCESS and Jetstream2 (Indiana University) in the final
  report.** Add it to the acknowledgements, not the appendix.
- Course work only; nothing served to the public internet. Course staff SSH key
  is installed on the instance by their setup script, by design.
- Everything is deleted after grades. Push code to git; pull results with
  `js2 pull-results`.

## The budget

10,000 credits for the semester, no refills. Billed per hour the instance
*exists*, not per hour it computes.

| machine | rate | hours from 10,000 credits |
|---|---|---|
| default 10 GB slice | 16/hr | 625 |
| full A100 | 64/hr | 156 |
| H100 | 128/hr | 78 |

The project guideline is ~100 A100-hours of real work, so the slack is for
mistakes, not for extra experiments.

### The dominant risk is not the experiments

| forgotten instance, full A100 | credits | share of budget |
|---|---|---|
| 2 h (the auto-shelve backstop) | 128 | 1.3% |
| overnight, ~12 h | 768 | 7.7% |
| a two-day weekend | 3,072 | 30.7% |
| a three-day weekend | 4,608 | 46.1% |

Auto-shelve fires only at **0% GPU use *and* nobody logged in**, for two hours.
A detached session or a stuck process defeats both halves of that condition.
Do not rely on it.

## What our experiments actually need

Experiment C is small: Pythia-160m (d_model 768, layer 8) and a width-16384
SAE, about 25M parameters. We are calendar-bound, not compute-bound.

Estimates below are **placeholders to be replaced by one timed run**, per the
announcement's own advice and the usual gate discipline.

| stage | machine | est. hours | est. credits |
|---|---|---|---|
| setup, reproduce their pipeline, debug | 10 GB slice | 20 | 320 |
| **gate: time one seed, 40k steps** | full A100 | 2 | 128 |
| 5 seeds × 2 arms (contrastive / not) | full A100 | 15 | 960 |
| re-run A2 and B against all checkpoints | 10 GB slice | 4 | 64 |
| Gemma-2-2b work, if we keep any | full A100 | 10 | 640 |
| **committed** | | **51** | **≈2,110** |
| remaining for mistakes | | | ≈7,890 |

### Three decisions that follow from this

**1. Train to 40,000 steps, not the config's 200,000.** The released `ae.pt` is
byte-identical to `ae_40000.pt` (SHA256 `2f9cab2c…`) while the config claims
200,000 steps. Matching the checkpoint we are actually comparing against is
both the correct comparison and 5× cheaper. Record the discrepancy; do not
silently adopt either number.

**2. Never cache activations to disk.** At 40k steps × 4096 tokens, 164M tokens
× 768 dims × 2 bytes is ≈252 GB, and the 200k-step version is ≈1.26 TB. Stream
them through the repo's activation buffer and recompute per seed. This is the
same constraint that made `collect_activations.py` stream the Pile rather than
download it.

**3. Pair the seeds across arms.** Their `demo_config.py` has
`random_seeds = [0]`, one global seed driving both weight init and data order.
For a paired contrastive-vs-not comparison we want arm A and arm B at index *i*
to share init *and* token order, so the only difference is the loss term. That
needs the data seed split out from the init seed — a small patch, worth doing
before the first real run rather than after.

### On the 10 GB slice versus the full A100

The slice is presumably a partition of the same card, so credits *per unit of
work* are roughly a wash. Its real advantage is that **idle time is 4× cheaper**,
and most of our hours will be hours where the GPU waits on us — reading
tracebacks, fixing a loader, deciding what to run. Debug on the slice. Move to
the full A100 only for throughput-bound runs, where finishing sooner is the
point, and for Gemma-2-2b, whose fp32 weights (~9.7 GB) will not leave room on
a 10 GB slice.

## Help

Post in the compute folder with the output of `js2 list` and the full error.
TA office hours, or the Friday discussion section, 4:30–5:20pm, SGM 124 — all
TAs present. Windows users need WSL.
