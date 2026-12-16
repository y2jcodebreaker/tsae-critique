# Experiment C — run-time record

Companion to `expC-preregistration.md` (design, amendments) and
`expC-gates-G1-G2.md` (pre-launch gates). This file records what the hardware
actually did, including the one incident that required a mid-flight patch.

## Hardware

Two RunPod pods, one RTX 4090 each, after NSF ACCESS/Jetstream2 proved
unavailable (see Limitations). Peak reported use ~9.5 GB of 24 GB, consistent
with the <5 GB working set G3 projected plus allocator slack. Both pods run the
same image and the same commit of `tsae-critique`; G2's parameter hashes were
recomputed independently on pod 1 and matched pod 0 byte for byte
(`1353adfcde3b4289`, ...), which is what licenses sharding a paired design
across two machines.

Sharding is by job index: with the seed-major loop over
`seeds 0 1 2 x arms T M1 Tp`, pod 0 takes even indices and pod 1 odd.

| pod | id | jobs |
|---|---|---|
| 0 | `e2914ed9c8ef` | T_s0, Tp_s0, M1_s1, T_s2, Tp_s2 |
| 1 | `65b4f9dcc31a` | M1_s0, T_s1, Tp_s1, M1_s2 |

Launch: both pods entered the training loop within one minute of each other,
2026-12-14 ~20:23 UTC.

## Measured cost per run

G3 projected 2.25 GPU-h per 40,000-step run from the 1100/1500-step two-point
slope. The first completed runs give:

| arm | wall | vs projection |
|---|---|---|
| T (`--temporal r --contrastive`) | 11,610 s = **3.22 h** | +43% |
| M1 (`train_baseline.py`) | 6,362 s = **1.77 h** | -21% |

The projection was taken on the temporal entrypoint and carried over to all
arms, so it was wrong in both directions: it understated T and overstated M1.
The two-point slope assumes a constant marginal per-step cost; over 40,000
steps the temporal buffer's refill pattern evidently is not constant at the
rate the first 1,500 steps suggested. **This is a defect in G3's method, not in
its arithmetic**, and it is the honest reason the budget moved.

Revised total: pod 0 ~14.7 h, pod 1 ~10.0 h, ~24.7 GPU-h. Within the $25 cap
only if pod 1 is terminated as soon as its last run lands rather than left idle
until pod 0 finishes.

## Incident 1 — `M1_seed0` logged `FAIL(rc=1)`, checkpoint intact

`expC-log.tsv` on pod 1 records:

```
M1_seed0  M1  0  40000  6362  FAIL(rc=1)  2026-12-14T22:10:05+00:00
```

**The run is complete.** Evidence:

- the progress bar reads `100%|...| 40000/40000 [1:45:54<00:00, 6.29it/s]`;
- `/workspace/ckpt/M1_seed0/trainer_0/ae.pt`, 100,734,544 bytes, written 22:10;
- `config.json`, 1,081 bytes, written 20:24 at trainer construction.

The non-zero exit comes from code that runs strictly *after* `trainSAE`
returns. `train_baseline.py:226` reloads the checkpoint for a post-hoc
`eval_saes`:

```python
ae, trainer_cfg = load_dictionary(f"../../checkpoints/{args.run_name}/trainer_0", device)
```

The path is hardcoded and ignores `--save-path`, so it cannot find a checkpoint
the CLI was told to write elsewhere:

```
FileNotFoundError: '../../checkpoints/M1_seed0/trainer_0/config.json'
```

`train_temporal.py` has no post-training eval block at all, which is why T and
Tp exit 0 and only M1 does not. Same species as G1c and G3c: an interface that
accepts an argument some other part of the file then disregards.

### Patch

Applied on **both** pods 2026-12-14 ~23:50 UTC, before `M1_seed1` began on pod
0 (~02:50 UTC 15 Dec) and well before `M1_seed2` on pod 1:

```python
    raise SystemExit(0)  # EXPC-C: skip post-training eval_saes; its path is hardcoded and we do not use its output
    ae, trainer_cfg = load_dictionary(f"../../checkpoints/{args.run_name}/trainer_0", device)
```

The eval is cut rather than repointed, for two reasons. Its output would be
**asymmetric** — only M1 has the block, so T and Tp would never produce the
comparable number, and an eval available for one arm of a paired contrast is
not usable in that contrast. And it costs GPU time on a run already over
budget.

**This patch cannot affect any trained artifact.** It sits after `trainSAE`
has returned and saved; it touches no autoencoder, no data stream, no seed, no
optimizer state. The three T/Tp checkpoints trained before it was applied and
the M1 checkpoints trained after are therefore directly comparable, and
`M1_seed0` — trained under the unpatched file — needs no re-run. `run_expC.sh`
skips any run whose `ae.pt` exists, so it is skipped automatically.

The `FAIL(rc=1)` row is left in `expC-log.tsv` unedited: that file is the raw
machine log and is more useful honest than tidy. This section is the
interpretation.

## Collection

The two pods have **separate filesystems** and terminating a pod destroys its
disk. Before terminating either: pull all checkpoints from both, and merge the
two `expC-log.tsv` files, each of which records only its own pod's runs.

## Artifact verification — the C2 pair at seed 0

`T_seed0` and `M1_seed0` were pulled off their respective pods on 2026-12-14
(`runpodctl send`/`receive`) into `ckpt/`, both 100,734,544 bytes. The
remaining seven runs were still training; this pair alone is the C2 contrast at
seed 0 and was used to validate the analysis path before the rest landed.

### State dicts are schema-identical

Both hold the same seven tensors:

| key | shape | dtype |
|---|---|---|
| `W_enc` | (768, 16384) | float32 |
| `b_enc` | (16384,) | float32 |
| `W_dec` | (16384, 768) | float32 |
| `b_dec` | (768,) | float32 |
| `k` | scalar | int32 |
| `threshold` | scalar | float32 |
| `group_sizes` | (2,) | int64 |

`k = 20` and `group_sizes = [3276, 13108]` in both (0.2 x 16384 = 3276.8, floored;
the two sum to 16384). `threshold` is learned and differs as expected:
T 1.179814, M1 1.035698.

**Consequence for the analysis code.** `block_fve.py` and `spectral_cka.py`
were written for A2, where the external reference was Gemma Scope: a `.npz`
whose JumpReLU forward is `x @ W_enc + b_enc`, with no pre-decoder-bias
subtraction. M1 is not that. It comes from the same `dictionary_learning`
codebase as T and carries an identical schema, so **the M1 baseline must go
through the same forward as T** --
`relu((x - b_dec) @ W_enc + b_enc)` gated at `threshold` -- not through the
Gemma Scope branch. Routing it through the `gs` branch would silently subtract
no bias and return a plausible but wrong reconstruction, biased toward making
the baseline look worse, i.e. toward flattering this critique. Noted here
because the error would not raise.

### Trainer configs differ only in the intervention

Diffing `config.json` across the two runs, over both the `trainer` and `buffer`
blocks:

| key | T_seed0 | M1_seed0 |
|---|---|---|
| `trainer_class` | `TemporalMatryoshkaBatchTopKTrainer` | `MatryoshkaBatchTopKTrainer` |
| `dict_class` | `TemporalMatryoshkaBatchTopKSAE` | `MatryoshkaBatchTopKSAE` |
| `temporal` | `"r"` | *absent* |
| `wandb_name` | `...-T_seed0_trainer_0` | `...-M1_seed0_trainer_0` |

**Every other key is identical**, including `seed: 0`, `lr: 3e-4`,
`steps: 40000`, `auxk_alpha: 0.03125`, `warmup_steps: 1000`,
`threshold_beta: 0.999`, `threshold_start_step: 1000`, `top_k_aux: 384`,
`activation_dim: 768`, `dict_size: 16384`, `group_fractions: [0.2, 0.8]`,
`group_weights: [0.2, 0.8]`, `group_sizes: [3276, 13108]`, `k: 20`, `layer: 8`,
`lm_name`, and the entire buffer block (`n_ctxs: 1000`, `ctx_len: 256`,
`refresh_batch_size: 512`, `out_batch_size: 8192`, `io: "out"`).

Two things follow. First, `seed: 0` appears in the saved artifact, so the
two-line seed patch is confirmed to have taken effect in the recorded config
and not only in the G2 hash check. Second, this is stronger matched-arm
evidence than G2 produced: G2 showed the two arms start from identical
parameters, while this shows they were configured identically in everything
except the intervention under test. C2 is matched on all of it.

### Provenance gap — `contrastive` and `temp_alpha` are not recorded

Neither flag appears in `config.json`. T was run with
`--contrastive --temp_alpha 0.1`, but the saved config is indistinguishable
from what arm M2 (`--temporal r` without `--contrastive`) would have written:
same `trainer_class`, same `temporal: "r"`, no record of the contrastive term
or its weight. **A checkpoint from this codebase cannot be told from its own
config whether the contrastive loss was active.** Provenance here rests on the
run name and on `code/run_expC.sh` in this repository, which is why the exact
command per arm is recorded there rather than reconstructed later. Same species
as the dead-argument findings: the interface records less than it appears to.

## Incident 2 — credit exhaustion, both pods terminated 15 Dec 2026

At 01:50 UTC both pods were confirmed alive and training (`e2914ed` on
`Tp_seed0`, `65b4f9d` on `Tp_seed1`, both at 100% GPU). Shortly after, the
account's credit was exhausted and RunPod terminated both. Termination destroys
the pod volume; both were gone from the console, not merely stopped, so no
volume recovery was possible.

Final state of the nine-run design:

| run | wall | status |
|---|---|---|
| `T_seed0` | 11,610 s | complete, **held locally** |
| `M1_seed0` | 6,362 s | complete, **held locally** |
| `T_seed1` | 9,855 s | complete, logged `ok` at 00:54:20 UTC, **lost with the volume** |
| `Tp_seed0` | ~2.5 h in | lost |
| `Tp_seed1` | ~1 h in | lost |
| `M1_seed1`, `T_seed2`, `Tp_seed2`, `M1_seed2` | — | never started |

Three runs reached a checkpoint; two were off the pods in time.

### Why the budget ran out before the design finished

Not overspend against the cap — the $25 cap was set before launch and was never
raised. The failure is in the projection of what it bought, and it compounded
three ways:

1. **G3's two-point slope understated the temporal arms by 43%** (2.25 h
   projected, 3.22 h measured on `e2914ed`). The method assumes constant
   marginal per-step cost and was fitted over steps 1100-1500.
2. **It was fitted on one arm and applied to all.** M1 came in at 1.77 h, 21%
   *under* projection, so the error was not a uniform scaling.
3. **The two hosts differed by 17.8%** on identical work (`T_seed0` 11,610 s on
   `e2914ed` vs `T_seed1` 9,855 s on `65b4f9d`), a term the single-host gate
   could not see at all.

None of these was visible before launch from a gate run on one arm, on one
host, over 400 steps. The lesson for any future version of G3 is that a timing
gate must span the arms it will be used to price and, when the design is
sharded, more than one host.

### Collection, in hindsight

The one procedural thing that worked: `T_seed0` and `M1_seed0` were pulled at
~23:58 UTC on 14 Dec, as soon as a complete pair existed, rather than at the
end. The stated reason at the time was to validate the analysis path early. It
also happens to be the only reason any Experiment C data exists. Had collection
waited for the design to finish, the loss would have been total.

`T_seed1` finished 56 minutes after that transfer and was never pulled.

## Restore attempt — pod `4e112fe4435b`, 15 Dec 2026

After Incident 2, $10 of credit was added and a single RTX 4090 pod deployed to
re-run the two arms the confirmatory contrast needs at the two lost seeds:
`ARMS="T M1" SEEDS="1 2"`, four runs. The stretch arm Tp is not attempted and
stays withdrawn under Amendment 4.

One pod rather than two, deliberately: it halves exposure to another credit
exhaustion, and the extra wall time is free against a Thursday deadline.

### The re-runs reproduce the lost runs, they do not merely resemble them

G2 was re-run on this host and returned the same initialisation hashes as the
two destroyed pods:

| seed | hash |
|---|---|
| 0 | `1353adfcde3b4289` |
| 1 | `665f629e20618aec` |
| 2 | `ea3608ee899578b1` |

Seed 0's hash matches the pair already held locally, which is the cross-host
check that licenses comparing a re-run against it. Seeds 1 and 2 match what the
destroyed pods used, so `T_seed1` as re-run here is the same run that was lost,
not a replacement for it. G2.3 again shows T, M1, M2 and Tp identical at each
seed, so the arms remain paired.

The EXPC-C patch to `train_baseline.py` was re-applied (the bootstrap clones the
authors' repo fresh, so the earlier patch did not carry over).

### Budget, with the rate now confirmed rather than inferred

The $0.89/GPU-h figure used throughout this file was my own back-derivation
until this point; it was checked against the RunPod console on 15 Dec and is
correct. $10 therefore buys 11.24 h. Four runs at the slower host's measured
rates need 10.6 h, plus ~0.3 h of bootstrap already billed: **about 25 minutes
of margin**. n = 2 paired seeds is the deliverable; n = 3 is a bonus contingent
on this host not being slower than the slowest one seen so far.

### Collection discipline, changed in response to Incident 2

Checkpoints are pulled **as each seed completes**, not at the end. The loop is
seed-major, so both arms of seed 1 finish before seed 2 starts, and pulling at
that boundary makes n = 2 unloseable regardless of what happens to the credit
afterwards. Incident 2 lost `T_seed1` precisely because collection was deferred;
the fix is cadence, not scale.

Loop launched 2026-12-15 19:56:49 UTC.

### Seed 1 recovered, n = 2 secured 16 Dec 00:53 UTC

| run | wall | status |
|---|---|---|
| `T_seed1` | 10,661 s = 2.96 h | ok |
| `M1_seed1` | 7,116 s = 1.98 h | ok, **exit 0** |

`M1_seed1` exiting 0 confirms the EXPC-C patch: the same entrypoint that
returned rc=1 on `M1_seed0` now completes cleanly, with the checkpoint written
as before. M1 came in 3.5% over the 6,877 s projected from the cross-host
M1/T ratio.

Both were pulled immediately on completion, while `T_seed2` trained. Verified
on arrival:

| run | sha256 (16) | seed | trainer_class |
|---|---|---|---|
| `T_seed0` | `c756ea6b981fe4c0` | 0 | `TemporalMatryoshkaBatchTopKTrainer` |
| `M1_seed0` | `88337b11cbe184f0` | 0 | `MatryoshkaBatchTopKTrainer` |
| `T_seed1` | `7658d1a69a41f0cd` | 1 | `TemporalMatryoshkaBatchTopKTrainer` |
| `M1_seed1` | `943acef6e9f1bb78` | 1 | `MatryoshkaBatchTopKTrainer` |

All four 100,734,544 bytes, all finite. `W_enc` differs between the arms within
each seed -- which it must, since G2 certified they start identical -- and
between seeds within each arm. No checkpoint was duplicated in transfer.

**Two paired seeds now exist locally and cannot be lost to another credit
failure.** Seed 2 is in progress with roughly $1.00 of margin.
