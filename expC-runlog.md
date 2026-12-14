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
