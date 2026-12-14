# Experiment C — gates G1 and G2

Run 14 Dec 2026 against a fresh clone of `github.com/AI4LIFE-GROUP/temporal-saes`
at commit `8daecb2ab39be81b7bc0f26ae62160f5fb38e822` (2025-11-14, "Update Table of
Contents" — the HEAD of `main` at the time of writing).

Both gates are static: they read the authors' code and the resolved trainer configs.
No GPU, no training. Every claim below names a file and a line and can be re-checked
in minutes.

---

## G1 — arm validity. **PASS**, with two findings.

### G1a. The shared config keys match across both entrypoints. PASS.

`train_temporal.py` (arms T, M2, Tp) and `train_baseline.py` (arm M1) build
`trainer_cfg` dicts that agree on every key they share:

| key | train_temporal.py | train_baseline.py |
|---|---|---|
| `activation_dim` | from model | from model |
| `dict_size` | `expansion_factor x activation_dim` | same |
| `lr` | `3e-4` | `3e-4` |
| `warmup_steps` | `1000` | `1000` |
| `steps` | `args.max_steps` | `args.max_steps` |
| `k` | `args.k` | `args.k` |
| `layer` | `args.layer` | `args.layer` |
| `lm_name` | `args.model` | `args.model` |
| `group_fractions` | `[0.2, 0.8]` | `[0.2, 0.8]` |
| `group_weights` | `[0.2, 0.8]` | `[0.2, 0.8]` |

The only keys present in the temporal config and absent from the baseline are
`temporal`, `temp_alpha` and `contrastive` — the three that define the temporal
apparatus. That is what a matched control requires, so the T vs M1 contrast is valid.

### G1b. The contrastive flag SWAPS the temporal loss, it does not remove it.

`trainers/temporal_sequence_top_k.py`, lines ~309-325:

```python
temp_loss = (t.abs(f_chunks[0] - f_temp_chunks[0]).sum(dim=-1)
             * x_temp_similarity * self.group_weights[0]).mean()

## Contrastive loss
if self.contrastive:
    logits_per_curr_t   = f_chunks[0] @ f_temp_chunks[0].T
    logits_per_cumsum_t = logits_per_curr_t.T
    labels = t.arange(logits_per_curr_t.shape[0], device=self.device, dtype=t.long)
    temp_loss = (F.cross_entropy(logits_per_curr_t, labels) +
                 F.cross_entropy(logits_per_cumsum_t, labels)) / 2    # overwrites
```

`temp_loss` is assigned an L1 similarity-weighted smoothness term, and the
`if self.contrastive:` branch then **overwrites** it with the InfoNCE term. So:

- `--contrastive` present: temporal loss = contrastive (InfoNCE)
- `--contrastive` absent: temporal loss = **L1 smoothness, still active**

This is G0-2 confirmed at the line level. Arm M2 is not a non-temporal control; it is
"temporal with an L1 loss in place of the contrastive one". The amended three-arm
design, which obtains the true control from `train_baseline.py` (arm M1), is the
correct response and is unaffected.

Incidental: when `--contrastive` is on, the first `temp_loss` is computed and
discarded every step. Wasted compute, no effect on results.

### G1c. `--lr` is a dead argument. The learning rate is hardcoded.

`--lr` is declared with default `1e-3` (line 132 of both entrypoints) and never read.
Both `trainer_cfg` dicts hardcode `"lr": 3e-4`. Any run that passes `--lr` silently
gets `3e-4`. This extends the G0-5 dead-argument finding. It does not threaten the
design — both arms get the same `3e-4` — but it must be reported as the actual rate,
and `--lr` must not appear in our run commands.

---

## G2 — pairing. **FAIL as the code stands.** One-line patch required before any run.

### G2a. `--seed` is declared and never used.

- `train_temporal.py` line 122: `parser.add_argument("--seed", type=int, default=42)`
- `train_baseline.py` line 122: identical
- `grep -rn 'args\.seed' .` over the whole package: **no matches**
- `trainSAE` (`training.py` line 112) has **no seed parameter**
- `training.py` performs no seeding of any kind

The only `manual_seed` calls in either entrypoint are lines 26-27, inside `eval_saes`,
and they use the fixed constant `demo_config.random_seeds[0]` rather than `args.seed`.

### G2b. The trainers DO support seeding. The entrypoints just never ask for it.

`trainers/temporal_sequence_top_k.py` lines 150, 170-172 and
`trainers/matryoshka_batch_top_k.py` lines 146, 164-166:

```python
seed: Optional[int] = None,
...
if seed is not None:
    t.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
```

Neither `trainer_cfg` dict contains a `"seed"` key, so `seed` arrives as `None` and
**no seeding happens at all**. Runs are therefore not reproducible and not pairable
across arms: the failure mode is uncontrolled nondeterminism, not identical runs.

### G2c. What the seed has to control.

Document order is deterministic — the data is a streaming HF dataset
(`monology/pile-uncopyrighted`) consumed in fixed order. The RNG-dependent parts are:

- `buffer.py` lines 242 and 425: `t.randperm(...)` chooses which cached activations
  form each batch
- `buffer.py` lines 329-330: `t.randint(...)` chooses the previous token for each
  temporal pair — this is the `--temporal r` random pairing from G0-4

Both draw from the global torch RNG, so a `t.manual_seed` inside the trainer reaches
both, provided it runs before the first batch is drawn.

### Required patch

Add one key to the `trainer_cfg` of both entrypoints:

```python
"seed": args.seed,
```

This is the "seed-split patch" the pre-registration's provenance section already
commits us to publishing. It uses a seeding path the authors wrote and left unwired;
it does not change any training behaviour beyond making it reproducible.

### G2 empirical half — run 14 Dec, **PASSES** after the patch

`code/gate_g2_pairing.py` builds all four arms through the same trainer classes the
patched entrypoints use, on CPU, and hashes the initial dictionary weights.

```
G2.1  same seed, same arm -> identical init
  [PASS] arm T  at seed 0, twice: 5c02d59f56e88e7e
  [PASS] arm M2 at seed 0, twice: 5c02d59f56e88e7e
  [PASS] arm Tp at seed 0, twice: 5c02d59f56e88e7e
  [PASS] arm M1 at seed 0, twice: 5c02d59f56e88e7e
G2.2  different seed -> different init
  [PASS] arm T, seeds 0-4 all distinct:
         5c02d59f  a93cc3cc  c81b95bf  e038d6cf  199bc064
G2.3  arms paired at the same seed
  [PASS] seeds 0,1,2: T == M2 == Tp == M1
G2.4  buffer RNG draws
  [PASS] seed 7 reproducible; seed 7 != seed 8
```

Negative controls, so that "identical hash" cannot be vacuous:

- T and M1 expose the same parameter structure — `W_enc (64,256)`, `b_enc (256,)`,
  `W_dec (256,64)`, `b_dec (64,)` — 33,088 parameters hashed, not an empty digest
- the hash changes when `dict_size` changes and when the seed changes
- T vs M1 agree under elementwise `torch.equal` on every tensor, not merely by digest

All four arms share an initialisation at a given seed because they differ in the
**loss**, not the architecture. That is exactly the pairing the design needs: any
difference in the trained models is then attributable to the loss and the data order,
with the starting point held fixed.

**Still unverified:** first-batch *token ids*. That needs the activation buffer, which
needs `nnsight` and a GPU, so it rides along with G3 rather than blocking it — the
initialisation half is the part that had to pass before spending the seed budget.

### The patch as applied

`code/seed-split.patch`, two lines, against clone commit `8daecb2`:

```diff
 train_baseline.py          train_temporal.py
     "group_weights": ...       "contrastive": args.contrastive,
+    "seed": args.seed,     +    "seed": args.seed,
```

---

## Status

| gate | verdict | blocks training? |
|---|---|---|
| G0 | closed 17 Nov, four findings | no |
| **G1** | **PASS**, two new findings (G1b confirms G0-2; G1c new) | no |
| **G2** | **PASS** after the two-line seed patch; token-id half deferred to G3 | no |
| G3 | not started | — |
