# Experiment code — CSCI 567 T-SAE project

Everything that produced the numbers in `expA-results.md`, `expA2-results.md`
and `expB-results.md`. All three ran on a laptop (M1 Pro, 16 GB, MPS) in about
fifteen minutes total, excluding downloads.

**Keep this in the project directory, not in a temp folder.** The first copy
lived in `/private/tmp` and was deleted by macOS cleanup five days later. The
results survived only because they had been written into `project/*.md`.

## Project Organization

```
➜  code git:(update/chris/packages) ✗ tree -L 2
.
├── README.md
├── __pycache__
│   ├── _block_torchvision.cpython-312.pyc
│   └── _block_torchvision.cpython-316.pyc
├── ckpt
├── data
├── dist
│   ├── code-0.1.0-py3-none-any.whl
│   └── code-0.1.0.tar.gz
├── hf
│   ├── CACHEDIR.TAG
│   ├── blobs
│   └── models--google--gemma-2-2b
├── justfile
├── pyproject.toml
├── requirements-before.txt
├── requirements.txt
├── results
├── scripts
│   ├── block_fve.py
│   ├── bootstrap_b4.py
│   ├── collect_activations.py
│   ├── context_probe.py
│   └── spectral_cka.py
├── src
│   ├── _block_torchvision.py
│   └── code
└── uv.lock

11 directories, 17 files
```

## Files

| file                     | what it does                                                       |
| ------------------------ | ------------------------------------------------------------------ |
| `_block_torchvision.py`  | environment shim, see Gotchas                                      |
| `collect_activations.py` | pulls Gemma-2-2b layer-12 activations from streamed Pile documents |
| `spectral_cka.py`        | **Experiment A** — slow/fast CKA                                   |
| `block_fve.py`           | **Experiment A2** — per-block reconstruction by frequency band     |
| `context_probe.py`       | **Experiment B** — four-arm context probe                          |
| `bootstrap_b4.py`        | **Experiment B** — document-level bootstrap for B3/B4              |

## Inputs to fetch

```bash
# T-SAE's released Gemma SAE (the only model they released)
#   https://huggingface.co/alex-oesterling/temporal-saes -> trainer_0/ae.pt
#
# Baseline: Gemma Scope, layer 12, width 16k, average_l0_22
#   l0=22 chosen as the closest available match to T-SAE's k=20
#   google/gemma-scope-2b-pt-res -> layer_12/width_16k/average_l0_22/params.npz
#
# Gemma-2-2b itself is gated: accept the licence on HF first.
# Weights are ~9.7 GB in fp32. Needs an HF token with access.
```

## Running

```bash
CACHE=./hf
TSAE=./ckpt/ae.pt
GS=./hf/.../layer_12/width_16k/average_l0_22/params.npz

# Experiment A and A2 share one activation set
python collect_activations.py --n-seq 100 --cache-dir $CACHE --out acts_100.pt
python spectral_cka.py --acts acts_100.pt --tsae $TSAE --gemmascope $GS
python block_fve.py    --acts acts_100.pt --tsae $TSAE --gemmascope $GS

# Experiment B needs 320 documents, last 25 tokens each
python collect_activations.py --n-seq 320 --keep-last 25 \
       --cache-dir $CACHE --out acts_b_320x25.pt
python context_probe.py --acts acts_b_320x25.pt --tsae $TSAE --gemmascope $GS
python bootstrap_b4.py  --acts acts_b_320x25.pt --tsae $TSAE --gemmascope $GS
```

Collection is the slow part: roughly 8 minutes for 100 documents, 25 for 320.
Every analysis script runs in well under a minute, except `context_probe.py`
(about 3 minutes, dominated by the 160-way logistic regressions).

## Gotchas that cost time the first run

**torchvision.** The installed torchvision is ABI-incompatible with torch 2.11
(`RuntimeError: operator torchvision::nms does not exist`) and transformers
imports it en route to Gemma2, surfacing as a misleading
`Could not import module 'Gemma2ForCausalLM'`. `_block_torchvision.py` stubs it
out without touching any installed package. Import it before transformers.

**Pile shards.** `monology/pile-uncopyrighted`'s main branch ships zstd shards
and needs the `zstandard` package. Use `revision="refs/convert/parquet"`
instead — identical content, no extra dependency. Already set in
`collect_activations.py`.

**Layer number.** Priors in Time §6.1 says "Layer 15" for Gemma; their config
file says `layer: 12`. Twelve is correct, and is also where T-SAE's released
Gemma checkpoint lives, which is what makes the two directly comparable.

**Reading their Table 1.** The model labels are rotated text that extracts from
the PDF as a garbled `Gemma Pythia` / `2-2b 160m` straddling both row groups.
Confirm which block is which using a second column — Fraction Alive is 0.87/0.89
for Pythia and 0.78/0.76 for Gemma.

## Things the code records that are easy to lose

`spectral_cka.py` prints a note that **gate G1 was mis-specified**: its >0.8
threshold is unreachable, because an orthogonal roughly-even split caps CKA to
either half near 0.71. It is left as written rather than moved after seeing
data.

`context_probe.py` prints a warning that **margins are not comparable across
arms** — B1 is 160-way with chance 0.00625, B2 to B4 are binary with chance
0.5. Only B4 near-versus-far is like-for-like, which is why it carries the
conclusion.

## Not yet written: Experiment C

Needs a GPU. Train a Matryoshka BatchTopK SAE at **width 16384, k=20,
`group_fractions [0.2, 0.8]`** — identical to T-SAE except for the contrastive
term — on Pythia-160m layer 8, across 3 to 5 seeds, then re-run `block_fve.py`
against it. That single model both makes Experiment A2 conclusive and supplies
the matched baseline the seeded replication needs.

Starting point is their own repo (`github.com/AI4LIFE-GROUP/temporal-saes`),
where `dictionary_learning/demo_config.py` has `random_seeds = [0]` — the
multi-seed plumbing exists and exactly one seed was ever used.
