# Experiment C — raw analysis output

Verbatim tool output, 16 Dec 2026. **Measurements only; no reading of them is
recorded here.** The pre-registered decision table is in
`expC-preregistration.md` under C2.

- activations: `acts/pythia160m_L8_ctx256_n300.pt`, (300, 255, 768), Pythia-160m
  layer 8, ctx 256, position 0 dropped, 446 Pile documents scanned
- checkpoints: T/M1 at seeds 0 and 1, 40,000 steps, verified on arrival
- commit: `3274ebd`

## block_fve.py — seed 0

```
activations (300, 255, 768) (layer 8)
reference: m1_full

=== GATES ===
G1 totals reproduce : T-SAE full FVE 0.927 (expected 0.940) -> PASS
G2 decomposition    : max rel error 2.22e-07 -> PASS
G3 nesting sanity   : high < full on 300/300 sequences -> PASS

=== FVE by frequency band (mean [95%% bootstrap over docs]) ===
reconstruction                    total             slow band             fast band
m1_full             0.933 [0.931,0.935]   0.927 [0.925,0.928]   0.897 [0.893,0.900]
m1_high             0.903 [0.900,0.906]   0.890 [0.888,0.891]   0.854 [0.848,0.859]
tsae_full           0.927 [0.925,0.928]   0.917 [0.915,0.918]   0.882 [0.878,0.886]
tsae_high           0.889 [0.886,0.892]   0.871 [0.868,0.872]   0.825 [0.819,0.831]

=== slow-minus-fast gap (the quantity under test) ===
m1_full           +0.030 [+0.027,+0.033]
m1_high           +0.036 [+0.032,+0.041]
tsae_full         +0.035 [+0.032,+0.038]
tsae_high         +0.045 [+0.041,+0.050]

contrast: tsae_high minus m1_high
high-block gap minus baseline gap: +0.010 [+0.009,+0.010]
pre-registered criterion: supported only if this exceeds +0.08 with the interval excluding it -> NOT SUPPORTED
```

## spectral_cka.py — seed 0

```
activations (300, 255, 768) (layer 8)
reference m1, keys {'W_enc': (768, 16384), 'b_enc': (16384,), 'W_dec': (16384, 768), 'b_dec': (768,), 'k': (), 'threshold': (), 'group_sizes': (2,)}

=== GATES ===
G2 split validity : max rel recon err 2.22e-07 (want <1e-4)  -> PASS
G2 energy balance : median slow/fast energy 1.735  (cut freq median 53 of 128)
G3 encoder sanity : T-SAE FVE 0.927 (expected 0.940) -> PASS
G1 sanity         : CKA(raw,slow)=0.454 CKA(raw,fast)=0.560 -> FAIL
  NOTE: G1's >0.8 threshold was mis-specified. An orthogonal ~50/50 split caps CKA to either half near 0.71, so this gate could never pass. Left as written rather than moved after the fact; see expA-results.md.

=== CKA (mean [95%% bootstrap over sequences]) ===
representation                   slow                   fast
raw               0.454 [0.449,0.459]    0.560 [0.558,0.562]
m1                0.429 [0.425,0.434]    0.552 [0.549,0.555]
m1_high           0.428 [0.424,0.432]    0.552 [0.548,0.555]
tsae_full         0.258 [0.249,0.268]    0.170 [0.165,0.175]
tsae_low          0.119 [0.113,0.125]    0.065 [0.060,0.071]
tsae_high         0.269 [0.260,0.279]    0.181 [0.177,0.186]

G4 power          : CI width on tsae_high|slow = 0.018 (want <0.40) -> PASS
```

## block_fve.py — seed 1

```
activations (300, 255, 768) (layer 8)
reference: m1_full

=== GATES ===
G1 totals reproduce : T-SAE full FVE 0.927 (expected 0.940) -> PASS
G2 decomposition    : max rel error 2.22e-07 -> PASS
G3 nesting sanity   : high < full on 300/300 sequences -> PASS

=== FVE by frequency band (mean [95%% bootstrap over docs]) ===
reconstruction                    total             slow band             fast band
m1_full             0.934 [0.932,0.935]   0.927 [0.925,0.928]   0.897 [0.892,0.900]
m1_high             0.903 [0.900,0.906]   0.890 [0.888,0.891]   0.854 [0.848,0.859]
tsae_full           0.927 [0.925,0.928]   0.917 [0.916,0.918]   0.883 [0.879,0.886]
tsae_high           0.889 [0.886,0.892]   0.871 [0.868,0.872]   0.826 [0.820,0.831]

=== slow-minus-fast gap (the quantity under test) ===
m1_full           +0.030 [+0.027,+0.033]
m1_high           +0.036 [+0.032,+0.040]
tsae_full         +0.035 [+0.032,+0.038]
tsae_high         +0.045 [+0.041,+0.050]

contrast: tsae_high minus m1_high
high-block gap minus baseline gap: +0.009 [+0.009,+0.010]
pre-registered criterion: supported only if this exceeds +0.08 with the interval excluding it -> NOT SUPPORTED
```

## spectral_cka.py — seed 1

```
activations (300, 255, 768) (layer 8)
reference m1, keys {'W_enc': (768, 16384), 'b_enc': (16384,), 'W_dec': (16384, 768), 'b_dec': (768,), 'k': (), 'threshold': (), 'group_sizes': (2,)}

=== GATES ===
G2 split validity : max rel recon err 2.22e-07 (want <1e-4)  -> PASS
G2 energy balance : median slow/fast energy 1.735  (cut freq median 53 of 128)
G3 encoder sanity : T-SAE FVE 0.927 (expected 0.940) -> PASS
G1 sanity         : CKA(raw,slow)=0.454 CKA(raw,fast)=0.560 -> FAIL
  NOTE: G1's >0.8 threshold was mis-specified. An orthogonal ~50/50 split caps CKA to either half near 0.71, so this gate could never pass. Left as written rather than moved after the fact; see expA-results.md.

=== CKA (mean [95%% bootstrap over sequences]) ===
representation                   slow                   fast
raw               0.454 [0.449,0.459]    0.560 [0.558,0.562]
m1                0.426 [0.422,0.431]    0.556 [0.552,0.559]
m1_high           0.425 [0.421,0.429]    0.555 [0.551,0.558]
tsae_full         0.257 [0.248,0.266]    0.169 [0.164,0.174]
tsae_low          0.122 [0.115,0.129]    0.065 [0.060,0.070]
tsae_high         0.268 [0.259,0.278]    0.181 [0.177,0.186]

G4 power          : CI width on tsae_high|slow = 0.018 (want <0.40) -> PASS
```

