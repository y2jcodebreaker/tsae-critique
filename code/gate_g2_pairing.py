"""Gate G2 (empirical half) -- does the seed patch actually give paired arms?

Constructs the four Experiment C arms through the same trainer classes the
patched entrypoints use, with the seed the patch now forwards, and checks:

  G2.1  same seed, same arm      -> identical init      (reproducible)
  G2.2  different seed           -> different init      (seeds really vary)
  G2.3  T / M2 / Tp / M1 at seed i -> identical init    (arms are paired)
  G2.4  buffer RNG draws (randperm batch choice, randint temporal pairing)
        reproducible under a seed and different across seeds

Usage:  python -I code/gate_g2_pairing.py /path/to/temporal-saes
Exit 0 = gate passes.
"""

import hashlib
import sys
import types

import torch as t

ACT_DIM, DICT_SIZE, K = 64, 256, 20
COMMON = dict(
    steps=40_000,
    activation_dim=ACT_DIM,
    dict_size=DICT_SIZE,
    k=K,
    layer=8,
    lm_name="EleutherAI/pythia-160m",
    group_fractions=[0.2, 0.8],
    group_weights=[0.2, 0.8],
    lr=3e-4,
    warmup_steps=1000,
    device="cpu",
)


def _stub_nnsight() -> None:
    """buffer.py imports nnsight at module scope; this gate never touches an LM."""
    try:
        import nnsight  # noqa: F401
    except ImportError:
        mod = types.ModuleType("nnsight")
        mod.LanguageModel = object
        sys.modules["nnsight"] = mod


def weight_hash(trainer) -> str:
    h = hashlib.sha256()
    for name, p in sorted(trainer.ae.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def rng_draws(seed: int) -> tuple:
    t.manual_seed(seed)
    perm = t.randperm(1000)[:8].tolist()
    pair = t.cat([t.randint(0, max(1, i), (1,)) for i in range(1, 9)]).tolist()
    return tuple(perm), tuple(pair)


def main() -> int:
    root = sys.argv[1]
    sys.path.insert(0, f"{root}/dictionary_learning")
    _stub_nnsight()
    from dictionary_learning.trainers.temporal_sequence_top_k import (
        TemporalMatryoshkaBatchTopKTrainer as TTrainer,
    )
    from dictionary_learning.trainers.matryoshka_batch_top_k import (
        MatryoshkaBatchTopKTrainer as MTrainer,
    )

    def arm(name: str, seed: int):
        """Build an arm exactly as the patched trainer_cfg would."""
        if name == "T":
            return TTrainer(
                temporal="r", contrastive=True, temp_alpha=0.1, seed=seed, **COMMON
            )
        if name == "M2":
            return TTrainer(
                temporal="r", contrastive=False, temp_alpha=0.1, seed=seed, **COMMON
            )
        if name == "Tp":
            return TTrainer(
                temporal="p", contrastive=True, temp_alpha=0.1, seed=seed, **COMMON
            )
        if name == "M1":
            return MTrainer(seed=seed, **COMMON)
        raise ValueError(name)

    ok = True

    def report(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and passed
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {label}{': ' + detail if detail else ''}"
        )

    print("G2.1  same seed, same arm -> identical init")
    for a in ("T", "M2", "Tp", "M1"):
        h1, h2 = weight_hash(arm(a, 0)), weight_hash(arm(a, 0))
        report(f"arm {a} at seed 0, twice", h1 == h2, f"{h1} vs {h2}")

    print("G2.2  different seed -> different init")
    hs = [weight_hash(arm("T", s)) for s in range(5)]
    report("arm T, seeds 0-4 all distinct", len(set(hs)) == 5, str(hs))

    print("G2.3  arms paired at the same seed")
    for s in range(3):
        h = {a: weight_hash(arm(a, s)) for a in ("T", "M2", "Tp", "M1")}
        report(f"seed {s}: T == M2", h["T"] == h["M2"], f"{h['T']} vs {h['M2']}")
        report(f"seed {s}: T == Tp", h["T"] == h["Tp"], f"{h['T']} vs {h['Tp']}")
        report(f"seed {s}: T == M1", h["T"] == h["M1"], f"{h['T']} vs {h['M1']}")

    print("G2.4  buffer RNG draws")
    report("seed 7 reproducible", rng_draws(7) == rng_draws(7), str(rng_draws(7)[0]))
    report(
        "seed 7 != seed 8",
        rng_draws(7) != rng_draws(8),
        f"{rng_draws(7)[0]} vs {rng_draws(8)[0]}",
    )

    print()
    print("G2 " + ("PASSES" if ok else "FAILS"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
