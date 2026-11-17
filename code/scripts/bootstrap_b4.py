"""Bootstrap intervals for Experiment B's training-free arms (B3, B4).

Resampling is over HELD-OUT DOCUMENTS, which is the sampling unit. Resampling
pairs instead would ignore within-document correlation and understate the
intervals.

The quantity the conclusion rests on is a difference of differences:

    delta = [AUC_near(rep) - AUC_far(rep)] - [AUC_near(base) - AUC_far(base)]

The main run found T-SAE's near-to-far degradation SMALLER than the baseline's,
i.e. delta < 0. Each replicate resamples one set of documents and evaluates
every representation on it, so the comparison is PAIRED.

Similarity matrices are precomputed once (4000 x 4000 per representation),
which is why 1000 replicates take ~20 seconds rather than hours.

B1 and B2 fit probes and are far too slow to bootstrap this way; they are
reported without intervals, and that is stated in expB-results.md.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common.device import profile_phase

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

N_TRAIN_DOCS = 160
N_PAIRS = 4000
NEAR = (1, 3)
FAR = (15, 24)


def encode_tsae(sd: dict, x: torch.Tensor) -> torch.Tensor:
    pre = torch.relu((x - sd["b_dec"]) @ sd["W_enc"] + sd["b_enc"])
    return pre * (pre > sd["threshold"])


def encode_jumprelu(p: dict, x: torch.Tensor) -> torch.Tensor:
    pre = x @ p["W_enc"] + p["b_enc"]
    return pre * (pre > p["threshold"])


def similarity_matrix(codes: np.ndarray) -> np.ndarray:
    """Cosine similarity between every pair of held-out token positions."""
    flat = codes.reshape(-1, codes.shape[-1]).astype(np.float32)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    unit = flat / np.where(norms == 0, 1.0, norms)
    return unit @ unit.T


def sample_pairs(
    doc_ids: np.ndarray, n_tok: int, gap: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced pairs drawn only from `doc_ids` (one bootstrap resample)."""
    lo, hi = gap
    half = N_PAIRS
    d = rng.choice(doc_ids, half)
    g = rng.integers(lo, hi + 1, half)
    start = rng.integers(0, np.maximum(1, n_tok - g))
    pos = np.stack([d * n_tok + start, d * n_tok + start + g], axis=1)

    uniq = np.unique(doc_ids)
    d1, d2 = rng.choice(uniq, half), rng.choice(uniq, half)
    bad = d1 == d2
    while bad.any():  # redraw collisions
        d2[bad] = rng.choice(uniq, bad.sum())
        bad = d1 == d2
    neg = np.stack(
        [
            d1 * n_tok + rng.integers(0, n_tok, half),
            d2 * n_tok + rng.integers(0, n_tok, half),
        ],
        axis=1,
    )

    idx = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(half), np.zeros(half)]).astype(int)
    return idx, y


def auc_from_sims(sims: np.ndarray, idx: np.ndarray, y: np.ndarray) -> float:
    return float(roc_auc_score(y, sims[idx[:, 0], idx[:, 1]]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--tsae", type=Path, required=True)
    ap.add_argument("--gemmascope", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--profile", action="store_true", help="print phase timings")
    args = ap.parse_args()

    with profile_phase("load input files", enabled=args.profile):
        blob = torch.load(args.acts, map_location="cpu", weights_only=True)
        sd = torch.load(args.tsae, map_location="cpu", weights_only=True)
        gs_raw = np.load(args.gemmascope)
    acts = blob["acts"].float()
    n_doc, n_tok, _ = acts.shape
    held = acts[N_TRAIN_DOCS:]
    n_held = held.shape[0]
    logger.info("held-out documents: %d x %d tokens", n_held, n_tok)

    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    n_hi = int(sd["group_sizes"][0])
    gs = {k: torch.tensor(gs_raw[k]).float() for k in gs_raw.files}

    flat = held.reshape(-1, held.shape[-1])
    with profile_phase("encode held-out activations", enabled=args.profile):
        with torch.no_grad():
            f_t = encode_tsae(sd, flat)
            f_gs = encode_jumprelu(gs, flat)

    reps = {
        "gemmascope": f_gs,
        "tsae_full": f_t,
        "tsae_low": f_t[:, n_hi:],
        "tsae_high": f_t[:, :n_hi],
    }
    logger.info(
        "precomputing similarity matrices (%d x %d each)",
        n_held * n_tok,
        n_held * n_tok,
    )
    with profile_phase("precompute similarity matrices", enabled=args.profile):
        sims = {
            k: similarity_matrix(v.reshape(n_held, n_tok, -1).numpy())
            for k, v in reps.items()
        }
    del reps, f_t, f_gs

    rng = np.random.default_rng(0)
    acc: dict[str, list[float]] = {}
    with profile_phase("bootstrap AUC confidence intervals", enabled=args.profile):
        for b in range(args.boot):
            docs = rng.integers(0, n_held, n_held)  # resample documents
            if np.unique(docs).size < 2:
                continue
            idx_n, y_n = sample_pairs(docs, n_tok, NEAR, rng)
            idx_f, y_f = sample_pairs(docs, n_tok, FAR, rng)
            for name, s in sims.items():
                acc.setdefault(f"{name}|near", []).append(auc_from_sims(s, idx_n, y_n))
                acc.setdefault(f"{name}|far", []).append(auc_from_sims(s, idx_f, y_f))
            if (b + 1) % 200 == 0:
                logger.info("  %d/%d replicates", b + 1, args.boot)

    def ci(v: list[float]) -> str:
        a = np.array(v)
        lo, hi = np.percentile(a, [2.5, 97.5])
        return f"{a.mean():.4f} [{lo:.4f},{hi:.4f}]"

    logger.info(
        "\n=== AUC, bootstrap over held-out documents (%d reps) ===",
        len(acc["tsae_high|near"]),
    )
    logger.info("%-12s %26s %26s", "rep", "near (gap 1-3)", "far (gap 15-24)")
    for name in ["gemmascope", "tsae_full", "tsae_low", "tsae_high"]:
        logger.info(
            "%-12s %26s %26s", name, ci(acc[f"{name}|near"]), ci(acc[f"{name}|far"])
        )

    base_drop = np.array(acc["gemmascope|near"]) - np.array(acc["gemmascope|far"])
    logger.info("\n=== near-minus-far degradation ===")
    logger.info("%-12s %26s", "gemmascope", ci(list(base_drop)))
    for name in ["tsae_full", "tsae_low", "tsae_high"]:
        drop = np.array(acc[f"{name}|near"]) - np.array(acc[f"{name}|far"])
        logger.info("%-12s %26s", name, ci(list(drop)))

    logger.info("\n=== delta = (rep degradation) - (baseline degradation) ===")
    logger.info("negative means the representation degrades LESS with distance")
    for name in ["tsae_full", "tsae_low", "tsae_high"]:
        drop = np.array(acc[f"{name}|near"]) - np.array(acc[f"{name}|far"])
        delta = drop - base_drop
        lo, hi = np.percentile(delta, [2.5, 97.5])
        sign = "excludes 0" if (lo < 0) == (hi < 0) else "SPANS 0"
        logger.info("%-12s %+.4f [%+.4f,%+.4f]  %s", name, delta.mean(), lo, hi, sign)

    logger.info("\n=== margin over baseline at each gap ===")
    for name in ["tsae_full", "tsae_low", "tsae_high"]:
        for part in ["near", "far"]:
            m = np.array(acc[f"{name}|{part}"]) - np.array(acc[f"gemmascope|{part}"])
            lo, hi = np.percentile(m, [2.5, 97.5])
            logger.info("%-12s %-5s %+.4f [%+.4f,%+.4f]", name, part, m.mean(), lo, hi)


if __name__ == "__main__":
    main()
