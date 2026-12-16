"""Experiment B: does T-SAE's context-probe margin survive a document-disjoint split?

Four arms, all run on T-SAE high / low / full and a Gemma Scope baseline,
because the claim under test is a MARGIN, not an absolute number:

  B1  their split  - token-level shuffle, 160-way document ID (replication gate)
  B2  our split    - 160 train docs vs 160 DISJOINT test docs, pairwise
                     same-document classification
  B3  no probe     - held-out documents only, ROC AUC of cosine similarity
  B4  no probe,    - the same AUC stratified by how far apart the two tokens
      stratified     are. The contrastive loss acts on ADJACENT tokens only, so
                     local smoothing predicts the advantage collapses for
                     distant pairs. THIS IS THE DECISIVE ARM.

Feature selection in B1 and B2 reimplements their `quiver_arrows`
(src/experiments/probing.py:13-29): top-K per class by *signed* mean
difference, unioned, with their hardcoded K = 10.

Outcome: the memorisation account was REFUTED. B4 found T-SAE's margin grows
with token distance rather than collapsing. See project/expB-results.md, and
bootstrap_b4.py for the intervals.

Caveats recorded in the results file: B3 is near-tautological for T-SAE (it
measures the training objective), and B2's feature selection is fitted on the
training documents so it transfers poorly for every method.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from common.device import profile_phase

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

SEED = 0
K_PER_CLASS = 10  # their hardcoded value
N_TRAIN_DOCS = 160  # their 4000 // 25
N_PAIRS = 8000
MAX_SELECTED = 2500  # cap so pair features stay in memory


def quiver_arrows(
    labels: np.ndarray, acts: np.ndarray, k: int = K_PER_CLASS
) -> np.ndarray:
    """Their feature selector: top-k per class by signed mean difference."""
    top: set[int] = set()
    for cls in np.unique(labels):
        mask = labels == cls
        mean_diff = acts[mask].mean(axis=0) - acts[~mask].mean(axis=0)
        top.update(np.argsort(mean_diff)[-k:].tolist())
    return np.array(sorted(top))


def encode_tsae(sd: dict, x: torch.Tensor) -> torch.Tensor:
    pre = torch.relu((x - sd["b_dec"]) @ sd["W_enc"] + sd["b_enc"])
    return pre * (pre > sd["threshold"])


def encode_jumprelu(p: dict, x: torch.Tensor) -> torch.Tensor:
    pre = x @ p["W_enc"] + p["b_enc"]
    return pre * (pre > p["threshold"])


def _make_pairs(
    codes: np.ndarray, n_pairs: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Balanced same-document / different-document index pairs."""
    n_doc, n_tok, _ = codes.shape
    half = n_pairs // 2
    docs = rng.integers(0, n_doc, half)
    a, b = rng.integers(0, n_tok, half), rng.integers(0, n_tok, half)
    pos = np.stack([docs * n_tok + a, docs * n_tok + b], axis=1)

    d1 = rng.integers(0, n_doc, half)
    d2 = (d1 + rng.integers(1, n_doc, half)) % n_doc  # guaranteed different
    neg = np.stack(
        [
            d1 * n_tok + rng.integers(0, n_tok, half),
            d2 * n_tok + rng.integers(0, n_tok, half),
        ],
        axis=1,
    )

    idx = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(half), np.zeros(half)]).astype(int)
    perm = rng.permutation(idx.shape[0])
    return idx[perm], y[perm]


def arm_b1(codes: np.ndarray, rng: np.random.Generator, n_docs: int) -> float:
    """Their protocol: token-level shuffle over the documents, N-way probe."""
    n_doc, n_tok, _ = codes.shape
    flat = codes.reshape(n_doc * n_tok, -1)
    labels = np.repeat(np.arange(n_doc), n_tok)
    order = rng.permutation(flat.shape[0])
    n_train = int(flat.shape[0] * 0.75)
    tr, te = order[:n_train], order[n_train:]

    sel = quiver_arrows(labels[tr], flat[tr])[:MAX_SELECTED]
    probe = LogisticRegression(max_iter=1000, random_state=SEED)
    probe.fit(flat[tr][:, sel], labels[tr])
    return float(probe.score(flat[te][:, sel], labels[te]))


def arm_b2(codes: np.ndarray, rng: np.random.Generator, n_docs: int) -> float:
    """Document-disjoint: fit on the first set's documents, test on the other."""
    train_codes, test_codes = codes[:n_docs], codes[n_docs:]
    assert train_codes.shape[0] == test_codes.shape[0], "doc sets must match"

    n_tok = train_codes.shape[1]
    tr_labels = np.repeat(np.arange(train_codes.shape[0]), n_tok)
    tr_flat = train_codes.reshape(-1, train_codes.shape[-1])
    sel = quiver_arrows(tr_labels, tr_flat)[:MAX_SELECTED]

    def pair_features(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = block.reshape(-1, block.shape[-1])[:, sel]
        idx, y = _make_pairs(block, N_PAIRS, rng)
        x1, x2 = flat[idx[:, 0]], flat[idx[:, 1]]
        return np.concatenate([np.abs(x1 - x2), x1 * x2], axis=1), y

    xtr, ytr = pair_features(train_codes)
    xte, yte = pair_features(test_codes)
    probe = LogisticRegression(max_iter=1000, random_state=SEED)
    probe.fit(xtr, ytr)
    return float(probe.score(xte, yte))


def _unit(flat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.where(norms == 0, 1.0, norms)


def arm_b3(codes: np.ndarray, rng: np.random.Generator, n_docs: int) -> float:
    """Training-free: cosine similarity as a same-document score."""
    held = codes[n_docs:]
    unit = _unit(held.reshape(-1, held.shape[-1]))
    idx, y = _make_pairs(held, N_PAIRS * 2, rng)
    return float(roc_auc_score(y, (unit[idx[:, 0]] * unit[idx[:, 1]]).sum(axis=1)))


def arm_b4(
    codes: np.ndarray,
    rng: np.random.Generator,
    n_docs: int,
    near: tuple[int, int] = (1, 3),
    far: tuple[int, int] = (15, 24),
) -> tuple[float, float]:
    """B3 stratified by the gap between the two tokens. The decisive arm."""
    held = codes[n_docs:]
    n_doc, n_tok, _ = held.shape
    unit = _unit(held.reshape(-1, held.shape[-1]))

    def auc_for(lo: int, hi: int) -> float:
        half = N_PAIRS
        docs = rng.integers(0, n_doc, half)
        gap = rng.integers(lo, hi + 1, half)
        start = np.array([rng.integers(0, max(1, n_tok - g)) for g in gap])
        pos = np.stack([docs * n_tok + start, docs * n_tok + start + gap], axis=1)

        d1 = rng.integers(0, n_doc, half)
        d2 = (d1 + rng.integers(1, n_doc, half)) % n_doc
        neg = np.stack(
            [
                d1 * n_tok + rng.integers(0, n_tok, half),
                d2 * n_tok + rng.integers(0, n_tok, half),
            ],
            axis=1,
        )

        idx = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(half), np.zeros(half)]).astype(int)
        sims = (unit[idx[:, 0]] * unit[idx[:, 1]]).sum(axis=1)
        return float(roc_auc_score(y, sims))

    return auc_for(*near), auc_for(*far)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--tsae", type=Path, required=True)
    ap.add_argument("--gemmascope", type=Path, required=True)
    ap.add_argument("--train-docs", type=int, default=N_TRAIN_DOCS)
    ap.add_argument("--profile", action="store_true", help="print phase timings")
    args = ap.parse_args()
    n_docs = args.train_docs

    with profile_phase("load input files", enabled=args.profile):
        blob = torch.load(args.acts, map_location="cpu", weights_only=True)
        sd = torch.load(args.tsae, map_location="cpu", weights_only=True)
        gs_raw = np.load(args.gemmascope)
    acts = blob["acts"].float()
    n_doc, n_tok, _ = acts.shape
    logger.info("activations %s (layer %d)", tuple(acts.shape), blob["layer"])

    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    n_hi = int(sd["group_sizes"][0])
    gs = {k: torch.tensor(gs_raw[k]).float() for k in gs_raw.files}

    flat_acts = acts.reshape(-1, acts.shape[-1])
    with profile_phase("encode activations", enabled=args.profile):
        with torch.no_grad():
            f_t = encode_tsae(sd, flat_acts)
            f_gs = encode_jumprelu(gs, flat_acts)

    reps = {
        "gemmascope": f_gs,
        "tsae_full": f_t,
        "tsae_low": f_t[:, n_hi:],
        "tsae_high": f_t[:, :n_hi],
    }

    logger.info("\n=== GATES ===")
    assert n_doc >= 2 * n_docs, f"need >= {2*n_docs} docs, have {n_doc}"
    train_ids, test_ids = set(range(n_docs)), set(range(n_docs, n_doc))
    logger.info(
        "G2 disjointness  : %d train docs, %d test docs, overlap %d -> %s",
        len(train_ids),
        len(test_ids),
        len(train_ids & test_ids),
        "PASS" if not (train_ids & test_ids) else "FAIL",
    )
    _, y_chk = _make_pairs(np.zeros((10, n_tok, 2)), 1000, np.random.default_rng(SEED))
    logger.info(
        "G3 balance       : positive fraction %.3f -> %s",
        y_chk.mean(),
        "PASS" if abs(y_chk.mean() - 0.5) < 0.02 else "FAIL",
    )

    results: dict[str, dict[str, float]] = {}
    with profile_phase("context probe arms B1-B4", enabled=args.profile):
        for name, rep in reps.items():
            codes = rep.reshape(n_doc, n_tok, -1).numpy()
            rng = np.random.default_rng(SEED)
            logger.info("\n--- %s (%d features) ---", name, codes.shape[-1])
            b1 = arm_b1(codes[:n_docs], rng, n_docs)
            logger.info(
                "  B1 their token split              acc %.4f (chance %.4f)",
                b1,
                1 / n_docs,
            )
            b2 = arm_b2(codes, rng, n_docs)
            logger.info("  B2 document-disjoint, pairwise    acc %.4f (chance 0.5)", b2)
            b3 = arm_b3(codes, rng, n_docs)
            logger.info("  B3 training-free cosine AUC       auc %.4f (chance 0.5)", b3)
            b4n, b4f = arm_b4(codes, rng, n_docs)
            logger.info("  B4 near pairs (gap 1-3)           auc %.4f", b4n)
            logger.info("  B4 far  pairs (gap 15-24)         auc %.4f", b4f)
            results[name] = {"B1": b1, "B2": b2, "B3": b3, "B4near": b4n, "B4far": b4f}

    base = results["gemmascope"]
    logger.info("\n=== MARGIN over Gemma Scope baseline ===")
    logger.info(
        "NOTE: margins are NOT comparable across arms. B1 is %d-way "
        "(chance %.4f); B2-B4 are binary (chance 0.5). Only B4 near vs "
        "far is a like-for-like comparison.",
        n_docs,
        1 / n_docs,
    )
    logger.info(
        "%-12s %10s %10s %10s %10s %10s", "rep", "B1", "B2", "B3", "B4near", "B4far"
    )
    for name, r in results.items():
        if name == "gemmascope":
            continue
        logger.info(
            "%-12s %+10.4f %+10.4f %+10.4f %+10.4f %+10.4f",
            name,
            *(r[k] - base[k] for k in ["B1", "B2", "B3", "B4near", "B4far"]),
        )

    hi = results["tsae_high"]
    logger.info(
        "\nG1 replication   : T-SAE B1 acc %.4f vs chance %.4f -> %s",
        hi["B1"],
        1 / n_docs,
        "PASS" if hi["B1"] > 10 / n_docs else "FAIL",
    )
    logger.info(
        "G4 baseline      : Gemma Scope B1 acc %.4f -> %s",
        base["B1"],
        "PASS" if base["B1"] > 10 / n_docs else "FAIL",
    )

    drop_hi = hi["B4near"] - hi["B4far"]
    drop_base = base["B4near"] - base["B4far"]
    logger.info("\n=== THE DECISIVE COMPARISON ===")
    logger.info(
        "near-minus-far degradation: baseline %.4f, T-SAE high %.4f", drop_base, drop_hi
    )
    logger.info(
        "T-SAE degrades %s with distance than the baseline -> %s",
        "LESS" if drop_hi < drop_base else "MORE",
        (
            "local-smoothing account REFUTED"
            if drop_hi < drop_base
            else "consistent with local smoothing"
        ),
    )


if __name__ == "__main__":
    main()
