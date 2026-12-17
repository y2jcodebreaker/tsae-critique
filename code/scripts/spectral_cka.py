"""Experiment A: where do T-SAE's two blocks sit on the slow/fast axis?

Reimplements the spectral analysis of Priors in Time (arXiv:2511.01836) §6.1:
split each sequence's activations into a slow and a fast component at the
frequency where spectral energy above equals energy below, then measure linear
CKA between each component and every representation.

Their analysis code is NOT released (the repo ships training code and a demo
notebook only), so this is a reimplementation from the paper text. Absolute
values are therefore not strictly comparable to their Table 4; all comparisons
are internal, against the Gemma Scope baseline measured the same way. As a
check, the baseline here lands at 0.383 / 0.538 against their published
0.35 / 0.54 for standard SAEs.

Result recorded in project/expA-results.md.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

RNG = np.random.default_rng(0)


def split_slow_fast(
    x: torch.Tensor, dc_to_slow: bool = True
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Split a (T, D) sequence into slow and fast components.

    The critical frequency balances energy across the non-DC spectrum; the DC
    term is the slowest component by definition and is assigned to `slow`.
    """
    t = x.shape[0]
    spec = torch.fft.rfft(x, dim=0)
    energy = (spec.abs() ** 2).sum(dim=1)
    cumulative = torch.cumsum(energy[1:], dim=0)
    cut = int(torch.searchsorted(cumulative, cumulative[-1] / 2).item()) + 1

    lo, hi = torch.zeros_like(spec), torch.zeros_like(spec)
    lo[:cut] = spec[:cut]
    hi[cut:] = spec[cut:]
    if not dc_to_slow:
        lo[0] = 0
    return (torch.fft.irfft(lo, n=t, dim=0), torch.fft.irfft(hi, n=t, dim=0), cut)


def _centered_gram(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    k = x @ x.T
    n = k.shape[0]
    unit = torch.ones(n, n, dtype=k.dtype, device=k.device) / n
    return k - unit @ k - k @ unit + unit @ k @ unit


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    """Linear CKA via Gram matrices (T is small, the feature dim is not)."""
    kx, ky = _centered_gram(x.double()), _centered_gram(y.double())
    hsic = (kx * ky).sum()
    denom = torch.sqrt((kx * kx).sum() * (ky * ky).sum())
    return float(hsic / denom) if denom > 0 else float("nan")


def tsae_encode(sd: dict, x: torch.Tensor) -> torch.Tensor:
    """Matryoshka BatchTopK inference path: ReLU then one global threshold."""
    pre = torch.relu((x - sd["b_dec"]) @ sd["W_enc"] + sd["b_enc"])
    return pre * (pre > sd["threshold"])


def tsae_reconstruct(sd: dict, f: torch.Tensor) -> torch.Tensor:
    return f @ sd["W_dec"] + sd["b_dec"]


def jumprelu_encode(p: dict, x: torch.Tensor) -> torch.Tensor:
    pre = x @ p["W_enc"] + p["b_enc"]
    return pre * (pre > p["threshold"])


def fve(x: torch.Tensor, recon: torch.Tensor) -> float:
    return float(1 - (x - recon).var() / x.var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", type=Path, required=True)
    ap.add_argument("--tsae", type=Path, required=True)
    ref = ap.add_mutually_exclusive_group(required=True)
    ref.add_argument(
        "--gemmascope", type=Path, help="Gemma Scope .npz: JumpReLU, encodes x directly"
    )
    ref.add_argument(
        "--baseline",
        type=Path,
        help="matched M1 .pt state dict: same forward as --tsae",
    )
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument(
        "--fve-ref",
        type=float,
        default=0.75,
        help="expected T-SAE FVE for gate G3 "
        "(0.75 = the paper's Gemma figure; Pythia differs)",
    )
    args = ap.parse_args()

    blob = torch.load(args.acts, map_location="cpu", weights_only=True)
    acts = blob["acts"].float()
    n_seq, t_len, _ = acts.shape
    logger.info("activations %s (layer %d)", tuple(acts.shape), blob["layer"])

    sd = torch.load(args.tsae, map_location="cpu", weights_only=True)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    n_hi = int(sd["group_sizes"][0])

    # A matched M1 checkpoint comes from the same codebase as --tsae and must
    # use tsae_encode, not jumprelu_encode: the latter omits the pre-decoder
    # bias subtraction and would understate the baseline without erroring.
    if args.baseline is not None:
        gs = torch.load(args.baseline, map_location="cpu", weights_only=True)
        gs = {k: (v.float() if v.is_floating_point() else v) for k, v in gs.items()}
        ref_label, ref_encode = "m1", tsae_encode
        ref_n_hi = int(gs["group_sizes"][0])
    else:
        gs_raw = np.load(args.gemmascope)
        gs = {k: torch.tensor(gs_raw[k]).float() for k in gs_raw.files}
        ref_label, ref_encode = "gemmascope", jumprelu_encode
        ref_n_hi = None
    logger.info(
        "reference %s, keys %s", ref_label, {k: tuple(v.shape) for k, v in gs.items()}
    )

    recon_err, energy_ratio, cuts, fves = [], [], [], []
    rows: dict[str, list[float]] = {}

    for i in range(n_seq):
        x = acts[i]
        slow, fast, cut = split_slow_fast(x)
        cuts.append(cut)
        recon_err.append(float((x - (slow + fast)).abs().max() / x.abs().max()))
        energy_ratio.append(float(slow.pow(2).sum() / fast.pow(2).sum()))

        f_t = tsae_encode(sd, x)
        fves.append(fve(x, tsae_reconstruct(sd, f_t)))
        f_gs = ref_encode(gs, x)

        reps = {
            "raw": x,
            "tsae_high": f_t[:, :n_hi],
            "tsae_low": f_t[:, n_hi:],
            "tsae_full": f_t,
            ref_label: f_gs,
        }
        if ref_n_hi is not None:
            # the matched prefix: M1's own first group, the C2 comparison
            reps["m1_high"] = f_gs[:, :ref_n_hi]
        for name, r in reps.items():
            rows.setdefault(f"{name}|slow", []).append(linear_cka(r, slow))
            rows.setdefault(f"{name}|fast", []).append(linear_cka(r, fast))
        if (i + 1) % 20 == 0:
            logger.info("  %d/%d sequences", i + 1, n_seq)

    logger.info("\n=== GATES ===")
    g2a = max(recon_err)
    logger.info(
        "G2 split validity : max rel recon err %.2e (want <1e-4)  -> %s",
        g2a,
        "PASS" if g2a < 1e-4 else "FAIL",
    )
    logger.info(
        "G2 energy balance : median slow/fast energy %.3f  "
        "(cut freq median %d of %d)",
        float(np.median(energy_ratio)),
        int(np.median(cuts)),
        t_len // 2 + 1,
    )
    g3 = float(np.mean(fves))
    logger.info(
        "G3 encoder sanity : T-SAE FVE %.3f (expected %.3f) -> %s",
        g3,
        args.fve_ref,
        "PASS" if abs(g3 - args.fve_ref) <= 0.05 else "FAIL",
    )
    g1s, g1f = float(np.mean(rows["raw|slow"])), float(np.mean(rows["raw|fast"]))
    logger.info(
        "G1 sanity         : CKA(raw,slow)=%.3f CKA(raw,fast)=%.3f -> %s",
        g1s,
        g1f,
        "PASS" if min(g1s, g1f) > 0.8 else "FAIL",
    )
    logger.info(
        "  NOTE: G1's >0.8 threshold was mis-specified. An orthogonal "
        "~50/50 split caps CKA to either half near 0.71, so this gate "
        "could never pass. Left as written rather than moved after the "
        "fact; see expA-results.md."
    )

    logger.info("\n=== CKA (mean [95%% bootstrap over sequences]) ===")
    logger.info("%-14s %22s %22s", "representation", "slow", "fast")
    order = ["raw", ref_label]
    if ref_n_hi is not None:
        order.append("m1_high")
    order += ["tsae_full", "tsae_low", "tsae_high"]
    for name in order:
        cells = []
        for part in ["slow", "fast"]:
            v = np.array(rows[f"{name}|{part}"])
            boot = np.array(
                [RNG.choice(v, v.size, replace=True).mean() for _ in range(args.boot)]
            )
            lo, hi = np.percentile(boot, [2.5, 97.5])
            cells.append(f"{v.mean():.3f} [{lo:.3f},{hi:.3f}]")
        logger.info("%-14s %22s %22s", name, cells[0], cells[1])

    width = np.percentile(
        [
            RNG.choice(rows["tsae_high|slow"], n_seq, replace=True).mean()
            for _ in range(args.boot)
        ],
        [2.5, 97.5],
    )
    logger.info(
        "\nG4 power          : CI width on tsae_high|slow = %.3f " "(want <0.40) -> %s",
        width[1] - width[0],
        "PASS" if width[1] - width[0] < 0.40 else "FAIL",
    )


if __name__ == "__main__":
    main()
