"""Experiment A2: per-block reconstruction error, decomposed by frequency band.

The paper reports reconstruction as a single number, which cannot see a trade
in which the high-level block sheds token-local content and the low-level block
absorbs it. Here the reconstruction error is split into the same slow and fast
bands used in Experiment A. The FFT is linear, so the split of the error is
exact.

No matched nested baseline exists for Gemma-2-2b layer 12 at T-SAE's width and
sparsity, so Gemma Scope's FULL reconstruction is the only external reference.
That means the measured gap mixes the contrastive effect with the effect of
simply being a 20% prefix of a nested dictionary. The per-prefix comparison is
deferred to Experiment C. See expA2-results.md.

Result recorded in project/expA2-results.md.
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from common.device import profile_phase

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def split_slow_fast(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Same split as Experiment A: balance non-DC energy, DC goes to slow."""
    t = x.shape[0]
    spec = torch.fft.rfft(x, dim=0)
    energy = (spec.abs() ** 2).sum(dim=1)
    cumulative = torch.cumsum(energy[1:], dim=0)
    cut = int(torch.searchsorted(cumulative, cumulative[-1] / 2).item()) + 1
    lo, hi = torch.zeros_like(spec), torch.zeros_like(spec)
    lo[:cut], hi[cut:] = spec[:cut], spec[cut:]
    return torch.fft.irfft(lo, n=t, dim=0), torch.fft.irfft(hi, n=t, dim=0)


def fve(target: torch.Tensor, pred: torch.Tensor) -> float:
    return float(1 - (target - pred).var() / target.var())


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
    n_seq = acts.shape[0]
    logger.info("activations %s (layer %d)", tuple(acts.shape), blob["layer"])

    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    n_hi = int(sd["group_sizes"][0])
    gs = {k: torch.tensor(gs_raw[k]).float() for k in gs_raw.files}

    per_seq: dict[str, list[float]] = {}
    exact_err, nesting_ok = [], []

    with profile_phase("per-sequence reconstruction and FFT", enabled=args.profile):
        for i in range(n_seq):
            x = acts[i]
            with torch.no_grad():
                pre = torch.relu((x - sd["b_dec"]) @ sd["W_enc"] + sd["b_enc"])
                f = pre * (pre > sd["threshold"])
                # the nested prefix: the high group alone is trained to rebuild x
                rec_high = f[:, :n_hi] @ sd["W_dec"][:n_hi] + sd["b_dec"]
                rec_full = f @ sd["W_dec"] + sd["b_dec"]
                pre_gs = x @ gs["W_enc"] + gs["b_enc"]
                f_gs = pre_gs * (pre_gs > gs["threshold"])
                rec_gs = f_gs @ gs["W_dec"] + gs["b_dec"]

            xs, xf = split_slow_fast(x)
            exact_err.append(float((x - (xs + xf)).abs().max() / x.abs().max()))
            nesting_ok.append(fve(x, rec_high) < fve(x, rec_full))

            for name, rec in (
                ("tsae_high", rec_high),
                ("tsae_full", rec_full),
                ("gemmascope_full", rec_gs),
            ):
                rs, rf = split_slow_fast(rec)
                per_seq.setdefault(f"{name}|total", []).append(fve(x, rec))
                per_seq.setdefault(f"{name}|slow", []).append(fve(xs, rs))
                per_seq.setdefault(f"{name}|fast", []).append(fve(xf, rf))
            if (i + 1) % 25 == 0:
                logger.info("  %d/%d sequences", i + 1, n_seq)

    rng = np.random.default_rng(0)

    def ci(key: str) -> str:
        v = np.array(per_seq[key])
        boot = np.array(
            [rng.choice(v, v.size, replace=True).mean() for _ in range(args.boot)]
        )
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return f"{v.mean():.3f} [{lo:.3f},{hi:.3f}]"

    logger.info("\n=== GATES ===")
    full_mean = float(np.mean(per_seq["tsae_full|total"]))
    logger.info(
        "G1 totals reproduce : T-SAE full FVE %.3f (Exp A measured 0.772)" " -> %s",
        full_mean,
        "PASS" if abs(full_mean - 0.772) < 0.02 else "FAIL",
    )
    logger.info(
        "G2 decomposition    : max rel error %.2e -> %s",
        max(exact_err),
        "PASS" if max(exact_err) < 1e-4 else "FAIL",
    )
    logger.info(
        "G3 nesting sanity   : high < full on %d/%d sequences -> %s",
        sum(nesting_ok),
        n_seq,
        "PASS" if all(nesting_ok) else "FAIL",
    )

    logger.info("\n=== FVE by frequency band (mean [95%% bootstrap over docs]) ===")
    logger.info(
        "%-17s %21s %21s %21s", "reconstruction", "total", "slow band", "fast band"
    )
    with profile_phase("bootstrap confidence intervals", enabled=args.profile):
        for name in ["gemmascope_full", "tsae_full", "tsae_high"]:
            logger.info(
                "%-17s %21s %21s %21s",
                name,
                ci(f"{name}|total"),
                ci(f"{name}|slow"),
                ci(f"{name}|fast"),
            )

    logger.info("\n=== slow-minus-fast gap (the quantity under test) ===")
    gaps = {}
    for name in ["gemmascope_full", "tsae_full", "tsae_high"]:
        g = np.array(per_seq[f"{name}|slow"]) - np.array(per_seq[f"{name}|fast"])
        gaps[name] = g
        boot = np.array(
            [rng.choice(g, g.size, replace=True).mean() for _ in range(args.boot)]
        )
        lo, hi = np.percentile(boot, [2.5, 97.5])
        logger.info("%-17s %+.3f [%+.3f,%+.3f]", name, g.mean(), lo, hi)

    diff = gaps["tsae_high"] - gaps["gemmascope_full"]
    boot = np.array(
        [rng.choice(diff, diff.size, replace=True).mean() for _ in range(args.boot)]
    )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    logger.info(
        "\nhigh-block gap minus baseline gap: %+.3f [%+.3f,%+.3f]", diff.mean(), lo, hi
    )
    logger.info(
        "pre-registered criterion: supported only if this exceeds +0.10 "
        "with the interval excluding it -> %s",
        "SUPPORTED" if lo > 0.10 else "NOT SUPPORTED",
    )


if __name__ == "__main__":
    main()
