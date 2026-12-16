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
    ref = ap.add_mutually_exclusive_group(required=True)
    ref.add_argument("--gemmascope", type=Path,
                     help="Gemma Scope .npz: JumpReLU, no pre-decoder bias")
    ref.add_argument("--baseline", type=Path,
                     help="matched M1 .pt state dict: same forward as --tsae")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--gap-threshold", type=float, default=0.10,
                    help="pre-registered minimum gap difference. 0.10 is A2's "
                         "criterion; Experiment C2's is 0.08 "
                         "(expC-preregistration.md, G5 row and the 'at least "
                         "half of A2's 0.161' derivation)")
    ap.add_argument("--fve-ref", type=float, default=0.772,
                    help="expected full-dictionary FVE for gate G1 "
                         "(0.772 = Exp A on Gemma; Pythia differs)")
    args = ap.parse_args()

    blob = torch.load(args.acts, map_location="cpu", weights_only=True)
    acts = blob["acts"].float()
    n_seq = acts.shape[0]
    logger.info("activations %s (layer %d)", tuple(acts.shape), blob["layer"])

    sd = torch.load(args.tsae, map_location="cpu", weights_only=True)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
    n_hi = int(sd["group_sizes"][0])

    # The reference is either Gemma Scope (JumpReLU, encodes x directly) or a
    # matched M1 checkpoint from the same codebase as --tsae, which must use the
    # identical forward including the pre-decoder-bias subtraction. Routing M1
    # through the Gemma Scope branch would silently omit that term.
    if args.baseline is not None:
        gs = torch.load(args.baseline, map_location="cpu", weights_only=True)
        gs = {k: (v.float() if v.is_floating_point() else v)
              for k, v in gs.items()}
        ref_label, ref_is_sae = "m1_full", True
        ref_n_hi = int(gs["group_sizes"][0])
    else:
        gs_raw = np.load(args.gemmascope)
        gs = {k: torch.tensor(gs_raw[k]).float() for k in gs_raw.files}
        ref_label, ref_is_sae = "gemmascope_full", False
        ref_n_hi = None   # Gemma Scope is not nested: it has no first group
    logger.info("reference: %s", ref_label)

    per_seq: dict[str, list[float]] = {}
    exact_err, nesting_ok = [], []

    for i in range(n_seq):
        x = acts[i]
        with torch.no_grad():
            pre = torch.relu((x - sd["b_dec"]) @ sd["W_enc"] + sd["b_enc"])
            f = pre * (pre > sd["threshold"])
            # the nested prefix: the high group alone is trained to rebuild x
            rec_high = f[:, :n_hi] @ sd["W_dec"][:n_hi] + sd["b_dec"]
            rec_full = f @ sd["W_dec"] + sd["b_dec"]
            if ref_is_sae:
                pre_gs = torch.relu((x - gs["b_dec"]) @ gs["W_enc"] + gs["b_enc"])
            else:
                pre_gs = x @ gs["W_enc"] + gs["b_enc"]
            f_gs = pre_gs * (pre_gs > gs["threshold"])
            rec_gs = f_gs @ gs["W_dec"] + gs["b_dec"]
            if ref_n_hi is not None:
                rec_gs_hi = (f_gs[:, :ref_n_hi] @ gs["W_dec"][:ref_n_hi]
                             + gs["b_dec"])

        xs, xf = split_slow_fast(x)
        exact_err.append(float((x - (xs + xf)).abs().max() / x.abs().max()))
        nesting_ok.append(fve(x, rec_high) < fve(x, rec_full))

        recs = [("tsae_high", rec_high), ("tsae_full", rec_full),
                (ref_label, rec_gs)]
        if ref_n_hi is not None:
            recs.append(("m1_high", rec_gs_hi))
        for name, rec in recs:
            rs, rf = split_slow_fast(rec)
            per_seq.setdefault(f"{name}|total", []).append(fve(x, rec))
            per_seq.setdefault(f"{name}|slow", []).append(fve(xs, rs))
            per_seq.setdefault(f"{name}|fast", []).append(fve(xf, rf))
        if (i + 1) % 25 == 0:
            logger.info("  %d/%d sequences", i + 1, n_seq)

    rng = np.random.default_rng(0)

    def ci(key: str) -> str:
        v = np.array(per_seq[key])
        boot = np.array([rng.choice(v, v.size, replace=True).mean()
                         for _ in range(args.boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return f"{v.mean():.3f} [{lo:.3f},{hi:.3f}]"

    logger.info("\n=== GATES ===")
    full_mean = float(np.mean(per_seq["tsae_full|total"]))
    logger.info("G1 totals reproduce : T-SAE full FVE %.3f (expected %.3f)"
                " -> %s", full_mean, args.fve_ref,
                "PASS" if abs(full_mean - args.fve_ref) < 0.02 else "FAIL")
    logger.info("G2 decomposition    : max rel error %.2e -> %s", max(exact_err),
                "PASS" if max(exact_err) < 1e-4 else "FAIL")
    logger.info("G3 nesting sanity   : high < full on %d/%d sequences -> %s",
                sum(nesting_ok), n_seq, "PASS" if all(nesting_ok) else "FAIL")

    logger.info("\n=== FVE by frequency band (mean [95%% bootstrap over docs]) ===")
    logger.info("%-17s %21s %21s %21s", "reconstruction", "total", "slow band",
                "fast band")
    rows = ([ref_label, "m1_high"] if ref_n_hi is not None else [ref_label])
    rows += ["tsae_full", "tsae_high"]
    for name in rows:
        logger.info("%-17s %21s %21s %21s", name, ci(f"{name}|total"),
                    ci(f"{name}|slow"), ci(f"{name}|fast"))

    logger.info("\n=== slow-minus-fast gap (the quantity under test) ===")
    gaps = {}
    for name in rows:
        g = np.array(per_seq[f"{name}|slow"]) - np.array(per_seq[f"{name}|fast"])
        gaps[name] = g
        boot = np.array([rng.choice(g, g.size, replace=True).mean()
                         for _ in range(args.boot)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        logger.info("%-17s %+.3f [%+.3f,%+.3f]", name, g.mean(), lo, hi)

    # expC-preregistration.md, C2: "G_T = slow-minus-fast FVE gap for arm T's
    # high block, G_M the same for arm M's FIRST GROUP". Against a nested
    # baseline the comparison is prefix-to-prefix; comparing T's prefix to M's
    # whole dictionary would leave in the nesting confound C2 exists to remove.
    # Gemma Scope has no first group, so A2 necessarily used the full reference.
    contrast = "m1_high" if ref_n_hi is not None else ref_label
    logger.info("\ncontrast: tsae_high minus %s", contrast)
    diff = gaps["tsae_high"] - gaps[contrast]
    boot = np.array([rng.choice(diff, diff.size, replace=True).mean()
                     for _ in range(args.boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    logger.info("high-block gap minus baseline gap: %+.3f [%+.3f,%+.3f]",
                diff.mean(), lo, hi)
    logger.info("pre-registered criterion: supported only if this exceeds "
                "%+.2f with the interval excluding it -> %s",
                args.gap_threshold,
                "SUPPORTED" if lo > args.gap_threshold else "NOT SUPPORTED")


if __name__ == "__main__":
    main()
