"""Collect Gemma-2-2b layer-12 residual-stream activations on Pile documents.

Configuration follows the Temporal Feature Analysis precompute config
(`config/precompute/precompute_gemma.yaml`: layer 12,
monology/pile-uncopyrighted, context_length 500, bfloat16) so the downstream
spectral analysis runs on the same distribution they used. Note their paper
§6.1 says "Layer 15"; the config says 12, and 12 is also where T-SAE's released
Gemma checkpoint lives.

The BOS position is dropped: Gemma's first-position activation is an outlier
that would dominate the spectral energy.

Usage:
    python collect_activations.py --n-seq 100 --cache-dir ./hf --out acts.pt
    python collect_activations.py --n-seq 320 --keep-last 25 ...
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import _block_torchvision  # noqa: E402  must precede transformers

_block_torchvision.install()

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

MODEL = "google/gemma-2-2b"
LAYER = 12
CONTEXT = 500


def build_model(cache_dir: str, device: str):
    """Load the model and discard the layers above the one being read."""
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, cache_dir=cache_dir, dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    kept = len(model.model.layers)
    model.model.layers = torch.nn.ModuleList(list(model.model.layers)[: LAYER + 1])
    logger.info("kept %d of %d decoder layers", len(model.model.layers), kept)
    model.eval().to(device)
    return tok, model


def collect(n_seq: int, cache_dir: str, out: Path, device: str,
            keep_last: int = 0) -> None:
    tok, model = build_model(cache_dir, device)
    captured: list[torch.Tensor] = []

    def hook(_module, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach()[0].float().cpu())

    handle = model.model.layers[LAYER].register_forward_hook(hook)

    # The main branch ships zstd shards that need the `zstandard` package; the
    # auto-converted parquet branch has identical content and needs nothing.
    stream = load_dataset("monology/pile-uncopyrighted", split="train",
                          streaming=True, revision="refs/convert/parquet")

    acts, n_seen, n_scanned = [], 0, 0
    for row in stream:
        n_scanned += 1
        ids = tok(row["text"], add_special_tokens=True,
                  return_tensors="pt")["input_ids"]
        if ids.shape[1] < CONTEXT:
            continue
        ids = ids[:, :CONTEXT].to(device)
        captured.clear()
        with torch.no_grad():
            model(ids)
        seq = captured[0][1:]                  # drop BOS position
        acts.append(seq[-keep_last:] if keep_last else seq)
        n_seen += 1
        if n_seen % 10 == 0:
            logger.info("  %d/%d sequences (%d docs scanned)",
                        n_seen, n_seq, n_scanned)
        if n_seen >= n_seq:
            break

    handle.remove()
    stacked = torch.stack(acts)
    logger.info("collected %s", tuple(stacked.shape))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"acts": stacked.half(), "layer": LAYER, "context": CONTEXT,
                "n_scanned": n_scanned}, out)
    logger.info("saved -> %s", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seq", type=int, default=100)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--keep-last", type=int, default=0,
                    help="keep only the last N token positions (0 = all)")
    args = ap.parse_args()
    collect(args.n_seq, args.cache_dir, args.out, args.device, args.keep_last)
