"""Collect residual-stream activations on Pile documents.

Defaults reproduce the Gemma-2-2b layer-12 collection used by Experiments A and
A2 exactly. Pass --model/--layer/--context for Experiment C's Pythia-160m
layer-8 runs; the decoder stack is located by attribute, since Pythia is
GPT-NeoX (`model.gpt_neox.layers`) and Gemma is not (`model.model.layers`).

Configuration follows the Temporal Feature Analysis precompute config
(`config/precompute/precompute_gemma.yaml`: layer 12,
monology/pile-uncopyrighted, context_length 500, bfloat16) so the downstream
spectral analysis runs on the same distribution they used. Note their paper
§6.1 says "Layer 15"; the config says 12, and 12 is also where T-SAE's released
Gemma checkpoint lives.

Position 0 is dropped. For Gemma that is the BOS activation, an outlier that
would dominate the spectral energy. It is dropped for every model, because the
authors' training buffer does the same unconditionally: `remove_bos=True` is
hardcoded in both `train_temporal.py` and `train_baseline.py` (with a `# FIXME`
beside it) and the `--remove_bos` CLI flag is never read. Pythia prepends no
BOS, so for Pythia position 0 is an ordinary token -- which training discarded
regardless. Matching the training distribution is what matters, not the name.

Only documents at least `--context` tokens long are used, then truncated. The
training buffer also admitted shorter documents behind an attention mask, so
this is a long-document subset of the training distribution, not a replica.

Usage:
    python collect_activations.py --n-seq 100 --cache-dir ./hf --out acts.pt
    python collect_activations.py --model EleutherAI/pythia-160m --layer 8 \
        --context 256 --dtype float32 --n-seq 300 --cache-dir ./hf --out acts.pt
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

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def decoder_stack(model) -> tuple[torch.nn.Module, str]:
    """Return the decoder-layer ModuleList, whatever the architecture calls it.

    Mirrors the branch the authors' own entrypoints take between `.model` and
    `.gpt_neox`; raises rather than guessing if neither is present.
    """
    for attr in ("model", "gpt_neox", "transformer"):
        parent = getattr(model, attr, None)
        for name in ("layers", "h"):
            stack = getattr(parent, name, None)
            if isinstance(stack, torch.nn.ModuleList):
                return parent, name
    raise AttributeError(
        f"no decoder ModuleList found on {type(model).__name__}; "
        "checked .model/.gpt_neox/.transformer x .layers/.h"
    )


def build_model(
    name: str, layer: int, cache_dir: str, device: str, dtype: str = "bfloat16"
):
    """Load the model and discard the layers above the one being read."""
    tok = AutoTokenizer.from_pretrained(name, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        name,
        cache_dir=cache_dir,
        dtype=DTYPES[dtype],
        attn_implementation="eager",
    )
    parent, attr = decoder_stack(model)
    stack = getattr(parent, attr)
    if layer >= len(stack):
        raise ValueError(
            f"{name} has {len(stack)} decoder layers; "
            f"--layer {layer} is out of range"
        )
    kept = len(stack)
    setattr(parent, attr, torch.nn.ModuleList(list(stack)[: layer + 1]))
    logger.info(
        "%s: kept %d of %d decoder layers (%s.%s)",
        name,
        len(getattr(parent, attr)),
        kept,
        type(parent).__name__,
        attr,
    )
    model.eval().to(device)
    return tok, model


def collect(
    n_seq: int,
    cache_dir: str,
    out: Path,
    device: str,
    model_name: str,
    layer: int,
    context: int,
    keep_last: int = 0,
    dtype: str = "bfloat16",
) -> None:
    tok, model = build_model(model_name, layer, cache_dir, device, dtype)
    captured: list[torch.Tensor] = []

    def hook(_module, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach()[0].float().cpu())

    parent, attr = decoder_stack(model)
    handle = getattr(parent, attr)[layer].register_forward_hook(hook)

    # The main branch ships zstd shards that need the `zstandard` package; the
    # auto-converted parquet branch has identical content and needs nothing.
    stream = load_dataset(
        "monology/pile-uncopyrighted",
        split="train",
        streaming=True,
        revision="refs/convert/parquet",
    )

    acts, n_seen, n_scanned = [], 0, 0
    for row in stream:
        n_scanned += 1
        ids = tok(row["text"], add_special_tokens=True, return_tensors="pt")[
            "input_ids"
        ]
        if ids.shape[1] < context:
            continue
        ids = ids[:, :context].to(device)
        captured.clear()
        with torch.no_grad():
            model(ids)
        seq = captured[0][1:]  # drop position 0 (see docstring)
        acts.append(seq[-keep_last:] if keep_last else seq)
        n_seen += 1
        if n_seen % 10 == 0:
            logger.info("  %d/%d sequences (%d docs scanned)", n_seen, n_seq, n_scanned)
        if n_seen >= n_seq:
            break

    handle.remove()
    stacked = torch.stack(acts)
    logger.info("collected %s", tuple(stacked.shape))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "acts": stacked.half(),
            "layer": layer,
            "context": context,
            "model": model_name,
            "dtype": dtype,
            "dropped_position_0": True,
            "keep_last": keep_last,
            "n_scanned": n_scanned,
        },
        out,
    )
    logger.info("saved -> %s", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-2b")
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--context", type=int, default=500)
    ap.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPES))
    ap.add_argument("--n-seq", type=int, default=100)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="keep only the last N token positions (0 = all)",
    )
    args = ap.parse_args()
    collect(
        args.n_seq,
        args.cache_dir,
        args.out,
        args.device,
        args.model,
        args.layer,
        args.context,
        args.keep_last,
        args.dtype,
    )
