from contextlib import contextmanager
from time import perf_counter
import torch


def resolve_device(requested="auto"):
    if requested != "auto":
        device = torch.device(requested)

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")

        return device

    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


@contextmanager
def profile_phase(name: str, device="cpu", enabled: bool = True):
    """Report wall time for a phase, synchronizing CUDA work before timing ends."""
    device = torch.device(device)
    if not enabled:
        yield
        return

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = perf_counter()
    try:
        yield
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        print(f"[PROFILE] {name}: {elapsed:.3f}s")
