"""Shim for a broken torchvision install.

The torchvision on this machine is ABI-incompatible with torch 2.11
("RuntimeError: operator torchvision::nms does not exist"), and transformers
imports torchvision on the way to Gemma2, so `AutoModelForCausalLM` fails with
a misleading "Could not import module 'Gemma2ForCausalLM'".

Only text models are used here, so torchvision is replaced with a permissive
stub. Import and call `install()` BEFORE importing transformers. Nothing is
written to disk and no installed package is modified.

Delete this file if the environment is ever fixed properly
(`pip install --force-reinstall torchvision` matched to the torch version).
"""

import importlib.machinery
import sys
import types


class _Any:
    """Hashable placeholder answering any attribute with another placeholder.

    Distinct per attribute path, because transformers builds image-resampling
    lookup tables at import time and uses these values as dict keys.
    """

    def __init__(self, path: str = "torchvision") -> None:
        self._path = path
        self._cache: dict[str, "_Any"] = {}

    def __getattr__(self, name: str) -> "_Any":
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name not in self._cache:
            self._cache[name] = _Any(f"{self._path}.{name}")
        return self._cache[name]

    def __call__(self, *args, **kwargs) -> "_Any":
        return self

    def __repr__(self) -> str:
        return f"<stub {self._path}>"


class _Module(types.ModuleType):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._any = _Any(name)

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._any, name)


def install() -> None:
    """Register the stub in sys.modules. Safe to call more than once."""
    for name in [
        "torchvision",
        "torchvision.transforms",
        "torchvision.transforms.v2",
        "torchvision.ops",
        "torchvision.io",
        "torchvision.utils",
    ]:
        mod = _Module(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, origin="stub")
        mod.__file__ = f"<stub {name}>"
        mod.__path__ = []
        mod.__version__ = "0.23.0"
        sys.modules[name] = mod
