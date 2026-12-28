import os
import glob
import importlib

_LOSS_REGISTRY: dict = {}

def register_loss(name: str):
    def decorator(fn):
        _LOSS_REGISTRY[name.lower()] = fn
        return fn
    return decorator

def _auto_import() -> None:
    loss_dir = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(loss_dir, "*.py"))):
        module_name = os.path.basename(f)[:-3]
        if module_name != "__init__" and not module_name.startswith("_"):
            try:
                importlib.import_module(f"loss.{module_name}")
            except ImportError as e:
                print(f"[loss] Skipping '{module_name}': missing dependency ({e})")

def get_loss(name: str):
    if not _LOSS_REGISTRY:
        _auto_import()
    key = name.lower()
    assert key in _LOSS_REGISTRY, (
        f"Loss '{name}' not found. Available: {list(_LOSS_REGISTRY.keys())}"
    )
    return _LOSS_REGISTRY[key]

def list_losses() -> list[str]:
    if not _LOSS_REGISTRY:
        _auto_import()
    return list(_LOSS_REGISTRY.keys())
