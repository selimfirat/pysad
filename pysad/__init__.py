"""
An open-source python framework for anomaly detection on streaming multivariate data.
"""

import importlib
import pkgutil
from typing import Any

from .version import __version__

# Every subpackage is discovered on disk and imported on first access.
_SUBPACKAGES = frozenset(m.name for m in pkgutil.iter_modules(__path__) if m.ispkg)
_KERNEL_EXPORTS = frozenset({"get_backend", "set_backend", "use_backend"})

__all__ = ["__version__", "get_backend", "set_backend", "use_backend"]
__all__.extend(sorted(_SUBPACKAGES))


def __getattr__(name: str) -> Any:
    if name in _KERNEL_EXPORTS:
        from . import _kernels

        val = getattr(_kernels, name)
        globals()[name] = val
        return val
    if name in _SUBPACKAGES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBPACKAGES)
