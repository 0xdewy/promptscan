"""promptscan: prompt injection detection."""

from __future__ import annotations

__version__ = VERSION = "0.4.1"

__all__ = ["__version__", "VERSION", "Classifier"]


def __getattr__(name: str):
    if name == "Classifier":
        from .classifier import Classifier

        return Classifier
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
