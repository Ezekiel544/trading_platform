"""
Importing this package registers every built-in indicator with the
central registry (via the @register_indicator decorator on each class).
Adding a new indicator later means writing one new class in the
appropriate category file (or a new file) and importing it here --
nothing else in the platform needs to change.
"""

from . import trend, momentum, volatility, volume  # noqa: F401

__all__ = ["trend", "momentum", "volatility", "volume"]
