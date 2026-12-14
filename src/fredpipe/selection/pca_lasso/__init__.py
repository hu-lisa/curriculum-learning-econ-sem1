"""Register the ordinary, scaled and random comparison selectors."""

from .selector import CappedRandomSelector, PCALassoSelector, ScaledPCALassoSelector

__all__ = ["CappedRandomSelector", "PCALassoSelector", "ScaledPCALassoSelector"]
