"""Instance-space ranking extensions; registration is automatic in fredpipe."""

from .selectors import InstanceCoverage, InstanceNear

__all__ = ["InstanceNear", "InstanceCoverage"]
