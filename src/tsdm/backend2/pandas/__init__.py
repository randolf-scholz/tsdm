r"""Numerical namespaces for Arrow- and NumPy-backed pandas series.

The package-level namespace also exposes the Arrow-backed operations and dtypes.
"""

__all__ = ["arrow", "numpy"]

lazy from . import arrow, numpy
