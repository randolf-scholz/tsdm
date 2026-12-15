r"""Numerical namespaces for Arrow- and NumPy-backed pandas series.

The package-level namespace also exposes the Arrow-backed operations and dtypes.
"""

__all__ = ["pyarrow", "numpy_nullable", "numpy"]

lazy from . import numpy, numpy_nullable, pyarrow
