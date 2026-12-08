r"""Backend namespaces under test."""

__all__ = ["Backend", "BACKENDS", "BACKENDS_WITH_NULL"]

from enum import StrEnum
from typing import Any, Final

from tsdm.backend2 import (
    numpy as np_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as torch_backend,
)
from tsdm.backend2.pandas import arrow as pd_arrow_backend, numpy as pd_numpy_backend
from tsdm.backend2.protocols import ArrayAPI_Extension


class Backend(StrEnum):
    numpy = "numpy"
    torch = "torch"
    pandas_numpy = "pandas[numpy]"
    pandas_arrow = "pandas[arrow]"
    polars = "polars"
    pyarrow = "pyarrow"


BACKENDS_WITH_NULL: Final[dict[Backend, ArrayAPI_Extension[Any]]] = {
    Backend.pandas_numpy: pd_numpy_backend,
    Backend.pandas_arrow: pd_arrow_backend,
    Backend.polars: pl_backend,
    Backend.pyarrow: pa_backend,
}

BACKENDS: Final[dict[Backend, ArrayAPI_Extension[Any]]] = {
    Backend.numpy: np_backend,
    Backend.torch: torch_backend,
    **BACKENDS_WITH_NULL,
}
