r"""Backend namespaces under test."""

__all__ = [
    "Array",
    "Backend",
]

from enum import StrEnum
from typing import Any, ClassVar, Literal

from tsdm.backend2 import (
    numpy as np_backend,
    polars as pl_backend,
    pyarrow as pa_backend,
    torch as torch_backend,
)
from tsdm.backend2.abstract import ArrayAPI_Extension
from tsdm.backend2.pandas import (
    numpy_nullable as pd_numpy_backend,
    pyarrow as pd_arrow_backend,
)

type Array = Any


class Backend(StrEnum):
    numpy = "numpy"
    torch = "torch"
    pandas_numpy_nullable = "pandas[numpy]"
    pandas_pyarrow = "pandas[arrow]"
    polars = "polars"
    pyarrow = "pyarrow"

    NULLABLE: ClassVar[
        frozenset[
            Literal[
                Backend.pandas_numpy_nullable,
                Backend.pandas_pyarrow,
                Backend.polars,
                Backend.pyarrow,
            ]
        ]
    ]
    IMPORTED: ClassVar[frozenset[Literal[Backend.numpy, Backend.torch]]]
    PANDAS: ClassVar[
        frozenset[Literal[Backend.pandas_numpy_nullable, Backend.pandas_pyarrow]]
    ]
    ARROW_BASED: ClassVar[
        frozenset[Literal[Backend.pandas_pyarrow, Backend.pyarrow, Backend.polars]]
    ]

    @property
    def namespace(self) -> ArrayAPI_Extension[Array]:
        r"""Return the array namespace for this backend."""
        match self:
            case Backend.pandas_numpy_nullable:
                return pd_numpy_backend
            case Backend.pandas_pyarrow:
                return pd_arrow_backend
            case Backend.polars:
                return pl_backend
            case Backend.pyarrow:
                return pa_backend
            case Backend.numpy:
                return np_backend
            case Backend.torch:
                return torch_backend
            case _:
                raise ValueError(f"Unknown backend: {self}")


Backend.ARROW_BASED = frozenset({
    Backend.pandas_pyarrow,
    Backend.pyarrow,
    Backend.polars,
})

Backend.NULLABLE = frozenset({
    Backend.pandas_numpy_nullable,
    Backend.pandas_pyarrow,
    Backend.polars,
    Backend.pyarrow,
})

Backend.IMPORTED = frozenset({
    Backend.numpy,
    Backend.torch,
})

Backend.PANDAS = frozenset({
    Backend.pandas_numpy_nullable,
    Backend.pandas_pyarrow,
})
