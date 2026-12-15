r"""Type aliases shared by both pandas storage namespaces."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "DTypeArg",
    "Device",
    "Namespace",
    # enums
    "DTypeBackend",
]

from enum import StrEnum
from typing import Never

from pandas import Series
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import (
    Dtype as PandasDtypeArg,
    DtypeObj as PandasDtype,
    Scalar as PandasScalarType,
)

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypes
from tsdm.backend2.dtypes import DTypeError

type ArrayType = Series
type ScalarType = PandasScalarType | NAType | NaTType | None
type DType = PandasDtype
type DTypeArg = PandasDtypeArg
type Device = Never

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    ExtendedDataTypes[DType],
]


class DTypeBackend(StrEnum):
    ARROW = "pyarrow"
    NUMPY = "numpy_nullable"

    def _missing_(self, value: str) -> Never:
        raise DTypeError(f"Unknown dtype backend: {value!r}")
