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
    "DTypeBackendArg",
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

from tsdm.backend2.abstract import ArrayAPI_Extension, DataTypesMeta
from tsdm.backend2.dtypes import DataTypesMeta as DTypeRegistry, DTypeError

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
    DataTypesMeta[DType],
]


class DTypeBackend(StrEnum):
    r"""Storage families supported by the pandas kernels."""

    ARROW = "pyarrow"
    NUMPY = "numpy_nullable"

    @classmethod
    def _missing_(cls, value: object) -> Never:
        raise DTypeError(f"Unknown dtype backend: {value!r}")


type DTypeBackendArg = str | DTypeRegistry[DType]
