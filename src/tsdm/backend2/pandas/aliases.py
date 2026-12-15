r"""Type aliases shared by both pandas storage namespaces."""

__all__ = [
    "ArrayType",
    "ScalarType",
    "DType",
    "DTypeArg",
    "Device",
    "Namespace",
]

from typing import Never

from pandas import Series
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import (
    Dtype as PandasDtypeArg,
    DtypeObj as PandasDtype,
    Scalar as PandasScalarType,
)

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypes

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
