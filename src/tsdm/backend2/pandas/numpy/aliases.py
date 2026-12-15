r"""Type aliases shared by both pandas storage namespaces."""

__all__ = [
    "ArrayType",
    "DType",
    "DTypeArg",
    "DataTypeNamespace",
    "Device",
    "Namespace",
    "ScalarType",
]


from typing import Never, Protocol

import numpy as np
from pandas import Series
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import (
    Dtype as PandasDtypeArg,
    Scalar as PandasScalarType,
)

from tsdm.backend2.abstract import (
    ArrayAPI_Extension,
    BinaryDataTypes,
    NumericalDataTypeNamespace,
    StringDataTypes,
    TemporalDataTypes,
)

type ArrayType = Series
type ScalarType = PandasScalarType | NAType | NaTType | None
type DType = np.dtype
type DTypeArg = PandasDtypeArg
type Device = Never


class DataTypeNamespace(
    NumericalDataTypeNamespace[ArrayType, DType],
    StringDataTypes[DType],
    BinaryDataTypes[DType],
    TemporalDataTypes[DType],
    Protocol,
):
    r"""Namespace for numpy data types."""


type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
