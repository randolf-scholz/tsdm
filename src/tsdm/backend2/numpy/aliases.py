r"""Type aliases for the Numpy backend."""

__all__ = [
    "ArrayType",
    "DType",
    "DTypeArg",
    "DataTypeNamespace",
    "Device",
    "Namespace",
    "ScalarType",
]


from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.abstract import (
    ArrayAPI_Extension,
    BinaryDataTypes,
    NumericalDataTypeNamespace,
    StringDataTypes,
    TemporalDataTypes,
)

type ArrayType[T: np.generic = Any] = NDArray[T]
type ScalarType = Any
type DType = np.dtype
type Device = Literal["cpu"]

type DTypeArg = np.dtype | type[np.generic]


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
