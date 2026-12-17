r"""Type aliases for the Numpy backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DataTypeNamespace",
    "DeviceType",
    "Namespace",
    "ScalarType",
]


from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from tsdm.backend2.abstract import (
    ArrayNamespace,
    BinaryDataTypes,
    DataTypeRegistry,
    NumericalDataTypes,
    StringDataTypes,
    TemporalDataTypes,
)

type ArrayType[T: np.generic = Any] = NDArray[T]
type ScalarType = Any
type DataType = np.dtype
type DeviceType = Literal["cpu"]

type DTypeArg = DataType | type[np.generic] | str


# TODO: Use intersection type
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    NumericalDataTypes[DataType],
    BinaryDataTypes[DataType],
    StringDataTypes[DataType],
    TemporalDataTypes[DataType],
    Protocol,
): ...


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DataType,
    DeviceType,
    DataTypeNamespace,
]
