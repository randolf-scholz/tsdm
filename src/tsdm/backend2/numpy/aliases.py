r"""Type aliases for the Numpy backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DeviceType",
    "NamespaceType",
    "RegistryType",
    "ScalarType",
    "SupportedDataTypes",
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
class SupportedDataTypes(  # ruff: ignore[D101]
    NumericalDataTypes[DataType],
    BinaryDataTypes[DataType],
    StringDataTypes[DataType],
    TemporalDataTypes[DataType],
    Protocol,
): ...


# TODO: Use intersection type
class RegistryType(DataTypeRegistry[DataType], SupportedDataTypes, Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class NamespaceType(  # ruff: ignore[D101]
    ArrayNamespace[ArrayType, ScalarType, DataType, DeviceType, RegistryType],
    SupportedDataTypes,
    Protocol,
): ...
