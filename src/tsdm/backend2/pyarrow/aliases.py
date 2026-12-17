r"""Type aliases for the PyArrow backend."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DataTypeNamespace",
    "DeviceType",
    "Namespace",
    "ScalarType",
]

from typing import Any, Never, Protocol

import pyarrow as pa

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    ExtendedDataTypes,
)

type ArrayType = pa.Array
type ScalarType = pa.Scalar | Any | None
type DataType = pa.DataType
type DeviceType = Never

type DTypeArg = DataType | str


# TODO: Use intersection type
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    ExtendedDataTypes[DataType],
    Protocol,
): ...


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DataType,
    DeviceType,
    DataTypeNamespace,
]
