r"""Type aliases shared by both pandas storage namespaces."""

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


from typing import Never, Protocol

import numpy as np
from pandas import Series
from pandas.api.typing import NaTType, NAType
from pandas.api.typing.aliases import (
    Dtype as PandasDtypeArg,
    Scalar as PandasScalarType,
)

from tsdm.backend2.abstract import (
    ArrayNamespace,
    BinaryDataTypes,
    DataTypeRegistry,
    NumericalDataTypes,
    StringDataTypes,
    TemporalDataTypes,
)

type ArrayType = Series
type ScalarType = PandasScalarType | NAType | NaTType | None
type DataType = np.dtype
type DeviceType = Never

type DTypeArg = PandasDtypeArg


# TODO: Use intersection type
class SupportedDataTypes(  # ruff: ignore[D101]
    NumericalDataTypes[DataType],
    StringDataTypes[DataType],
    BinaryDataTypes[DataType],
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
