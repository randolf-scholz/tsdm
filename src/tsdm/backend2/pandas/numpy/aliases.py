r"""Type aliases shared by both pandas storage namespaces."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DataType",
    "DataTypeNamespace",
    "DeviceType",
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
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    NumericalDataTypes[DataType],
    StringDataTypes[DataType],
    BinaryDataTypes[DataType],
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
