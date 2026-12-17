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

import pandas as pd
import pandas.api.typing.aliases as pdt
from pandas.api.typing import NaTType, NAType
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    NumericalDataTypes,
    StringDataTypes,
)

type ArrayType = pd.Series
type ScalarType = pdt.Scalar | NAType | NaTType | None
type DataType = BaseMaskedDtype | pd.StringDtype
type DeviceType = Never

type DTypeArg = pdt.Dtype


# TODO: Use intersection type
class DataTypeNamespace(  # ruff: ignore[D101]
    DataTypeRegistry[DataType],
    NumericalDataTypes[DataType],
    StringDataTypes[DataType],
    Protocol,
): ...


type Namespace = ArrayNamespace[
    ArrayType,
    ScalarType,
    DataType,
    DeviceType,
    DataTypeNamespace,
]
