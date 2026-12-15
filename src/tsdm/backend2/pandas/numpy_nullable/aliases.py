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

import pandas as pd
import pandas.api.typing.aliases as pdt
from pandas.api.typing import NaTType, NAType
from pandas.core.dtypes.dtypes import BaseMaskedDtype

from tsdm.backend2.abstract import (
    ArrayAPI_Extension,
    NumericalDataTypeNamespace,
    StringDataTypes,
)

type ArrayType = pd.Series
type ScalarType = pdt.Scalar | NAType | NaTType | None
type DType = BaseMaskedDtype
type DTypeArg = pdt.Dtype
type Device = Never


class DataTypeNamespace(
    NumericalDataTypeNamespace[ArrayType, DType],
    StringDataTypes[DType],
    Protocol,
):
    r"""Namespace for `numpy_nullable` pandas data types."""


type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
