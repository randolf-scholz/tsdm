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


from typing import Never

import pandas as pd
import pandas.api.typing.aliases as pdt
from pandas.api.typing import NaTType, NAType

from tsdm.backend2.abstract import ArrayAPI_Extension, ExtendedDataTypeNamespace

type ArrayType = pd.Series
type ScalarType = pdt.Scalar | NAType | NaTType | None
type DType = pd.ArrowDtype
type Device = Never

type DTypeArg = pdt.Dtype

type DataTypeNamespace = ExtendedDataTypeNamespace[ArrayType, DType]

type Namespace = ArrayAPI_Extension[
    ArrayType,
    ScalarType,
    DType,
    Device,
    DataTypeNamespace,
]
