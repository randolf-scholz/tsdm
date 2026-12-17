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

import pandas as pd
import pandas.api.typing.aliases as pdt
from pandas.api.typing import NaTType, NAType

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    ExtendedDataTypes,
)

type ArrayType = pd.Series
type ScalarType = pdt.Scalar | NAType | NaTType | None
type DataType = pd.ArrowDtype
type DeviceType = Never

type DTypeArg = pdt.Dtype


# TODO: Use intersection type
class SupportedDataTypes(ExtendedDataTypes[DataType], Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class RegistryType(DataTypeRegistry[DataType], SupportedDataTypes, Protocol): ...  # ruff: ignore[D101]


# TODO: Use intersection type
class NamespaceType(  # ruff: ignore[D101]
    ArrayNamespace[ArrayType, ScalarType, DataType, DeviceType, RegistryType],
    SupportedDataTypes,
    Protocol,
): ...
