r"""Type aliases shared by both pandas storage namespaces."""

__all__ = [
    "ArrayType",
    "DTypeArg",
    "DTypeBackend",
    "DataType",
    "DeviceType",
    "NamespaceType",
    "RegistryType",
    "ScalarType",
    "SupportedDataTypes",
]

from enum import StrEnum
from typing import Never, Protocol

import pandas as pd
import pandas.api.typing.aliases as pdt
from pandas.api.typing import NaTType, NAType

from tsdm.backend2.abstract import (
    ArrayNamespace,
    DataTypeRegistry,
    NumericalDataTypes,
    StringDataTypes,
)
from tsdm.backend2.dtypes import DTypeError

type ArrayType = pd.Series
type ScalarType = pdt.Scalar | NAType | NaTType | None
type DataType = pdt.DtypeObj
type DeviceType = Never

type DTypeArg = pdt.Dtype


# TODO: Use intersection type
class SupportedDataTypes(  # ruff: ignore[D101]
    NumericalDataTypes[DataType],
    StringDataTypes[DataType],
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


class DTypeBackend(StrEnum):
    r"""Storage families supported by the pandas kernels."""

    ARROW = "pyarrow"
    NUMPY = "numpy_nullable"

    @classmethod
    def _missing_(cls, value: object) -> Never:
        raise DTypeError(f"Unknown dtype backend: {value!r}")
