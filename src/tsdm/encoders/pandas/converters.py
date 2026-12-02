r"""Encoders for converting between backends."""

__all__ = [
    "FrameAsTensor",
    "FrameAsTensorDict",
    "FrameDTypeConverter",
    "FrameAsDict",
]

from collections.abc import Iterable, Mapping
from dataclasses import KW_ONLY, InitVar, dataclass, field
from types import EllipsisType
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import torch
from pandas import DataFrame
from torch import Tensor

from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr

type PandasDType = Any
type PandasDTypeArg = str | type | PandasDType


@pretty_repr
@dataclass(slots=True)
class FrameAsTensor(FittableEncoder[DataFrame, Tensor]):
    r"""Converts a `DataFrame` to a `torch.Tensor`.

    Note:
        - This encoder requires that the DataFrame is canonically indexed. (i.e. `index = range(len(df))`)
        - This encoder requires that the DataFrame is of a single (numerical) dtype.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("dtype", "device", "original_schema")

    dtype: torch.dtype | None = None
    r"""The default dtype."""
    device: str | torch.device | None = None
    r"""The device the tensors are stored in."""
    original_schema: Mapping[str, Any] = UNDEFINED
    r"""The original schema."""

    def fit(self, data: DataFrame, /) -> None:
        if data.index != pd.RangeIndex(len(data)):
            raise ValueError("DataFrame must be canonically indexed!")
        self.original_schema = data.dtypes.to_dict()

    def encode(self, data: DataFrame, /) -> Tensor:
        return torch.tensor(data.values, device=self.device, dtype=self.dtype)

    def decode(self, data: Tensor, /) -> DataFrame:
        array = data.detach().cpu().numpy()
        df = DataFrame(array, columns=self.original_schema)
        return df.astype(self.original_schema)


@pretty_repr
@dataclass(slots=True)
class FrameAsTensorDict(FittableEncoder[DataFrame, dict[str, Tensor]]):
    r"""Encodes a DataFrame as a dict of Tensors.

    This is useful for passing a DataFrame to a PyTorch model.
    One can specify groups of columns to be encoded as a single Tensor.
    They must share the same dtype.

    Note:
        - Each column must be assigned to exactly one group.
        - The special value `...` (`Ellipsis`) can be used to indicate that all unspecified columns belong to a group.
        - Encoding the index is mandatory, except if the data is canonically indexed.
          (i.e. `index = RangeIndex(len(df))`)
        - This Encoder is basically equivalent to `FrameAsDict` followed by `MapEncoders` wrapping `FrameAsTensor`
          for each group, but it also encodes the index.
        - Missing columns are allowed (submodular), and will be filled with `NAN`-values if the datatype allows it.

    Examples:
        >>> from pandas import DataFrame
        >>> from tsdm.encoders.pandas import FrameAsTensorDict
        >>> df = DataFrame(
        ...     {
        ...         "ID": [10, 21, 33],
        ...         "mask": [True, False, False],
        ...         "x": [-2.1, 7.3, 3.5],
        ...         "y": [0.1, 0.2, 0.3],
        ...     }
        ... ).set_index("ID")
        >>> encoder = FrameAsTensorDict(
        ...     {
        ...         "index": "ID",
        ...         "mask": "mask",
        ...         "features": ["x", "y"],
        ...     }
        ... )
        >>> encoder.fit(df)
        >>> encoded = encoder.encode(df)
        >>> assert isinstance(encoded, dict)
        >>> decoded = encoder.decode(encoded)
        >>> pd.testing.assert_frame_equal(df, decoded)

    Attributes:
        original_index: The original index columns
        original_schema: The original schema (columns -> dtype)
        target_groups: The target groups (group_name -> columns)
        target_devices: The target device (group_name -> device)
        target_dtypes: The target dtypes (group_name -> dtype)

    Args:
        groups: The schema for grouping the columns (group_name -> columns).
        dtypes: The dtype for each group (group_name -> dtype).
        devices: The device for each group (group_name -> device).
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "original_index",
        "original_schema",
        "target_groups",
        "target_devices",
        "target_dtypes",
    )

    # Attributes (type hints represent post-fit attributes)
    groups: InitVar[Mapping[str, EllipsisType | list[str] | str]]
    r"""The schema for grouping the columns (group_name -> columns)."""

    _: KW_ONLY

    dtypes: InitVar[
        Mapping[str | EllipsisType, None | torch.dtype] | (torch.dtype | None)
    ] = None
    r"""The dtype for each group (group_name -> dtype)."""
    devices: InitVar[
        Mapping[str | EllipsisType, None | str | torch.device]
        | (torch.device | str | None)
    ] = None
    r"""The device for each group (group_name -> device)."""

    # Fitted attributes
    original_index: list[str] = field(init=False, default=UNDEFINED)
    original_schema: dict[str, Any] = field(init=False, default=UNDEFINED)
    target_groups: dict[str, list[str]] = field(init=False, default=UNDEFINED)
    target_devices: dict[str, torch.device | str | None] = field(
        init=False, default=UNDEFINED
    )
    target_dtypes: dict[str, torch.dtype | None] = field(init=False, default=UNDEFINED)

    @property
    def requires_fit(self) -> bool:
        return (
            super().requires_fit
            or ... in self.target_groups.values()
            or ... in self.target_dtypes
            or ... in self.target_devices
        )

    def __post_init__(
        self,
        groups: Mapping[str, EllipsisType | list[str] | str],
        dtypes: Mapping[str | EllipsisType, torch.dtype | None] | (torch.dtype | None),
        devices: Mapping[str | EllipsisType, torch.device | str | None]
        | (torch.device | str | None),
    ) -> None:
        self.target_groups = {  # type: ignore
            k: (... if v is ... else [v] if isinstance(v, str) else v)
            for k, v in groups.items()
        }
        self.target_dtypes = (
            dict(dtypes)  # type: ignore
            if isinstance(dtypes, Mapping)
            else dict.fromkeys(self.target_groups, dtypes)
        )
        self.target_devices = (
            dict(devices)  # type: ignore
            if isinstance(devices, Mapping)
            else dict.fromkeys(self.target_groups, devices)
        )

    def fit(self, data: DataFrame, /) -> None:
        # check the index of the dataframe
        self.original_index = list(data.index.names)

        # reset the index if it is not the default index
        match data.index:
            case pd.RangeIndex(start=0, step=1, stop=stop) if stop == len(data):
                pass
            case _:
                data = data.reset_index()

        # get the original dtypes
        self.original_schema = data.dtypes.to_dict()

        # substitute the ellipsis in target_groups values
        ellipsis_cols: list[str] = _get_ellipsis_cols(data, self.target_groups.values())
        for group, cols in self.target_groups.items():
            if cols is ...:  # NOTE: https://github.com/microsoft/pyright/issues/10721
                self.target_groups[group] = ellipsis_cols
            else:
                self.target_groups[group] = cols

        # substitute the ellipsis in target_groups keys
        dtype = self.target_dtypes.pop(Ellipsis, None)  # type: ignore
        for group in self.target_groups.keys() - self.target_dtypes.keys():
            self.target_dtypes[group] = dtype

        # substitute the ellipsis in target_devices keys
        device = self.target_devices.pop(Ellipsis, None)  # type: ignore
        for group in self.target_groups.keys() - self.target_devices.keys():
            self.target_devices[group] = device

        if (
            self.target_dtypes.keys() & self.target_devices.keys()
            != self.target_groups.keys()
        ):
            raise ValueError(
                "Schema, dtypes and device columns must share groups!"
                f"\nSchema: {self.target_groups}"
                f"\ndtypes: {self.target_dtypes}"
                f"\ndevice: {self.target_devices}"
            )

        schema_cols = {*cols for cols in self.target_groups.values()}  # pyrefly: ignore[not-a-type]
        data_cols = set(data.columns)
        if missing_cols := schema_cols - data_cols:
            raise ValueError(f"Missing columns {missing_cols}!")
        if extra_cols := data_cols - schema_cols:
            raise ValueError(f"Extra columns {extra_cols}!")

    def encode(self, data: DataFrame, /) -> dict[str, Tensor]:
        r"""Encode a DataFrame as a dictionary of tensors.

        Each group contains the columns selected by the fitted schema. All selected
        columns must be present; missing columns raise `KeyError`.
        """
        data = data.reset_index()
        return {
            # FIXME: https://github.com/pandas-dev/pandas/issues/22791
            group: torch.tensor(
                np.stack([data[col].to_numpy() for col in cols], axis=-1),
                device=self.target_devices[group],
                dtype=self.target_dtypes[group],
            ).squeeze()
            for group, cols in self.target_groups.items()
        }

    def decode(self, data: Mapping[str, Tensor], /) -> DataFrame:
        # convert the tensors to dataframes
        dfs = [
            DataFrame(tensor.detach().cpu().numpy(), columns=self.target_groups[group])
            for group, tensor in data.items()
        ]

        # Assemble the DataFrame
        df = (
            pd.concat(dfs, axis="columns")
            # restores column order / adds missing columns
            .reindex(columns=self.original_schema)
            # restore original dtypes
            .astype(self.original_schema)
        )

        if self.original_index != [None]:
            df = df.set_index(self.original_index)

        return df


@pretty_repr
@dataclass(slots=True)
class FrameDTypeConverter(FittableEncoder[DataFrame, DataFrame]):
    r"""Converts dtypes of a DataFrame.

    Note:
        - If a column is not present, it will be ignored.
        - If `...` (`Ellipsis`) is given,
          all unspecified columns will be converted to the given dtype.
          (Ellipsis will be removed during `.fit()`)
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("target_dtypes", "original_schema")

    dtypes: InitVar[PandasDTypeArg | Mapping[Any, PandasDTypeArg]]

    target_dtypes: dict[Any, PandasDTypeArg] = field(init=False)
    r"""The target dtypes."""
    original_schema: dict[str, Any] = field(init=False, default=UNDEFINED)
    r"""The original dtypes."""

    def __post_init__(
        self, dtypes: PandasDTypeArg | Mapping[Any, PandasDTypeArg]
    ) -> None:
        self.target_dtypes = (
            dict(dtypes) if isinstance(dtypes, Mapping) else {...: dtypes}
        )

    def fit(self, data: DataFrame, /) -> None:
        self.original_schema = data.dtypes.to_dict()

        if Ellipsis in self.target_dtypes:
            fill_dtype = self.target_dtypes.pop(Ellipsis)
            ellipsis_cols: list = _get_ellipsis_cols(data, self.target_dtypes)
            for col in ellipsis_cols:
                self.target_dtypes[col] = fill_dtype

    def encode(self, data: DataFrame, /) -> DataFrame:
        return data.astype({k: self.target_dtypes[k] for k in data.columns})

    def decode(self, data: DataFrame, /) -> DataFrame:
        return data.astype({k: self.original_schema[k] for k in data.columns})


def _get_ellipsis_cols[T](
    df: DataFrame, /, schema: Iterable[EllipsisType | T | list[T]]
) -> list[T]:
    r"""Determine the column name for the ellipsis."""
    original_columns: set[T] = set(df.columns)
    selected_columns = original_columns.copy()

    if Ellipsis in original_columns:
        raise ValueError("Ellipsis is a reserved column name!")

    for el in schema:
        match el:
            case EllipsisType():
                continue
            case list(cols):
                if original_columns.issuperset(cols):
                    selected_columns -= set(cols)
                    continue
                raise ValueError(f"Columns {cols} are not present in the DataFrame!")
            case col:
                if col in original_columns:
                    selected_columns.remove(col)
                    continue
                raise ValueError(f"Column {col} is not present in the DataFrame!")

    # NOTE: In order to get the columns in the original order,
    #  we need to iterate over the original columns.
    #  simply doing list(selected_columns) would yield the columns in a different order.
    return [col for col in df.columns if col in selected_columns]


@pretty_repr
@dataclass(slots=True)
class FrameAsDict(FittableEncoder[DataFrame, dict[str, DataFrame]]):
    r"""Encodes a DataFrame as a dict of DataFrames.

    Note:
        - Each column must be assigned to exactly one group.
        - The special value `...` (`Ellipsis`) can be used to indicate that all unspecified columns belong to a group.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = ("original_schema", "target_groups")

    # Attributes (type hints represent post-fit attributes)
    groups: InitVar[Mapping[str, list[str] | EllipsisType]]
    r"""The schema for grouping the columns (group_name -> columns)."""

    # Fitted attributes
    original_schema: dict[str, Any] = field(init=False, default=UNDEFINED)
    target_groups: dict[str, list[str]] = field(init=False, default=UNDEFINED)

    @property
    def requires_fit(self) -> bool:
        return super().requires_fit or ... in self.target_groups.values()

    def __post_init__(
        self, groups: Mapping[str, EllipsisType | list[str] | str]
    ) -> None:
        self.target_groups = {  # type: ignore
            k: (... if v is ... else [v] if isinstance(v, str) else v)
            for k, v in groups.items()
        }

    def fit(self, data: DataFrame, /) -> None:
        # get the original dtypes
        self.original_schema = data.dtypes.to_dict()

        ellipsis_cols: list[str] = _get_ellipsis_cols(data, self.target_groups.values())
        for group, cols in self.target_groups.items():
            if cols is ...:  # NOTE: https://github.com/microsoft/pyright/issues/10721
                self.target_groups[group] = ellipsis_cols
            else:
                self.target_groups[group] = cols

        schema_cols = {*cols for cols in self.target_groups.values()}  # pyrefly: ignore[not-a-type]
        data_cols = set(data.columns)
        if missing_cols := schema_cols - data_cols:
            raise ValueError(f"Missing columns {missing_cols}!")
        if extra_cols := data_cols - schema_cols:
            raise ValueError(f"Extra columns {extra_cols}!")

    def encode(self, data: DataFrame, /) -> dict[str, DataFrame]:
        r"""Encode a DataFrame as a dictionary of DataFrames.

        Each group contains the columns selected by the fitted schema. All selected
        columns must be present; missing columns raise `KeyError`.
        """
        return {key: data[cols] for key, cols in self.target_groups.items()}

    def decode(self, data: Mapping[str, DataFrame], /) -> DataFrame:
        # Assemble the DataFrame
        return (
            pd.concat(data.values(), axis="columns")
            .astype(self.original_schema)  # restores dtypes
            .reindex(columns=self.original_schema)  # restores column order
        )
