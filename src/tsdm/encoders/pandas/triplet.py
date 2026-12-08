r"""Encode timeseries in triplet format."""

__all__ = ["TripletEncoder", "TripletDecoder"]

import math
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, ClassVar

import pandas as pd

from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr


@pretty_repr
@dataclass(slots=True)
class TripletEncoder(FittableEncoder[pd.DataFrame, pd.DataFrame]):
    r"""Convert a wide DataFrame to a tall DataFrame.

    All columns must share the same data type. Missing values are omitted from
    the tall representation. If `sparse=True`, variable labels are represented
    by sparse one-hot columns instead of a categorical variable column.

    Args:
        sparse: Whether to use a sparse representation.
        var_name: The name of the variable column.
        value_name: The name of the value column.

    Attributes:
        sparse: Whether to use a sparse representation.
        var_name: The name of the variable column.
        value_name: The name of the value column.
        value_dtype: The dtype of the value column.
        original_schema: The original schema (column -> dtype).
        categories: The stored categories.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "sparse",
        "var_name",
        "value_name",
        "value_dtype",
        "original_schema",
        "categories",
    )

    _: KW_ONLY

    sparse: bool = False
    var_name: str = "variable"
    value_name: str = "value"

    # dependent fields
    value_dtype: Any = field(init=False, default=UNDEFINED)
    original_schema: pd.Series = field(init=False, default=UNDEFINED)
    categories: pd.CategoricalDtype = field(init=False, default=UNDEFINED)

    def fit(self, data: pd.DataFrame, /) -> None:
        self.original_schema = data.dtypes
        self.categories = pd.CategoricalDtype(data.columns)

        # check that all columns have the same dtype
        if len(variable_dtypes := set(data.dtypes)) != 1:
            raise ValueError("All columns must have the same dtype!")

        self.value_dtype = variable_dtypes.pop()

    def encode(self, data: pd.DataFrame, /) -> pd.DataFrame:
        df = (
            data
            .melt(
                ignore_index=False,
                var_name=self.var_name,
                value_name=self.value_name,
            )
            .dropna(how="any")
            .astype({
                self.var_name: self.categories,
                self.value_name: self.value_dtype,
            })
            .sort_index()
        )

        if self.sparse:
            df = pd.get_dummies(
                df,
                columns=[self.var_name],
                sparse=True,
                prefix="",
                prefix_sep="",
            )
            # move value column to the end
            return df[df.columns[1:].union(df.columns[:1])]

        return df

    def decode(self, data: pd.DataFrame, /) -> pd.DataFrame:
        original_index = data.index

        if self.sparse:
            data = (
                data
                .iloc[:, :-1]
                .stack()
                .pipe(lambda frame: frame[frame == 1])
                .rename_axis(index=[*original_index.names, self.var_name])
                .reset_index(level=-1)
                .assign(**{self.value_name: data[self.value_name]})
            )

        df = data.pivot_table(
            # FIXME: with https://github.com/pandas-dev/pandas/pull/45994
            # simply use data.index.names instead then.
            index=data.index,
            columns=self.var_name,
            values=self.value_name,
            dropna=False,
        )

        index = (
            pd.MultiIndex.from_tuples(df.index, names=original_index.names)
            if isinstance(original_index, pd.MultiIndex)
            else df.index
        )

        return (
            df
            .set_axis(index, axis="index")
            .reindex(columns=self.original_schema.index)
            .astype(self.original_schema)
        )


@pretty_repr
@dataclass(slots=True)
class TripletDecoder(FittableEncoder[pd.DataFrame, pd.DataFrame]):
    r"""Convert a tall DataFrame to a wide DataFrame.

    Args:
        categories: The stored categories.
        sparse: Whether to use a sparse representation.
        value_name: The name of the value column.
        var_name: The name of the variable column.

    Attributes:
        categories: The stored categories.
        sparse: Whether to use a sparse representation.
        value_name: The name of the value column.
        var_name: The name of the variable column.
        original_schema: The original dtypes.
        value_dtype: The dtype of the value column.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "sparse",
        "value_name",
        "var_name",
        "categories",
        "original_schema",
        "value_dtype",
    )

    categories: pd.CategoricalDtype | Any = UNDEFINED

    _: KW_ONLY

    sparse: bool = False
    value_name: str = UNDEFINED
    var_name: str = UNDEFINED

    # fitted fields
    original_schema: Mapping[str, Any] = field(init=False, default=UNDEFINED)
    value_dtype: Any = field(init=False, default=UNDEFINED)

    def fit(self, data: pd.DataFrame, /) -> None:
        if self.sparse is UNDEFINED:
            self.sparse = len(data.columns) > 2
        if self.var_name is UNDEFINED:
            self.var_name = "variable" if self.sparse else str(data.columns[0])
        if self.value_name is UNDEFINED:
            self.value_name = str(data.columns[-1])
        if self.categories is UNDEFINED:
            self.categories = pd.CategoricalDtype(
                data.columns[:-1] if self.sparse else data[self.var_name].unique()
            )
        elif not isinstance(self.categories, pd.CategoricalDtype):
            self.categories = pd.CategoricalDtype(self.categories)

        self.value_dtype = data[self.value_name].dtype
        self.original_schema = data.dtypes.to_dict()

    def encode(self, data: pd.DataFrame, /) -> pd.DataFrame:
        original_index = data.index

        if self.sparse:
            data = (
                data
                .iloc[:, :-1]
                .stack()
                .pipe(lambda frame: frame[frame == 1])
                .rename_axis(index=[*original_index.names, self.var_name])
                .reset_index(level=-1)
                .assign(**{self.value_name: data[self.value_name]})
            )

        df = data.pivot_table(
            # TODO: FIX with https://github.com/pandas-dev/pandas/pull/45994
            # simply use data.index.names instead then.
            index=data.index,
            columns=self.var_name,
            values=self.value_name,
            dropna=False,
        )

        index = (
            pd.MultiIndex.from_tuples(df.index, names=original_index.names)
            if isinstance(original_index, pd.MultiIndex)
            else df.index
        )

        return (
            df
            .set_axis(index, axis="index")
            .reindex(
                columns=self.categories.categories.rename(self.var_name),
                fill_value=math.nan,
            )
            .sort_index()
        )

    def decode(self, data: pd.DataFrame, /) -> pd.DataFrame:
        df = (
            data
            .melt(
                ignore_index=False,
                var_name=self.var_name,
                value_name=self.value_name,
            )
            .dropna(how="any")
            .astype({
                self.var_name: self.categories,
                self.value_name: self.value_dtype,
            })
            .sort_index()
        )

        if self.sparse:
            df = pd.get_dummies(
                df,
                columns=[self.var_name],
                sparse=True,
                prefix="",
                prefix_sep="",
            )
            # move value column to the end
            df = df[df.columns[1:].union(df.columns[:1])]

        return df.reindex(columns=self.original_schema).astype(self.original_schema)
