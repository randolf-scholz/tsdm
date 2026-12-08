r"""Shared array factories and input data for backend tests."""

__all__ = [
    "ARRAY_FACTORIES",
    "NATIVE_DTYPES",
    "RAW_DATA_SAMPLES",
    "ARRAY_SAMPLES",
    "FLOAT_SAMPLES",
    "NULLABLE_FLOAT_SAMPLES",
    "TABULAR_ROUND_TRIP_SAMPLES",
    "TO_LIST_FACTORIES",
    "NUMPY_TEMPORAL_ARRAYS",
    "TEMPORAL_ARRAYS",
    "compare_py_list",
    "make_array",
    "sample_values",
]

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import Flag, auto
from math import inf, isnan, nan, pi
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import torch as pt

if TYPE_CHECKING:
    from tsdm.backend2.protocols import PyScalar


type Array = Any
type Backend = str
type DtypeName = str
type Dtype = Any

_EPOCH = datetime(1970, 1, 1)
_EPOCH_UTC = _EPOCH.replace(tzinfo=UTC)
_TEMPORAL_OFFSETS: dict[Literal["ms", "us", "ns"], timedelta] = {
    "ms": timedelta(milliseconds=1),
    "us": timedelta(microseconds=1),
    # Polars converts temporal values to Python's microsecond resolution.
    "ns": timedelta(microseconds=1),
}

RAW_DATA_SAMPLES: Final[dict[DtypeName | None, list[PyScalar] | None]] = {
    None: None,  # Unavailable dtype, distinct from the native null dtype.
    "null": [None],
    "bool": [None, True, False],
    "string": [None, "foo", "bar", ""],
    **{
        f"i{bits}": [None, -(2 ** (bits - 1)), 0, 2 ** (bits - 1) - 1]
        for bits in (8, 16, 32, 64)
    },
    **{f"u{bits}": [None, 0, 1, 2**bits - 1] for bits in (8, 16, 32, 64)},
    "int128": [None, -(2**127), 0, 2**127 - 1],
    "uint128": [None, 0, 1, 2**128 - 1],
    # Round pi to each dtype first so the Python float round-trips exactly.
    **{
        f"f{bits}": [None, 0.0, -0.0, 1.0, rounded_pi, nan, inf, -inf]
        for bits, rounded_pi in (
            (16, float(np.float16(pi))),
            (32, float(np.float32(pi))),
            (64, pi),
        )
    },
    **{
        f"c{bits}": [
            None,
            0j,
            1 + 2j,
            complex(1, inf),
            complex(-inf, 1),
            complex(nan, 1),
            complex(1, nan),
            complex(nan, inf),
            complex(inf, nan),
            complex(nan, nan),
        ]
        for bits in (32, 64, 128)
    },
    **{
        f"duration_{unit}": [None, -offset, timedelta(), offset]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}": [None, _EPOCH - offset, _EPOCH, _EPOCH + offset]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
    **{
        f"timestamp_{unit}_utc": [
            None,
            _EPOCH_UTC - offset,
            _EPOCH_UTC,
            _EPOCH_UTC + offset,
        ]
        for unit, offset in _TEMPORAL_OFFSETS.items()
    },
}


_DTYPE_ALIASES: dict[DtypeName, DtypeName] = {
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "float16": "f16",
    "float32": "f32",
    "float64": "f64",
    "complex32": "c32",
    "complex64": "c64",
    "complex128": "c128",
}


# Define sample dtypes with native libraries so the backend code under test
# cannot influence fixture construction.
NATIVE_DTYPES: Final[dict[Backend, dict[DtypeName, Dtype | None]]] = {
    "numpy": {
        "bool": np.dtype(np.bool_),
        "i8": np.dtype(np.int8),
        "i16": np.dtype(np.int16),
        "i32": np.dtype(np.int32),
        "i64": np.dtype(np.int64),
        "u8": np.dtype(np.uint8),
        "u16": np.dtype(np.uint16),
        "u32": np.dtype(np.uint32),
        "u64": np.dtype(np.uint64),
        "f16": np.dtype(np.float16),
        "f32": np.dtype(np.float32),
        "f64": np.dtype(np.float64),
        "c32": None,
        "c64": np.dtype(np.complex64),
        "c128": np.dtype(np.complex128),
        "duration_ms": np.dtype("timedelta64[ms]"),
        "duration_us": np.dtype("timedelta64[us]"),
        "duration_ns": np.dtype("timedelta64[ns]"),
        "timestamp_ms": np.dtype("datetime64[ms]"),
        "timestamp_us": np.dtype("datetime64[us]"),
        "timestamp_ns": np.dtype("datetime64[ns]"),
        "null": None,
        "string": np.dtype(np.str_),
    },
    "torch": {
        "bool": pt.bool,
        "i8": pt.int8,
        "i16": pt.int16,
        "i32": pt.int32,
        "i64": pt.int64,
        "u8": pt.uint8,
        "u16": pt.uint16,
        "u32": pt.uint32,
        "u64": pt.uint64,
        "f16": pt.float16,
        "f32": pt.float32,
        "f64": pt.float64,
        "c32": None,
        "c64": pt.complex64,
        "c128": pt.complex128,
    },
    "pandas-numpy": {
        "bool": pd.BooleanDtype(),
        "i8": pd.Int8Dtype(),
        "i16": pd.Int16Dtype(),
        "i32": pd.Int32Dtype(),
        "i64": pd.Int64Dtype(),
        "u8": pd.UInt8Dtype(),
        "u16": pd.UInt16Dtype(),
        "u32": pd.UInt32Dtype(),
        "u64": pd.UInt64Dtype(),
        "f16": None,
        "f32": pd.Float32Dtype(),
        "f64": pd.Float64Dtype(),
        "c32": None,
        "c64": np.dtype(np.complex64),
        "c128": np.dtype(np.complex128),
        "duration_ms": np.dtype("timedelta64[ms]"),
        "duration_us": np.dtype("timedelta64[us]"),
        "duration_ns": np.dtype("timedelta64[ns]"),
        "timestamp_ms": np.dtype("datetime64[ms]"),
        "timestamp_us": np.dtype("datetime64[us]"),
        "timestamp_ns": np.dtype("datetime64[ns]"),
        "timestamp_ms_utc": pd.DatetimeTZDtype(unit="ms", tz="UTC"),
        "timestamp_us_utc": pd.DatetimeTZDtype(unit="us", tz="UTC"),
        "timestamp_ns_utc": pd.DatetimeTZDtype(unit="ns", tz="UTC"),
        "null": None,
        "string": pd.StringDtype(storage="python"),
    },
    "pandas-arrow": {
        "bool": pa.bool_(),
        "i8": pa.int8(),
        "i16": pa.int16(),
        "i32": pa.int32(),
        "i64": pa.int64(),
        "u8": pa.uint8(),
        "u16": pa.uint16(),
        "u32": pa.uint32(),
        "u64": pa.uint64(),
        "f32": pa.float32(),
        "f64": pa.float64(),
        "f16": None,
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
        "null": pa.null(),
        "string": pa.large_string(),
    },
    "polars": {
        "bool": pl.Boolean(),
        "i8": pl.Int8(),
        "i16": pl.Int16(),
        "i32": pl.Int32(),
        "i64": pl.Int64(),
        "u8": pl.UInt8(),
        "u16": pl.UInt16(),
        "u32": pl.UInt32(),
        "u64": pl.UInt64(),
        "f16": pl.Float16(),
        "f32": pl.Float32(),
        "f64": pl.Float64(),
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pl.Duration("ms"),
        "duration_us": pl.Duration("us"),
        "duration_ns": pl.Duration("ns"),
        "timestamp_ms": pl.Datetime("ms"),
        "timestamp_us": pl.Datetime("us"),
        "timestamp_ns": pl.Datetime("ns"),
        "timestamp_ms_utc": pl.Datetime("ms", time_zone="UTC"),
        "timestamp_us_utc": pl.Datetime("us", time_zone="UTC"),
        "timestamp_ns_utc": pl.Datetime("ns", time_zone="UTC"),
        "null": pl.Null(),
        "string": pl.String(),
        "int128": pl.Int128(),
        "uint128": pl.UInt128(),
    },
    "pyarrow": {
        "bool": pa.bool_(),
        "i8": pa.int8(),
        "i16": pa.int16(),
        "i32": pa.int32(),
        "i64": pa.int64(),
        "u8": pa.uint8(),
        "u16": pa.uint16(),
        "u32": pa.uint32(),
        "u64": pa.uint64(),
        "f32": pa.float32(),
        "f64": pa.float64(),
        "f16": None,
        "c32": None,
        "c64": None,
        "c128": None,
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
        "null": pa.null(),
        "string": pa.string(),
    },
}


def sample_values(backend: Backend, name: DtypeName, /) -> list[PyScalar]:
    r"""Return the raw sample, omitting the leading null for non-nullable dtypes."""
    name = _DTYPE_ALIASES.get(name, name)
    values = RAW_DATA_SAMPLES[name]
    assert values is not None
    dtype = NATIVE_DTYPES[backend][name]
    nullable = backend in {"pyarrow", "pandas-arrow", "polars"} or (
        isinstance(dtype, pd.api.extensions.ExtensionDtype) and dtype.kind not in "mM"
    )
    return values if nullable else values[1:]


def make_array(
    backend: Backend, values: Sequence[PyScalar], /, *, dtype: DtypeName
) -> Array:
    r"""Construct a typed native array with distinct nulls and NaNs."""
    native_dtype = NATIVE_DTYPES[backend][dtype]
    assert native_dtype is not None
    match backend:
        case "numpy":
            return np.array(values, dtype=native_dtype)
        case "torch":
            return pt.tensor(values, dtype=native_dtype)
        case "pandas-numpy":
            with pd.option_context("future.distinguish_nan_and_na", True):  # noqa: FBT003
                return pd.Series(values, dtype=native_dtype)
        case "pandas-arrow":
            data = pa.array(values, type=native_dtype, from_pandas=False)
            return pd.Series(data, dtype=pd.ArrowDtype(native_dtype))
        case "polars":
            return pl.Series(values, dtype=native_dtype)
        case "pyarrow":
            return pa.array(values, type=native_dtype, from_pandas=False)
        case _:
            raise KeyError(backend)


ARRAY_FACTORIES: Final = {
    "numpy": np.array,
    "pandas": pd.Series,
    "torch": pt.tensor,
    "polars": pl.Series,
    "pyarrow": pa.array,
}


ARRAY_SAMPLES: Final[Mapping[Backend, Mapping[DtypeName, Array]]] = frozendict(
    (
        backend,
        frozendict(
            (
                name,
                None
                if dtype is None
                else make_array(backend, sample_values(backend, name), dtype=name),
            )
            for name, dtype in dtypes.items()
        ),
    )
    for backend, dtypes in NATIVE_DTYPES.items()
)

FLOAT_SAMPLES: Final = {
    backend: samples["f64"] for backend, samples in ARRAY_SAMPLES.items()
}
NULLABLE_FLOAT_SAMPLES: Final = {
    backend: array
    for backend, array in FLOAT_SAMPLES.items()
    if sample_values(backend, "f64")[0] is None
}

TO_LIST_FACTORIES: Final[dict[Backend, Callable[[Any], list[PyScalar]]]] = {
    "numpy": np.ndarray.tolist,
    "torch": pt.Tensor.tolist,
    "pandas-numpy": pd.Series.to_list,
    "pandas-arrow": pd.Series.to_list,
    "polars": pl.Series.to_list,
    "pyarrow": pa.Array.to_pylist,
}


def _eq(x: PyScalar, y: PyScalar, /) -> bool:
    r"""Compare scalars of the same type, matching NaNs component by component."""
    if isinstance(x, complex):
        return _eq(x.real, y.real) and _eq(x.imag, y.imag)
    return x == y or (isinstance(x, float) and isnan(x) and isnan(y))


def compare_py_list(x: list, y: list, /) -> bool:
    r"""Check that corresponding Python elements have the same type and value."""
    return (
        len(x) == len(y)
        and all(type(value) is type(other) for value, other in zip(x, y, strict=True))
        and all(_eq(value, other) for value, other in zip(x, y, strict=True))
    )


_NANOSECOND_VALUES = {
    "duration_ns": (pd.Timedelta(-1, unit="ns"), pd.Timedelta(1, unit="ns")),
    "timestamp_ns": (pd.Timestamp(-1, unit="ns"), pd.Timestamp(1, unit="ns")),
    "timestamp_ns_utc": (
        pd.Timestamp(-1, unit="ns", tz=UTC),
        pd.Timestamp(1, unit="ns", tz=UTC),
    ),
}

TABULAR_ROUND_TRIP_SAMPLES: Final[dict[str, tuple[Backend, DtypeName, Array]]] = {
    f"{backend}-{name}": (
        backend,
        name,
        make_array(backend, [None, *_NANOSECOND_VALUES[name]], dtype=name)
        if backend != "polars" and name in _NANOSECOND_VALUES
        else array,
    )
    for backend in NULLABLE_FLOAT_SAMPLES
    for name, array in ARRAY_SAMPLES[backend].items()
    if array is not None
}

_DATETIME = np.array(["NaT", "2025-01-01"], dtype="datetime64[ns]")
_TIMEDELTA = np.array(["NaT", 1], dtype="timedelta64[ns]")
NUMPY_TEMPORAL_ARRAYS: Final = {
    "numpy-datetime": _DATETIME,
    "numpy-timedelta": _TIMEDELTA,
}
TEMPORAL_ARRAYS: Final = {
    **NUMPY_TEMPORAL_ARRAYS,
    "pandas-datetime": pd.Series(_DATETIME),
    "pandas-timedelta": pd.Series(_TIMEDELTA),
}


class CastingOption(Flag):
    # switches
    UNSIGNED_OVERFLOW = auto()  # flags u16(1000) -> u8(232)
    UNSIGNED_UNDERFLOW = auto()  # flags i8(-1) -> u8(255)
    INTEGER_OVERFLOW = auto()  # flags i32(1000) -> i8(-24)
    INTEGER_UNDERFLOW = auto()  # flags i32(-1000) -> i8(24)
    FLOAT_TRUNCATION = auto()  # flags f32(1.4) -> i32(1)
    FLOAT_OVERFLOW = auto()  # flags f64(1e40) -> INF
    FLOAT_UNDERFLOW = auto()  # flags f64(1e-50) -> f32(0)
    FLOAT_ROUNDING = auto()  # flags f64(1.1) -> f32(1.1)
    COMPLEX_TRUNCATION = auto()  # flags c64(1.0j) -> f32(0.0)
    BOOL_NON_BINARY = auto()  # flags i8(2) -> b1(True)

    SAME_KIND = auto()  # flags x.dtype.kind != y.dtype.kind
    SAME_VALUE = auto()  # flags any(x != y) (up to null/NaN)

    NEVER = 0  # flags nothing

    def resolve(self) -> CastingOption:
        r"""Include the specific rejection rules implied by the generic checks.

        `SAME_KIND` includes losses that always cross dtype kinds. For
        losses that can also occur within one kind, the source and target
        dtypes determine whether that rule applies.
        """
        resolved = self
        if self.SAME_KIND in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
            )
        if self.SAME_VALUE in self:
            resolved = resolved | (
                self.UNSIGNED_UNDERFLOW
                | self.FLOAT_TRUNCATION
                | self.COMPLEX_TRUNCATION
                | self.BOOL_NON_BINARY
                | self.UNSIGNED_OVERFLOW
                | self.INTEGER_OVERFLOW
                | self.INTEGER_UNDERFLOW
                | self.FLOAT_OVERFLOW
                | self.FLOAT_UNDERFLOW
                | self.FLOAT_ROUNDING
            )
        return resolved


C = CastingOption

ASTYPE_OPTIONS = (
    C.UNSIGNED_OVERFLOW
    | C.UNSIGNED_UNDERFLOW
    | C.INTEGER_OVERFLOW
    | C.INTEGER_UNDERFLOW
    | C.FLOAT_TRUNCATION
    # | C.FLOAT_OVERFLOW
    # | C.FLOAT_UNDERFLOW
    # | C.FLOAT_ROUNDING
    | C.COMPLEX_TRUNCATION
    # | C.BOOL_NON_BINARY
).resolve()

ASARRAY_OPTIONS = ASTYPE_OPTIONS.resolve()


SAFE_CAST = ASTYPE_OPTIONS | C.FLOAT_OVERFLOW | C.FLOAT_UNDERFLOW
SAFE_CAST_SAME_VALUE = (ASTYPE_OPTIONS | C.SAME_VALUE).resolve()


class Case(NamedTuple):
    r"""Typed cast input and the single rule it exercises.

    `NEVER` marks a cast that violates none of the rules.
    """

    value: PyScalar | list[PyScalar]
    source_dtype: DtypeName
    target_type: DtypeName
    expected: CastingOption

    def materialize(self) -> list:
        values = self.value if isinstance(self.value, list) else [self.value]
        if self.source_dtype == "c64":
            # Arrow has no native complex64 dtype.
            return np.array(values, dtype=np.complex64).tolist()
        return pa.array(
            values,
            type=NATIVE_DTYPES["pyarrow"][self.source_dtype],
            from_pandas=False,
        ).tolist()


CAST_CASES: Final[Mapping[str, Case]] = frozendict({
    "i32-to-u32-negative": Case(-1, "i32", "u32", C.UNSIGNED_UNDERFLOW),
    "u16-to-u8-overflow": Case(1000, "u16", "u8", C.UNSIGNED_OVERFLOW),
    "i32-to-i8-overflow": Case(128, "i32", "i8", C.INTEGER_OVERFLOW),
    "i32-to-i8-underflow": Case(-129, "i32", "i8", C.INTEGER_UNDERFLOW),
    "u32-to-i32-overflow": Case(2**31, "u32", "i32", C.INTEGER_OVERFLOW),
    "f64-to-f32-overflow": Case(1e40, "f64", "f32", C.FLOAT_OVERFLOW),
    "f64-to-f32-underflow": Case(1e-50, "f64", "f32", C.FLOAT_UNDERFLOW),
    "i64-to-f64-rounding": Case(2**53 + 1, "i64", "f64", C.FLOAT_ROUNDING),
    "f64-to-f32-rounding": Case(1.1, "f64", "f32", C.FLOAT_ROUNDING),
    "f32-to-i32-truncation": Case(1.5, "f32", "i32", C.FLOAT_TRUNCATION),
    "c64-to-f32-truncation": Case(1 + 2j, "c64", "f32", C.COMPLEX_TRUNCATION),
    "i8-to-bool-nonbinary": Case(2, "i8", "bool", C.BOOL_NON_BINARY),
    "u8-to-bool-nonbinary": Case(2, "u8", "bool", C.BOOL_NON_BINARY),
    "f32-to-bool-nonbinary": Case(-0.5, "f32", "bool", C.BOOL_NON_BINARY),
    "c64-to-bool-nonbinary": Case(2j, "c64", "bool", C.BOOL_NON_BINARY),
    "i64-to-f64-exact": Case(2**53, "i64", "f64", C.SAME_KIND),
    "bool-to-i8": Case(True, "bool", "i8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-u8": Case(True, "bool", "u8", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-f32": Case(True, "bool", "f32", C.SAME_KIND),  # ruff: ignore[FBT003]
    "bool-to-c64": Case(True, "bool", "c64", C.SAME_KIND),  # ruff: ignore[FBT003]
    "i8-to-i16-widening": Case(7, "i8", "i16", C.NEVER),
    "f32-to-f64-nan": Case(nan, "f32", "f64", C.NEVER),
    "f64-to-f32-nan": Case(nan, "f64", "f32", C.NEVER),
})  # fmt: skip
