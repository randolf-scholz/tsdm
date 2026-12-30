r"""Protocols for backend computational APIs.

## Protocol Naming

Use the `ArrayAPI_` prefix if and only if a protocol describes a fragment of
the Python Array API standard. `ArrayNamespace` combines Array API fragments
with TSDM extensions.

## Data Types

Each backend exposes a `DataTypes` registry through its `ArrayNamespace`.
[`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] combines Array API
dtype names, Rust-style aliases, and dtype functions.
[`ExtendedDataTypeExports`][tsdm.backend2.abstract.ExtendedDataTypeExports]
adds null, string, binary, and temporal dtypes.

## Broadcasting

Positional broadcasting follows the
[Python Array API standard 2025.12](https://data-apis.org/array-api/2025.12/API_specification/broadcasting.html).

- **pandas** aligns Series by index label, including singletons. The target
  index must contain every source label. Reindexing requires a unique source
  index and fills new labels with nulls when the dtype supports them. Passing
  a shape tuple to `broadcast_to` broadcasts by length and repeats both the
  value and label of a singleton.
- **Polars** broadcasts Series by position, expanding length-one Series to
  the target length and preserving their names.
- **PyArrow** broadcasts arrays by position, expanding length-one arrays
  to the target length.

## Type Promotion Rules

Operations that determine a common dtype for multiple inputs follow the
[Python Array API type promotion rules](https://data-apis.org/array-api/latest/API_specification/type_promotion.html#type-promotion)
where specified. Backends define promotion between dtype families where the
standard leaves it unspecified.
"""

__all__ = [
    # abstract aliases
    "Array",
    # Type Alias Exports
    "BackendTypeAliases",
    # global namespaces
    "ArrayAPI_Namespace",
    "ArrayNamespace",
    # DataType kernels
    "ArrayAPI_DataTypeKernels",
    "DataTypeKernels",
    # Kernel Collections
    "ArrayAPI_Kernels",
    "CheckedArrayKernels",
    "ExtendedArrayKernels",
    # DataType exports
    "DataTypeExports",
    "ExtendedDataTypeExports",
    # DataType registry
    "DataTypeRegistry",
    # DataType collections
    "ArrayAPI_DataTypes",
    "BinaryDataTypes",
    "NullDataTypes",
    "ExtendedDataTypes",
    "NumericalDataTypes",
    "RustAliasDataTypes",
    "StringDataTypes",
    "TemporalDataTypes",
    "UTC_TimestampDataTypes",
]

from collections.abc import Callable, Iterator
from typing import Any, Protocol, TypeForm, overload

lazy from .dtypes import Kind

type Axis = tuple[int, ...] | int | None
type PyScalar = Any  # AnyOf[int, float, bool, str, bytes, datetime, timedelta]
type Array[DataType] = Any


class DataTypeRegistry[DataType](Protocol):
    r"""Registry operations for native dtypes.

    Index by a registered native dtype or a name, including aliases, to resolve
    one dtype. Use `get` to return `None` for an unregistered key. Use `by_kind`
    with a `Kind` flag or kind name to return a `frozenset` of matching dtypes.
    Length, iteration, and membership operate on the distinct native dtypes.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] for named
          dtypes and dtype functions.
        - [`ArrayNamespace`][tsdm.backend2.abstract.ArrayNamespace] for the
          `DataTypes` property that exposes the registry.
    """

    # total number of data types
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[DataType]: ...
    def __reversed__(self) -> Iterator[DataType]: ...
    def __contains__(self, value: object, /) -> bool: ...

    # Look up individual dtypes by name or native dtype.
    def __getitem__(self, key: DataType | str, /) -> DataType: ...

    def get(self, key: DataType | str, /) -> DataType | None: ...

    def canonical_name(self, key: DataType | str, /) -> str:
        r"""Return the first class attribute name of a registered dtype.

        The key can be the native dtype or any registered name for it.
        """

    # look up data type collections by kind
    def by_kind(self, key: Kind | str, /) -> frozenset[DataType]: ...


class NullDataTypes[DataType](Protocol):
    r"""Named dtype for arrays containing only nulls.

    Exposes a dedicated native `null` dtype.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes, including `null` where supported.
    """

    @property
    def null(self) -> DataType: ...


class StringDataTypes[DataType](Protocol):
    r"""Named dtype for Unicode text.

    Exposes the native `string` dtype.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes.
        - [`BinaryDataTypes`][tsdm.backend2.abstract.BinaryDataTypes] for byte sequences.
    """

    @property
    def string(self) -> DataType: ...


class BinaryDataTypes[DataType](Protocol):
    r"""Named dtype for byte sequences.

    Exposes the native `binary` dtype.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes.
        - [`StringDataTypes`][tsdm.backend2.abstract.StringDataTypes] for Unicode text.
    """

    @property
    def binary(self) -> DataType: ...


class ArrayAPI_DataTypes[DataType](Protocol):
    r"""Named boolean and numeric dtypes using Array API spellings.

    TSDM requires `bool`, signed and unsigned 8-, 16-, 32-, and 64-bit integers,
    and 32- and 64-bit real floating-point dtypes. `float16`, `complex32`,
    `complex64`, and `complex128` are `None` where native support is unavailable.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes.
        - [`RustAliasDataTypes`][tsdm.backend2.abstract.RustAliasDataTypes] for
          shorthand names.
        - [Python Array API standard](https://data-apis.org/array-api/latest/API_specification/data_types.html).
        - [Array API proposal to reserve `float16`](https://github.com/data-apis/array-api/issues/998).
    """

    @property
    def bool(self) -> DataType: ...

    @property
    def uint8(self) -> DataType: ...
    @property
    def uint16(self) -> DataType: ...
    @property
    def uint32(self) -> DataType: ...
    @property
    def uint64(self) -> DataType: ...

    @property
    def int8(self) -> DataType: ...
    @property
    def int16(self) -> DataType: ...
    @property
    def int32(self) -> DataType: ...
    @property
    def int64(self) -> DataType: ...

    @property
    def float16(self) -> DataType | None: ...
    @property
    def float32(self) -> DataType: ...
    @property
    def float64(self) -> DataType: ...

    @property
    def complex32(self) -> DataType | None: ...
    @property
    def complex64(self) -> DataType | None: ...
    @property
    def complex128(self) -> DataType | None: ...


class RustAliasDataTypes[DataType](Protocol):
    r"""Named boolean and numeric dtypes using Rust-style spellings.

    The prefixes `i`, `u`, `f`, and `c` denote signed integers, unsigned
    integers, real floating-point numbers, and complex numbers. Each suffix
    gives the dtype's bit width. For example, `i8` aliases `int8` and `c64`
    aliases `complex64`. The boolean dtype keeps the name `bool`. An alias is
    `None` when its corresponding full-name attribute is `None`.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup by registered alias.
        - [`ArrayAPI_DataTypes`][tsdm.backend2.abstract.ArrayAPI_DataTypes] for
          the corresponding full names.
    """

    @property
    def bool(self) -> DataType: ...

    @property
    def u8(self) -> DataType: ...
    @property
    def u16(self) -> DataType: ...
    @property
    def u32(self) -> DataType: ...
    @property
    def u64(self) -> DataType: ...

    @property
    def i8(self) -> DataType: ...
    @property
    def i16(self) -> DataType: ...
    @property
    def i32(self) -> DataType: ...
    @property
    def i64(self) -> DataType: ...

    @property
    def f16(self) -> DataType | None: ...
    @property
    def f32(self) -> DataType: ...
    @property
    def f64(self) -> DataType: ...

    @property
    def c32(self) -> DataType | None: ...
    @property
    def c64(self) -> DataType | None: ...
    @property
    def c128(self) -> DataType | None: ...


class TemporalDataTypes[DataType](Protocol):
    r"""Named dtypes for durations and timezone-naive timestamps.

    Both families provide millisecond (`ms`), microsecond (`us`), and
    nanosecond (`ns`) resolution.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered temporal dtypes.
        - [`UTC_TimestampDataTypes`][tsdm.backend2.abstract.UTC_TimestampDataTypes]
          for UTC timestamps.
    """

    @property
    def duration_ms(self) -> DataType: ...
    @property
    def duration_us(self) -> DataType: ...
    @property
    def duration_ns(self) -> DataType: ...

    @property
    def timestamp_ms(self) -> DataType: ...
    @property
    def timestamp_us(self) -> DataType: ...
    @property
    def timestamp_ns(self) -> DataType: ...


class UTC_TimestampDataTypes[DataType](Protocol):
    r"""Named dtypes for UTC timestamps.

    Exposes millisecond (`ms`), microsecond (`us`), and nanosecond (`ns`)
    timestamp dtypes with a UTC timezone.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered timestamp dtypes.
        - [`TemporalDataTypes`][tsdm.backend2.abstract.TemporalDataTypes] for
          durations and timezone-naive timestamps.
    """

    @property
    def timestamp_ms_utc(self) -> DataType: ...
    @property
    def timestamp_us_utc(self) -> DataType: ...
    @property
    def timestamp_ns_utc(self) -> DataType: ...


class NumericalDataTypes[DataType](
    ArrayAPI_DataTypes[DataType],
    RustAliasDataTypes[DataType],
    Protocol,
):
    r"""Named dtypes for boolean and numeric arrays.

    Combines Array API names with their Rust-style aliases.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes.
        - [`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] for the
          corresponding dtype attributes and functions.
    """


class ExtendedDataTypes[DataType](
    NumericalDataTypes[DataType],
    NullDataTypes[DataType],
    StringDataTypes[DataType],
    BinaryDataTypes[DataType],
    TemporalDataTypes[DataType],
    Protocol,
):
    r"""Named dtypes for numerical, null, string, binary, and temporal arrays.

    Extends the numerical dtypes with a dedicated null dtype, Unicode text,
    byte sequences, durations, and timezone-naive timestamps.

    Type Parameters:
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup of registered dtypes.
        - [`ExtendedDataTypeExports`][tsdm.backend2.abstract.ExtendedDataTypeExports]
          for the corresponding dtype attributes and functions.
        - [`UTC_TimestampDataTypes`][tsdm.backend2.abstract.UTC_TimestampDataTypes]
          for UTC timestamps.
    """


class _GetDType[Array, DataType](Protocol):
    r"""Callable protocol for resolving an array or dtype specification.

    An omitted dtype represented by `None` stays `None`. Other supported
    inputs resolve to a native dtype object.

    Type Parameters:
        Array: The backend's native array type.
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup by registered name or native dtype.
        - [`DataTypeExports.get_dtype`][tsdm.backend2.abstract.DataTypeExports.get_dtype]
          for the public function.
    """

    # FIXME: workaround for pyrefly bug https://github.com/pyrefly-org/pyrefly/issues/5898
    @overload
    def __call__(self, arg: None, /) -> None: ...
    @overload
    def __call__(self, arg: Array | DataType | str, /) -> DataType: ...


class ArrayAPI_DataTypeKernels[Array, DataType](Protocol):
    r"""Dtype classification and promotion kernels from the Python Array API.

    `isdtype` tests whether a dtype matches a kind or dtype object.
    `result_type` determines the common dtype for arrays or dtype objects.

    Type Parameters:
        Array: The backend's native array type.
        DataType: The backend's native dtype object type.

    See Also:
        - [`ArrayAPI_DataTypes`][tsdm.backend2.abstract.ArrayAPI_DataTypes]
          for the named Array API dtypes.
        - [`DataTypeKernels`][tsdm.backend2.abstract.DataTypeKernels] for
          additional TSDM dtype operations.
        - [Array API dtype functions](https://data-apis.org/array-api/latest/API_specification/data_type_functions.html).
    """

    def isdtype(
        self,
        /,
        dtype: DataType | str,
        kind: DataType | (Kind | str) | tuple[DataType | (Kind | str), ...],
    ) -> bool:
        r"""Return whether a dtype matches a dtype object or a named kind.

        A dtype object matches by equality. A tuple matches if any of its
        entries matches. An asterisk marks a TSDM-specific name.

        | Kind               | Examples                             |
        |--------------------|--------------------------------------|
        | `bool`             | `bool`                               |
        | `signed integer`   | `int8`, `int32`, `int64`             |
        | `unsigned integer` | `uint8`, `uint32`, `uint64`          |
        | `real floating`    | `float32`, `float64`                 |
        | `complex floating` | `complex64`, `complex128`            |
        | `null`\*           | `null`                               |
        | `string`\*         | `string`                             |
        | `duration`\*       | `duration("ms")`, `duration("us")`   |
        | `timestamp`\*      | `timestamp("ms")`, `timestamp("us")` |

        A collection matches any of its members.

        | Collection   | Members                              |
        |--------------|--------------------------------------|
        | `integral`   | `signed integer`, `unsigned integer` |
        | `floating`\* | `real floating`, `complex floating`  |
        | `numeric`    | `integral`, `floating`               |
        | `temporal`\* | `duration`, `timestamp`              |

        The `null` kind identifies a dedicated null dtype.

        Args:
            dtype: Registered native dtype or a name in the registry.
            kind: Native dtype, `Kind` flag, kind name, or tuple of these.

        Returns:
            bool: Whether the dtype matches the given kind(s).

        References:
            - [Array API `isdtype`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isdtype.html)
            - [PyArrow data types](https://arrow.apache.org/docs/python/api/datatypes.html)
        """

    def result_type(self, /, *arrays_and_dtypes: Array | DataType) -> DataType:
        r"""Return the common dtype for one or more arrays or dtype objects.

        The [type promotion rules][tsdm.backend2.abstract--type-promotion-rules]
        determine the result. Promotion across dtype families can vary by backend.

        References:
            - [Array API `result_type`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.result_type.html)
        """


class DataTypeKernels[Array, DataType](
    ArrayAPI_DataTypeKernels[Array, DataType],
    Protocol,
):
    r"""Dtype kernels for the common TSDM backend interface.

    Extends Array API classification and promotion with dtype resolution,
    kind lookup, and predicates for whether a dtype can store nulls or NaNs.

    Type Parameters:
        Array: The backend's native array type.
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup and iteration of registered dtypes.
        - [`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] for
          the combined kernels and named dtypes.
    """

    # FIXME: workaround for pyrefly bug https://github.com/pyrefly-org/pyrefly/issues/5898
    @property
    def get_dtype(self) -> _GetDType[Array, DataType]:
        r"""Return the native dtype for an array or dtype specification.

        Returns:
            - None if the input is None.
            - The dtype itself if the input is a dtype object.
            - The array's dtype if the input is an array.
            - For strings, the dtype from `data_types`, falling back to the
                backend's native dtype lookup only if the name is absent.

        Raises:
            TypeError: If the name maps to None in `data_types` or
                if the dtype cannot be resolved by the backend.
        """

    def get_kind(self, arg: Array | DataType | str, /) -> Kind:
        r"""Return the kind of a registered dtype or dtype name."""

    def supports_null(self, dtype: Array | DataType | str, /) -> bool:
        r"""Return whether the dtype can store a null without changing dtype.

        The contract covers native dtypes and names recognized by the backend's
        `DataTypeRegistry`. A null is a missing value recognized by `is_null`,
        distinct from a NaN or NaT recognized by `isnan`.
        """

    def supports_nan(self, dtype: Array | DataType | str, /) -> bool:
        r"""Return whether the dtype can store a NaN recognized by `isnan`.

        The contract covers native dtypes and names recognized by the backend's
        `DataTypeRegistry`. This includes NaT for temporal dtypes that represent
        it separately from stored nulls.
        """


class DataTypeExports[Array, DataType](
    DataTypeKernels[Array, DataType],
    ArrayAPI_DataTypes[DataType],
    RustAliasDataTypes[DataType],
    Protocol,
):
    r"""Common dtype kernels and named dtypes for TSDM backends.

    Combines the kernels in `DataTypeKernels` with Array API dtype names
    and their Rust-style aliases.

    Type Parameters:
        Array: The backend's native array type.
        DataType: The backend's native dtype object type.

    See Also:
        - [`DataTypeKernels`][tsdm.backend2.abstract.DataTypeKernels] for
          the dtype operations.
        - [`NumericalDataTypes`][tsdm.backend2.abstract.NumericalDataTypes]
          for the combined dtype names.
        - [`ExtendedDataTypeExports`][tsdm.backend2.abstract.ExtendedDataTypeExports]
          for additional named dtype families.
    """


class ExtendedDataTypeExports[Array, DataType](
    DataTypeExports[Array, DataType],
    ExtendedDataTypes[DataType],
    Protocol,
):
    r"""Dtype kernels and names for backends with extended dtype support.

    Extends `DataTypeExports` with named dtypes for nulls, strings, byte
    sequences, durations, and timezone-naive timestamps.

    Type Parameters:
        Array: The backend's native array type.
        DataType: The backend's native dtype object type.

    Invariants:
        Every supported dtype can store nulls and satisfies
        `result_type(dtype, null) == dtype`.

    See Also:
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup and iteration of registered dtypes.
        - [`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] for the
          common dtype kernels and names.
        - [`ExtendedDataTypes`][tsdm.backend2.abstract.ExtendedDataTypes] for
          the named dtype families.
        - [`UTC_TimestampDataTypes`][tsdm.backend2.abstract.UTC_TimestampDataTypes]
          for UTC timestamps as a separate capability.
    """


class ArrayAPI_Kernels[
    Array,
    Scalar = Any,
    DataType = Any,
    Device = Any,
](ArrayAPI_DataTypeKernels[Array, DataType], Protocol):
    r"""Array kernels for the Python Array API interface.

    Backends can reuse Array API implementations or supply kernels for their
    native arrays. Individual methods document backend-specific behavior,
    including null handling and restrictions on axes and devices.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: The backend's native scalar type.
        DataType: The backend's native dtype object type.
        Device: The backend's device specifier type.

    See Also:
        - [`ArrayAPI_Namespace`][tsdm.backend2.abstract.ArrayAPI_Namespace] for
          the combined Array API kernels and dtype exports.
        - [`ExtendedArrayKernels`][tsdm.backend2.abstract.ExtendedArrayKernels]
          for the full backend kernel interface.
    """

    # FIXME: workaround for pyrefly bug https://github.com/pyrefly-org/pyrefly/issues/5898
    @property
    def abs(self) -> Callable[[Array], Array]:
        r"""Kernel that returns the absolute value of each element in the array."""

    def astype(
        self,
        x: Array,
        dtype: DataType,
        /,
        *,
        copy: bool = True,
        device: Device | None = None,
    ) -> Array:
        r"""Cast an array to the requested dtype while retaining its shape.

        Args:
            x: Input array.
            dtype: Target dtype. Supported conversions follow the backend's rules.
            copy: Return a new array by default. NumPy and PyTorch can reuse
                `x` with `copy=False` when the dtype and device already match.
            device: Output device, inferred from `x` by default.

        Raises:
            NotImplementedError: If pandas, Polars, or PyArrow receives
                `copy=False` or a device other than `None`.

        See Also:
            - [`safe_cast`][tsdm.backend2.abstract.CheckedArrayKernels.safe_cast]

        References:
            - [Array API `astype`][array_api.astype]
        """

    def asarray(
        self,
        obj: Any,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
        copy: bool | None = None,
    ) -> Array:
        r"""Convert an array-like object to a native array, inferring its dtype by default.

        Tabular backends represent scalars as length-one arrays and use their
        native dtype inference. They require `device=None` and support
        `copy=None` or `copy=True`.

        References:
            - [Array API `asarray`][array_api.asarray]
        """

    def broadcast_arrays(self, *arrays: Array) -> tuple[Array, ...]:
        r"""Broadcast arrays and return them in input order.

        Convert scalars with `asarray` before broadcasting.

        Args:
            *arrays: Input arrays to broadcast together.

        Returns:
            tuple[A, ...]: The broadcast form of each input.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        Invariants:
            - All outputs have the same shape.
            - Each output has the dtype of its corresponding input.
            - All pandas outputs share an index.

        Raises:
            ValueError: If tabular lengths are incompatible or pandas cannot
                align the indexes.
            TypeError: If alignment requires nulls that an input dtype cannot represent.

        References:
            - [Array API `broadcast_arrays`][array_api.broadcast_arrays]
        """

    def broadcast_to(self, x: Array, /, shape: tuple[int, ...]) -> Array:
        r"""Broadcast an array to the requested shape.

        Tabular backends accept one-dimensional shape tuples. Only empty arrays
        and singletons broadcast to length zero.

        Args:
            x: Input array.
            shape: Target shape as a tuple of axis lengths.
                pandas also accepts a target index.

        Returns:
            A: The broadcast array.

        Invariants:
            - The output has the requested shape.
            - The output has the same dtype as the input.
            - When the target is an index, the output uses that index.

        Raises:
            ValueError: If a tabular input cannot broadcast to the target shape
                or align to the target index.
            TypeError: If alignment requires nulls that the input dtype cannot represent.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        References:
            - [Array API `broadcast_to`][array_api.broadcast_to]
        """

    def full_like(
        self,
        x: Array,
        /,
        fill_value: Scalar,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> Array:
        r"""Create an array with the shape of `x`, filled with `fill_value`.

        References:
            - [Array API `full_like`][array_api.full_like]
        """

    def ones_like(
        self,
        x: Array,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> Array: ...
    def zeros_like(
        self,
        x: Array,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> Array: ...

    def concat(
        self, arrays: list[Array] | tuple[Array, ...], /, *, axis: int | None = 0
    ) -> Array:
        r"""Join a nonempty sequence of arrays along an existing axis.

        Args:
            arrays: Input arrays.
            axis: Joining axis. Defaults to zero.

        Returns:
            Concatenated array. If the inputs have different dtypes, the
            [type promotion rules][tsdm.backend2.abstract--type-promotion-rules] apply.
            If all inputs share a dtype, the result must keep that dtype.

        Raises:
            ValueError: If a tabular backend receives an axis other than zero.

        References:
            - [Array API `concat`][array_api.concat]
        """

    def clip(
        self,
        x: Array,
        /,
        min: Array | float | None = None,  # ruff: ignore[A002]
        max: Array | float | None = None,  # ruff: ignore[A002]
    ) -> Array:
        r"""Clamp real-valued elements to optional lower and upper bounds.

        A bound can be a compatible scalar or a broadcastable array of the
        input dtype.

        An em dash marks a side left unbounded by `None` or a null bound.
        *Other* includes positive and negative infinity.

        | xᵢ      | minᵢ    | maxᵢ    | `clip`                     |
        |---------|---------|---------|----------------------------
        | null    | any     | any     | null                       |
        | NaN     | any     | any     | NaN                        |
        | regular | null    | null    | `xᵢ`                       |
        | regular | NaN     | any     | NaN                        |
        | regular | any     | NaN     | NaN                        |
        | regular | regular | null    | `max(xᵢ, minᵢ)`            |
        | regular | null    | regular | `min(xᵢ, maxᵢ)`            |
        | regular | regular | regular | `min(max(xᵢ, minᵢ), maxᵢ)` |

        As in the Array API, behavior is unspecified if two present bounds
        satisfy `minᵢ > maxᵢ`.

        Args:
            x: Input array, must be of orderable dtype (e.g. real-valued or temporal).
            min: lower bound, ignored if null. Must be broadcastable to `x`.
            max: upper bound, ignored if null. Must be broadcastable to `x`.

        Returns:
            A: The clamped values with the same dtype as `x`.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        References:
            - [Array API `clip`][array_api.clip]
        """

    def maximum(
        self,
        x1: Array | Scalar,
        x2: Array | Scalar,
        /,
        *,
        skip_nulls: bool = False,
        skip_nans: bool = False,
    ) -> Array:
        r"""Return the element-wise maximum of two broadcastable real-valued operands.

        At least one operand must be an array. Backend-specific
        [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        Regular values are non-null, non-NaN values, including positive and
        negative infinity.

        | x       | y       | default     | `skip_nulls` | `skip_nans` | both        |
        |---------|---------|-------------|--------------|-------------|-------------|
        | null    | null    | null        | null         | null        | null        |
        | null    | NaN     | null        | NaN          | null        | NaN         |
        | null    | regular | null        | `y`          | null        | `y`         |
        | NaN     | NaN     | NaN         | NaN          | NaN         | NaN         |
        | NaN     | regular | NaN         | NaN          | `y`         | `y`         |
        | regular | regular | `max(x, y)` | `max(x, y)`  | `max(x, y)` | `max(x, y)` |

        Args:
            x1: First real-valued array or scalar.
            x2: Second real-valued array or scalar, broadcastable with `x1`.
            skip_nulls: If true, use the other value when exactly one value
                is null. Defaults to false, which propagates nulls.
            skip_nans: If true, use the regular value when paired with a NaN.
                Defaults to false, which propagates NaNs in pairs without nulls.

        Returns:
            The element-wise maxima with the broadcast shape and a dtype
            determined by the [type promotion rules][tsdm.backend2.abstract--type-promotion-rules].

        Invariants:
            These laws apply at each broadcast position for every fixed
            combination of the flags. Here `max` follows the table above,
            and equality matches nulls with nulls and NaNs with NaNs.

            - symmetry: `max(x, y) = max(y, x)`
            - associativity: `max(max(x, y), z) = max(x, max(y, z))`
            - idempotence: `max(x, x) = x`

        References:
            - [Array API `maximum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.maximum.html#maximum)
        """

    def minimum(
        self,
        x1: Array | Scalar,
        x2: Array | Scalar,
        /,
        *,
        skip_nulls: bool = False,
        skip_nans: bool = False,
    ) -> Array:
        r"""Return the element-wise minimum of two broadcastable real-valued operands.

        At least one operand must be an array. Backend-specific
        [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        Regular values are non-null, non-NaN values, including positive and
        negative infinity.

        | x       | y       | default     | `skip_nulls` | `skip_nans` | both        |
        |---------|---------|-------------|--------------|-------------|-------------|
        | null    | null    | null        | null         | null        | null        |
        | null    | NaN     | null        | NaN          | null        | NaN         |
        | null    | regular | null        | `y`          | null        | `y`         |
        | NaN     | NaN     | NaN         | NaN          | NaN         | NaN         |
        | NaN     | regular | NaN         | NaN          | `y`         | `y`         |
        | regular | regular | `min(x, y)` | `min(x, y)`  | `min(x, y)` | `min(x, y)` |

        Args:
            x1: First real-valued array or scalar.
            x2: Second real-valued array or scalar, broadcastable with `x1`.
            skip_nulls: If true, use the other value when exactly one value
                is null. Defaults to false, which propagates nulls.
            skip_nans: If true, use the regular value when paired with a NaN.
                Defaults to false, which propagates NaNs in pairs without nulls.

        Returns:
            The element-wise minima with the broadcast shape and a dtype
            determined by the [type promotion rules][tsdm.backend2.abstract--type-promotion-rules].

        Invariants:
            These laws apply at each broadcast position for every fixed
            combination of the flags. Here `min` follows the table above,
            and equality matches nulls with nulls and NaNs with NaNs.

            - symmetry: `min(x, y) = min(y, x)`
            - associativity: `min(min(x, y), z) = min(x, min(y, z))`
            - idempotence: `min(x, x) = x`

        References:
            - [Array API `minimum`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.minimum.html#minimum)
        """

    def equal(
        self,
        x1: Array | Scalar,
        x2: Array | Scalar,
        /,
        *,
        equal_nan: bool = False,
    ) -> Array:
        r"""Test two broadcastable operands for element-wise equality.

        At least one operand must be an array. Backend-specific
        [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        A pair with a null operand returns null, even if both are null.

        | xᵢ      | yᵢ      | `equal`                       |
        |---------|---------|-------------------------------|
        | null    | any     | null                          |
        | any     | null    | null                          |
        | NaN     | NaN     | `equal_nan`                   |
        | NaN     | regular | False                         |
        | regular | NaN     | False                         |
        | regular | regular | `xᵢ == yᵢ`                    |
        | a + b⋅𝑖 | c + d⋅𝑖 | `equal(a, c) and equal(b, d)` |

        Args:
            x1: First array or scalar.
            x2: Second array or scalar, broadcastable with `x1`.
            equal_nan: Whether matching NaNs compare equal.

        Returns:
            A boolean array with the broadcast shape.

        See Also:
            - [`array_equal`][tsdm.backend2.abstract.CheckedArrayKernels.array_equal]
              for comparing whole arrays, where matching nulls compare equal.
            - [`isclose`][tsdm.backend2.abstract.CheckedArrayKernels.isclose]
              for comparison up to a tolerance.

        References:
            - [Array API `equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.equal.html)
        """

    def not_equal(
        self,
        x1: Array | Scalar,
        x2: Array | Scalar,
        /,
        *,
        equal_nan: bool = False,
    ) -> Array:
        r"""Test two broadcastable operands for element-wise inequality.

        At least one operand must be an array. Backend-specific
        [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        A pair with a null operand returns null, even if both are null.

        | xᵢ      | yᵢ      | `not_equal`                          |
        |---------|---------|--------------------------------------|
        | null    | any     | null                                 |
        | any     | null    | null                                 |
        | NaN     | NaN     | `not equal_nan`                      |
        | NaN     | regular | True                                 |
        | regular | NaN     | True                                 |
        | regular | regular | `xᵢ != yᵢ`                           |
        | a + b⋅𝑖 | c + d⋅𝑖 | `not_equal(a, c) or not_equal(b, d)` |

        Args:
            x1: First array or scalar.
            x2: Second array or scalar, broadcastable with `x1`.
            equal_nan: Whether matching NaNs compare equal.

        Returns:
            A boolean array with the broadcast shape.

        Invariants:
            - complement: for the same `equal_nan`, `not_equal(x, y)` is the
              negation of `equal(x, y)` at every non-null position, and both
              are null at the same positions.

        See Also:
            - [`equal`][tsdm.backend2.abstract.ArrayAPI_Kernels.equal]

        References:
            - [Array API `not_equal`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.not_equal.html)
        """

    # A read-only callable also accepts NumPy's ufunc.
    @property
    def isfinite(self) -> Callable[[Array], Array]:
        r"""Return a boolean array indicating which numeric elements are finite.

        NaNs and positive and negative infinities return `False`. Complex
        values return `True` only if both components are finite. Stored nulls
        propagate to the result.

        Must accept arrays of any shape and numeric dtype.

        | xᵢ        | isfinite                    |
        |-----------|-----------------------------|
        | null      | null                        |
        | NaN / NaT | False                       |
        | ±Inf      | False                       |
        | a + b⋅𝑖   | isfinite(a) and isfinite(b) |
        | finite    | True                        |

        References:
            - [Array API `isfinite`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isfinite.html)
        """

    # A read-only callable also accepts NumPy's ufunc.
    @property
    def isinf(self) -> Callable[[Array], Array]:
        r"""Return a boolean array indicating which numeric elements are infinite.

        Must accept arrays of any shape and numeric dtype.

        A complex element is infinite if either component is positive or
        negative infinity, even if the other component is NaN. Stored nulls
        propagate to the result.

        | xᵢ        | isinf                |
        |-----------|----------------------|
        | null      | null                 |
        | NaN / NaT | False                |
        | ±Inf      | True                 |
        | a + b⋅𝑖   | isinf(a) or isinf(b) |
        | finite    | False                |

        References:
            - [Array API `isinf`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isinf.html)
        """

    # A read-only callable also accepts NumPy's ufunc.
    @property
    def isnan(self) -> Callable[[Array], Array]:
        r"""Return a boolean array indicating which numeric elements are `NaN` or `NaT`.

        Must accept arrays of any shape and numeric dtype.

        Complex values return `True` if either real or imaginary part is `NaN`.
        Stored nulls propagate to the result.

        | xᵢ        | isnan                |
        |-----------|----------------------|
        | null      | null                 |
        | NaN / NaT | True                 |
        | ±Inf      | False                |
        | a + b⋅𝑖   | isnan(a) or isnan(b) |
        | finite    | False                |

        References:
            - [Array API `isnan`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.isnan.html)
        """

    # A read-only callable also accepts NumPy's ufunc.
    @property
    def sign(self) -> Callable[[Array], Array]:
        r"""Return the elementwise sign of a numeric array, preserving its shape.

        | xᵢ                                | `sign(xᵢ)`               |
        |-----------------------------------|--------------------------|
        | null                              | null                     |
        | Real NaN                          | NaN                      |
        | Real `-0` or `+0`                  | `0`                      |
        | Negative real, including `-∞`      | `-1`                     |
        | Positive real, including `+∞`      | `+1`                     |
        | Complex with either component NaN | `NaN + NaN⋅𝑖`           |
        | Complex with both components `±0` | `0 + 0j`                 |
        | Other complex                     | $xᵢ / \lvert xᵢ \rvert$ |

        Complex quotients follow the Array API special cases for division.

        Invariants:
            - The result has the same dtype as the input.
            - Scale invariance in exact arithmetic: `sign(s * x) = sign(x)` for `s > 0`.

        References:
            - [Array API `sign`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.sign.html)
            - [Array API `divide`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.divide.html)
        """

    def where(self, cond: Array, yes: Array | Scalar, no: Array | Scalar, /) -> Array:
        r"""Select values from two branches using a boolean condition.

        | condᵢ | yesᵢ | noᵢ | `where` |
        |-------|------|-----|---------|
        | null  | any  | any | null    |
        | False | any  | any | `noᵢ`   |
        | True  | any  | any | `yesᵢ`  |

        Args:
            cond: Boolean array that selects the branch at each position.
            yes: Scalar or array selected where `condition` is true.
                 Must be broadcastable to `cond`.
            no: Scalar or array selected where `condition` is false.
                 Must be broadcastable to `cond`.

        Returns:
            A: The selected values, with null at positions where `condition` is null.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        See Also:
            - [`masked_replace`][tsdm.backend2.abstract.ExtendedArrayKernels.masked_replace]
              for replacement that preserves the input dtype and keeps the original
              value where the mask is null.
        """

    # reductions
    def all(
        self,
        x: Array,
        /,
        *,
        axis: Axis = None,
        keepdims: bool = False,
        skip_nulls: bool = False,
    ) -> Array | Scalar:
        r"""Test whether all elements are true along the given axes.

        Numeric elements are tested as `x != zeros_like(x)`. Hence NaNs and
        infinities are true, negative zero is false, and complex values are
        true if either component is nonzero. Nulls remain null.

        By default, nulls follow Kleene logic: the result is null exactly when
        the nulls could change the outcome. The table lists truth values.

        | x                       | default | `skip_nulls` |
        |-------------------------|---------|--------------|
        | any False               | False   | False        |
        | True and null, no False | null    | True         |
        | only null               | null    | True         |
        | only True               | True    | True         |
        | empty                   | True    | True         |

        Args:
            x: Input array of boolean or numeric dtype.
            axis: Axis or axes to reduce. Defaults to reducing over all axes.
            keepdims: Whether to keep the reduced axes with length one.
            skip_nulls: If true, ignore nulls. Defaults to false, which uses
                Kleene logic.

        Returns:
            The boolean result. Reducing over zero elements yields `True`.

        References:
            - [Array API `all`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.all.html)
        """

    def any(
        self,
        x: Array,
        /,
        *,
        axis: Axis = None,
        keepdims: bool = False,
        skip_nulls: bool = False,
    ) -> Array | Scalar:
        r"""Test whether any element is true along the given axes.

        Numeric elements are tested as `x != zeros_like(x)`. Hence NaNs and
        infinities are true, negative zero is false, and complex values are
        true if either component is nonzero. Nulls remain null.

        By default, nulls follow Kleene logic: the result is null exactly when
        the nulls could change the outcome. The table lists truth values.

        | x                       | default | `skip_nulls` |
        |-------------------------|---------|--------------|
        | any True                | True    | True         |
        | False and null, no True | null    | False        |
        | only null               | null    | False        |
        | only False              | False   | False        |
        | empty                   | False   | False        |

        Args:
            x: Input array of boolean or numeric dtype.
            axis: Axis or axes to reduce. Defaults to reducing over all axes.
            keepdims: Whether to keep the reduced axes with length one.
            skip_nulls: If true, ignore nulls. Defaults to false, which uses
                Kleene logic.

        Returns:
            The boolean result. Reducing over zero elements yields `False`.

        References:
            - [Array API `any`](https://data-apis.org/array-api/latest/API_specification/generated/array_api.any.html)
        """


class _AsArrayLike[Array, Scalar](Protocol):  # ruff: ignore[PYI046]
    r"""Experimental callback for converting a scalar to a broadcastable array.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: Scalar inputs accepted by the backend, including Python scalars.
    """

    def __call__(self, reference: Array, scalar: Scalar, /) -> Array:
        r"""Convert a scalar for use alongside a reference array.

        Roughly equivalent to:

        ```python
        device = device_of(reference)  # None if the backend has no device argument.
        if is_native_scalar(scalar):
            s = asarray(scalar, dtype=scalar_dtype(scalar), device=device)
        else:
            try:
                return safe_asarray(scalar, dtype=get_dtype(reference), device=device)
            except UnsafeCastError:
                # infer the dtype.
                s = asarray(scalar, device=device)

        return astype(s, result_type(s, reference), device=device)
        ```

        Args:
            reference: Array providing the dtype, placement, and broadcast target.
            scalar: Value to prepare as an array operand.

        Returns:
            A new array containing the converted scalar, with a shape and
            metadata suitable for broadcasting to `reference`.

        Invariants:
            - The result can broadcast to `reference` under the backend's
              [broadcasting rules][tsdm.backend2.abstract--broadcasting].
              Every broadcast position receives the converted scalar,
              including when alignment uses index labels.
            - The result shares the reference's device where applicable.
            - The reference dtype promotes to the result dtype.
              `result_type(reference, result) == get_dtype(result)`.

        See Also:
            - [`safe_asarray`][tsdm.backend2.abstract.CheckedArrayKernels.safe_asarray]
            - [`result_type`][tsdm.backend2.abstract.ArrayAPI_DataTypeKernels.result_type]
        """


class CheckedArrayKernels[Array, Scalar, DataType, Device](Protocol):
    r"""Array kernels for checked construction, casting, and comparison.

    Defines the value-preservation checks for construction and casting, and
    how comparisons handle differing dtypes and missing values.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: The backend's native scalar type.
        DataType: The backend's native dtype object type.
        Device: The backend's device specifier type.

    See Also:
        - [`ArrayAPI_Kernels`][tsdm.backend2.abstract.ArrayAPI_Kernels] for
          the Array API kernels.
        - [`ExtendedArrayKernels`][tsdm.backend2.abstract.ExtendedArrayKernels]
          for the full backend kernel interface.
    """

    def array_equal(self, x: Array, y: Array, /, *, equal_nan: bool = False) -> bool:
        r"""Compare whole arrays for identical values, without broadcasting.

        Arrays compare equal when their shapes and corresponding values match.
        For pandas Series, the indexes must also match. Series names are ignored.

        Equality depends on the values represented by the operands, even when
        their dtypes have no lossless common dtype. Signed and unsigned integers
        compare equal when they represent the same integer. An integer and a
        float compare equal when the float represents that exact integer. A real
        and a complex value compare equal when their real parts match exactly
        and the imaginary component is zero.

        | xᵢ ∖ yᵢ | null  | NaN         | regular    |
        |---------|-------|-------------|------------|
        | null    | True  | False       | False      |
        | NaN     | False | `equal_nan` | False      |
        | regular | False | False       | `xᵢ == yᵢ` |

        Args:
            x: The first array.
            y: The second array.
            equal_nan (default=False): Whether to consider NaNs equal.

        Returns:
            bool: Whether the arrays are equal.

        Invariants:
            Use the same `equal_nan` setting in every comparison below.

            - symmetry: `array_equal(x, y) = array_equal(y, x)`
            - transitivity: `array_equal(x, y) and array_equal(y, z) ⇒ array_equal(x, z)`
            - reflexivity: `array_equal(x, x) = True` when `equal_nan=True` or
              `x` contains no NaNs or NaTs.

        References:
            - [`pandas.Series.equals`](https://pandas.pydata.org/docs/reference/api/pandas.Series.equals.html)
            - [`polars.Series.equals`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.equals.html)
            - [`pyarrow.Array.equals`](https://arrow.apache.org/docs/python/generated/pyarrow.Array.html#pyarrow.Array.equals)
            - [`numpy.array_equal`](https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html)
            - [`torch.equal`](https://docs.pytorch.org/docs/stable/generated/torch.equal.html)
        """

    def array_allclose(
        self,
        x: Array,
        y: Array,
        /,
        *,
        rtol: float,
        atol: float,
        equal_nan: bool = False,
    ) -> bool:
        r"""Compare whole arrays up to a tolerance, without broadcasting.

        For finite arrays of the same shape, the result is true when

        $$ |xᵢ - yᵢ| ≤ \max(\mathrm{atol}, \mathrm{rtol} |yᵢ|) \quad \text{for all } i $$

        **This differs from NumPy and PyTorch**, whose `allclose` uses the sum
        $\mathrm{atol} + \mathrm{rtol} |yᵢ|$ and broadcasts its operands.
        For complex values, $|⋅|$ is the modulus.

        Arrays of different shapes compare false. For pandas Series, the indexes
        must also match. Series names are ignored. Empty arrays of the same shape
        compare close.

        Closeness depends on the values represented by the operands, even when
        their dtypes have no lossless common dtype.

        | xᵢ ∖ yᵢ | null  | NaN         | regular           |
        |---------|-------|-------------|-------------------|
        | null    | True  | False       | False             |
        | NaN     | False | `equal_nan` | False             |
        | regular | False | False       | `isclose(xᵢ, yᵢ)` |

        Args:
            x: Values to compare.
            y: Reference values that scale the relative tolerance.
            rtol: Nonnegative relative tolerance.
            atol: Nonnegative absolute tolerance.
            equal_nan: Whether matching NaNs compare close.

        Returns:
            bool: Whether the arrays are close. Returns `False` if the shapes
                or pandas indexes differ.

        Invariants:
            - `array_allclose(x, y, rtol=0, atol=0, equal_nan=e)` equals
              `array_equal(x, y, equal_nan=e)` for numeric dtypes.
            - `array_equal(x, y, equal_nan=e)` implies
              `array_allclose(x, y, rtol=r, atol=a, equal_nan=e)` for numeric dtypes.

        Note: Implementation
            `safe_asarray` relies on this kernel to validate conversions.
            To avoid a circular dependency, implementations must not use kernels
            that convert scalars, such as `isclose` and `allclose`.

        See Also:
            - [`array_equal`][tsdm.backend2.abstract.CheckedArrayKernels.array_equal]
              for exact comparison.
            - [`allclose`][tsdm.backend2.abstract.CheckedArrayKernels.allclose]
              for comparison with broadcasting and scalar operands.
            - [`isclose`][tsdm.backend2.abstract.CheckedArrayKernels.isclose]
              for the elementwise closeness criterion.
        """

    def isclose(
        self,
        x: Array | Scalar,
        y: Array | Scalar,
        /,
        *,
        rtol: float,
        atol: float,
        equal_nan: bool = False,
    ) -> Array:
        r"""Compare numeric values to a reference using the larger tolerance.

        Broadcast the arrays using the backend's broadcasting rules. For
        each finite pair, the result is true when

        $$ |x - y| ≤ \max(\mathrm{atol}, \mathrm{rtol} |y|) $$

        For complex values, $|⋅|$ is the modulus. A complex value is finite
        when both of its components are finite.

        A pair with a null operand returns null. Pairs with a non-finite operand
        compare like `equal`: same-sign infinities compare close, and matching
        NaNs compare close when `equal_nan=True`. For complex values, `equal`
        compares the components separately.

        | xᵢ         | yᵢ         | `isclose`                              |
        |------------|------------|----------------------------------------|
        | null       | any        | null                                   |
        | any        | null       | null                                   |
        | finite     | finite     | `abs(xᵢ-yᵢ) ≤ max(atol, rtol⋅abs(yᵢ))` |
        | non-finite | non-null   | `equal(xᵢ, yᵢ, equal_nan=equal_nan)`   |
        | non-null   | non-finite | `equal(xᵢ, yᵢ, equal_nan=equal_nan)`   |

        Args:
            x: Values to compare.
            y: Reference values that scale the relative tolerance.
            rtol: Nonnegative relative tolerance.
            atol: Nonnegative absolute tolerance.
            equal_nan: Whether matching NaNs compare close.

        Returns:
            A: A boolean array with the broadcast shape.

        Invariants:
            These laws apply elementwise in exact arithmetic to finite values
            and finite tolerances. In the formulas, `a = atol`, `r = rtol`,
            and `equal_nan` is held fixed.

            - monotonicity: if `a ≤ A` and `r ≤ R`, then
              `isclose(x, y, a, r) ⇒ isclose(x, y, A, R)`
            - scale equivariance: for finite nonzero real or complex `s`,
              `isclose(x, y, a, r) ⟺ isclose(s*x, s*y, abs(s)*a, r)`
            - relaxed transitivity: `isclose(x, y, a, r) and isclose(y, z, a, r)`
              implies `isclose(x, z, (2+r)*a, (2+r)*r)`
            - relaxed symmetry: for `0 ≤ r < 1`,
              `isclose(x, y, a, r) ⇒ isclose(y, x, a, r/(1-r))`

        Note: Difference to NumPy
            `numpy.isclose` uses the sum `atol + rtol * |y|` as its tolerance.
            The maximum models the round-to-nearest error bound when casting
            to a lower-precision floating-point format. The absolute bound
            applies near zero, and the relative bound applies at larger
            magnitudes, with the original higher-precision value as `y`.

            For finite inputs, a match here passes `numpy.isclose` at the
            same tolerances. A `numpy.isclose` match passes here with both
            `atol` and `rtol` doubled.

        See Also:
            - [`allclose`][tsdm.backend2.abstract.CheckedArrayKernels.allclose]
            - [`safe_asarray`][tsdm.backend2.abstract.CheckedArrayKernels.safe_asarray]
              for the rounding bounds and tolerances used in checked conversions.

        References:
            - [`numpy.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html)
            - [`torch.isclose`](https://docs.pytorch.org/docs/stable/generated/torch.isclose.html)
            - [`polars.Series.is_close`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.is_close.html)
        """

    def allclose(
        self,
        x: Array | Scalar,
        y: Array | Scalar,
        /,
        *,
        rtol: float,
        atol: float,
        equal_nan: bool = False,
    ) -> bool:
        r"""Return whether every pair of values compares close after broadcasting.

        Two nulls compare close. Two NaNs compare close when `equal_nan=True`.
        A pair with exactly one null or exactly one NaN compares false.
        For other pairs, uses `isclose` with the same tolerances.
        An empty comparison returns `True`.

        | xᵢ ∖ yᵢ | null  | NaN         | regular           |
        |---------|-------|-------------|-------------------|
        | null    | True  | False       | False             |
        | NaN     | False | `equal_nan` | False             |
        | regular | False | False       | `isclose(xᵢ, yᵢ)` |

        Note: Difference to NumPy
            `numpy.allclose` checks `|x-y| ≤ atol + rtol * |y|`, rather than `|x-y| ≤ max(atol, rtol * |y|)`.
            For finite inputs, a match here passes `numpy.isclose` at the same tolerances.
            A numpy.isclose` match passes here with both `atol` and `rtol` doubled.

        See Also:
            - [`isclose`][tsdm.backend2.abstract.CheckedArrayKernels.isclose]
            - [`array_allclose`][tsdm.backend2.abstract.CheckedArrayKernels.array_allclose]
              for comparison without broadcasting.
            - [`safe_asarray`][tsdm.backend2.abstract.CheckedArrayKernels.safe_asarray]

        References:
            - [`numpy.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html)
            - [`torch.allclose`](https://docs.pytorch.org/docs/stable/generated/torch.allclose.html)
        """

    def safe_asarray(
        self,
        obj: Any,
        /,
        *,
        dtype: DataType,
        device: Device | None = None,
        copy: bool | None = None,
    ) -> Array:
        r"""Construct an array of the requested dtype with checked conversion.

        Check the original values before any lossy dtype inference.
        On success, array inputs retain their shape.

        The casting conventions are:

        - Conversions involving an exact dtype must preserve values exactly.
        - Conversions between inexact dtypes permit floating-point rounding
          according to the following rules.

        | Conversion behavior              | Accepted | Example (f32 → f16) |
        |----------------------------------|----------|---------------------|
        | rounding within tolerance        | Yes      | 1 + 2⁻¹² → 1        |
        | gradual underflow to subnormal   | Yes      | 3⋅2⁻²⁵ → 2⁻²³       |
        | rounding to largest finite value | Yes      | 65519 → 65504       |
        | change of NaN payload or sign    | Yes      | −NaN → +NaN         |
        | rounding beyond tolerance        | No       | 1 → 1 + 2⁻¹⁰        |
        | underflow to zero                | No       | 2⁻²⁵ → 0            |
        | zero becoming nonzero            | No       | 0 → 2⁻²⁴            |
        | change of zero sign              | No       | −0 → +0             |
        | overflow to infinity             | No       | 65520 → +Inf        |
        | saturating overflow              | No       | 65520 → 65504       |
        | change of infinity sign          | No       | +Inf → −Inf         |
        | loss of infinity                 | No       | +Inf → 65504        |
        | change in NaN positions          | No       | NaN → 0             |
        | change in null positions         | No       | null → NaN          |

        For a target binary floating-point format with $m$ stored fraction
        bits, define:

        - $t = 2^{e_{\min}}$: smallest positive normal (`finfo(dtype).tiny`).
        - $ε = 2⁻ᵐ$: gap above $1$ (`finfo(dtype).eps`).
        - $u = ε/2$: unit roundoff.
        - $δ = tu$: underflow-to-zero threshold.
        - $Ω = (4-ε)/t$: overflow threshold (standard IEEE 754 binary formats).

        For regular real floating-point operands, the acceptance criterion is:

        ```text
        x → x̂ accepted  <=>  isclose(x̂, x, atol=δ, rtol=u)
                             and ((x == 0) == (x̂ == 0))
                             and signbit(x) == signbit(x̂)
                             and (x == 0 or δ < abs(x) < Ω or isinf(x))
        ```

        For complex operands, this criterion is checked componentwise, on the real
        and imaginary parts separately, rather than via the modulus.

        ## Derivation of the maximum-based `isclose` criterion

        In the normal range, rounding to nearest without overflow satisfies
        the sharp relative error bound

        $$ \frac{|x̂ - x|}{|x|} ≤ \frac{u}{1+u} < u $$

        The bound is attained at $x = 1 + u$, provided the source format
        can represent this midpoint.

        With gradual underflow, the subnormal spacing is $tε$.
        Under round-to-nearest, ties-to-even, nonzero magnitudes at or
        below $δ$ round to zero, while magnitudes at or above $Ω$ round
        to infinity.

        Combining the normal and subnormal rounding bounds yields

        $$\begin{aligned}
            |x̂ - x| &≤ u|x| && \text{for } t ≤ |x| < Ω \\
            |x̂ - x| &≤ ut   && \text{for } |x| ≤ t
        \end{aligned}$$

        Equivalently,

        $$ |x̂ - x| ≤ \max(δ, u|x|) $$

        This is precisely the maximum-based `isclose` criterion with $x$
        as the reference, `rtol=u`, and `atol=δ`. It bounds the rounding
        error but does not guarantee correct rounding.

        | target (m,e) | rtol (u) | atol (δ) | overflow (Ω) |
        |--------------|----------|----------|--------------|
        | f16 (10, 5)  | 2⁻¹¹     | 2⁻²⁵     | 2¹⁶ − 2⁴     |
        | f32 (23, 8)  | 2⁻²⁴     | 2⁻¹⁵⁰    | 2¹²⁸ − 2¹⁰³  |
        | f64 (52, 11) | 2⁻⁵³     | 2⁻¹⁰⁷⁵   | 2¹⁰²⁴ − 2⁹⁷⁰ |

        Invariants:
            - Preserve `isnull`, `isnan`, `isinf`, `isfinite` and `sign`.
            - Floating-point conversions also preserve `signbit` (`-0.0 -> -0.0`).
            - Complex conversions apply the floating-point criterion componentwise.
              Added or discarded imaginary components must be exactly zero.
            - Conversions involving exact dtypes preserve values exactly:
              `array_equal(result, original, equal_nan=True)`.
            - Comparisons, tolerances, and thresholds are evaluated
              without loss of precision.

        Args:
            obj: The object to convert (e.g. array-like or scalar).
            dtype: The target data type.
            device: The target device.
            copy: Whether to force a copy of the data.

        Returns:
            The new array.

        Raises:
            UnsafeCastError(ValueError): If a conversion violates these invariants.
            NotImplementedError: If the backend lacks support for the requested
                conversion or the checks it requires.

        See Also:
            - [`array_allclose`][tsdm.backend2.abstract.CheckedArrayKernels.array_allclose]

        References:
            - On Relative Errors of Floating-Point Operations <br>
              Jeannerod, Claude-Pierre and Rump, Siegfried M. <br>
              Mathematics of Computation 2017 <br>
              <https://www.ams.org/mcom/2018-87-310/S0025-5718-2017-03234-8/>
        """

    def safe_cast(
        self,
        x: Array,
        dtype: DataType,
        /,
        *,
        copy: bool = True,
        device: Device | None = None,
    ) -> Array:
        r"""Cast an array to a dtype and check that its values are preserved.

        Narrowing is allowed when every value is exactly representable in
        the target dtype. The backend determines support for `copy` and
        `device`.

        Invariants:
            - The casted array has the requested dtype and the same shape as `x`.
            - `array_equal(x, casted, equal_nan=True)` is true.
            - `array_equal(x, roundtripped, equal_nan=True)` is true,
              where `roundtripped` is the casted array converted back to the
              dtype of `x`.

        Raises:
            NotImplementedError:
                If the backend cannot perform the requested cast or does not
                support comparing the casted array with the original.
            UnsafeCastError(ValueError):
                If a cast rejects the given values or either comparison detects
                a change in values.

        See Also:
            - [`astype`][tsdm.backend2.abstract.ArrayAPI_Kernels.astype]

        References:
            - [Array API `astype`][array_api.astype]
            - [`numpy.astype`](https://numpy.org/doc/stable/reference/generated/numpy.astype.html)
            - [`torch.Tensor.to`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html)
            - [`pandas.Series.astype`](https://pandas.pydata.org/docs/reference/api/pandas.Series.astype.html)
            - [`polars.Series.cast`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.cast.html)
            - [`pyarrow.Array.cast`](https://arrow.apache.org/docs/python/generated/pyarrow.Array.html#pyarrow.Array.cast)
        """


class ExtendedArrayKernels[Array, Scalar, DataType, Device](
    ArrayAPI_Kernels[Array, Scalar, DataType, Device],
    CheckedArrayKernels[Array, Scalar, DataType, Device],
    DataTypeKernels[Array, DataType],
    Protocol,
):
    r"""Array kernels for the full TSDM computation interface.

    Combines Array API and checked kernels with missing-value operations,
    reductions, interval predicates, and array conversion and manipulation.
    Tabular backends reduce to scalars and require `keepdims=False` with
    `axis` set to `None`, `()`, `0`, or `(0,)`.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: The backend's native scalar type.
        DataType: The backend's native dtype object type.
        Device: The backend's device specifier type.

    See Also:
        - [`ArrayAPI_Kernels`][tsdm.backend2.abstract.ArrayAPI_Kernels] for
          the Array API kernels.
        - [`CheckedArrayKernels`][tsdm.backend2.abstract.CheckedArrayKernels]
          for checked construction, casting, and comparison.
        - [`ArrayNamespace`][tsdm.backend2.abstract.ArrayNamespace] for the
          backend namespace that exposes these kernels.
    """

    def masked_replace(
        self, x: Array, mask: Array, replacement: Array | Scalar, /
    ) -> Array:
        r"""Replace elements selected by a boolean mask.

        Args:
            x: Input array.
            mask: Boolean mask broadcastable to `x`.
            replacement: Scalar, null, or array broadcastable to `x`.

        Returns:
            A: The updated values with the same shape and dtype as `x`.

        At each true mask position, use the corresponding broadcast replacement
        value. A replacement that cannot be represented in the dtype of `x`
        raises an error. A null replacement requires a dtype that supports nulls.

        | maskᵢ | xᵢ  | replacementᵢ | `masked_replace` |
        |-------|-----|--------------|------------------|
        | null  | any | any          | `xᵢ`             |
        | False | any | any          | `xᵢ`             |
        | True  | any | any          | `replacementᵢ`   |

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.

        See Also:
            - [`where`][tsdm.backend2.abstract.ArrayAPI_Kernels.where] for branch
              selection that returns null where the condition is null and may
              promote the branch dtypes.

        References:
            - [Polars `Series.set`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.set.html)
            - [PyArrow `compute.replace_with_mask`](https://arrow.apache.org/docs/python/generated/pyarrow.compute.replace_with_mask.html)
            - [PyTorch `Tensor.masked_fill`](https://docs.pytorch.org/docs/main/generated/torch.Tensor.masked_fill.html)
        """

    def is_null(self, x: Array, /) -> Array:
        r"""Return where the array is null (but not NaN)."""

    def drop_null(self, x: Array, /) -> Array:
        r"""Remove stored nulls from a one-dimensional array and retain NaNs and NaTs.

        Raises:
            ValueError: If the input is multidimensional or zero-dimensional.
        """

    def drop_nan(self, x: Array, /) -> Array:
        r"""Remove floating-point and complex NaNs and temporal NaTs.

        The input must be one-dimensional. Stored nulls are retained,
        including missing temporal values represented as nulls by the backend.

        Raises:
            ValueError: If the input is multidimensional or zero-dimensional.
        """

    # reductions
    def nanmax(
        self, x: Array, /, *, axis: Axis = None, keepdims: bool = False
    ) -> Array | Scalar: ...
    def nanmean(
        self, x: Array, /, *, axis: Axis = None, keepdims: bool = False
    ) -> Array | Scalar: ...
    def nanmin(
        self, x: Array, /, *, axis: Axis = None, keepdims: bool = False
    ) -> Array | Scalar: ...
    def nanstd(
        self,
        x: Array,
        /,
        *,
        axis: Axis = None,
        correction: float = 0,
        keepdims: bool = False,
    ) -> Array | Scalar: ...

    def item(self, x: Array, /) -> PyScalar:
        r"""Return the array's sole element as a Python scalar.

        Accept arrays of any rank with exactly one element.
        PyArrow converts its scalar with `as_py()`.

        Raises:
            ValueError: If the array does not contain exactly one element.
        """

    def to_list(self, x: Array, /) -> PyScalar | list[PyScalar] | list[list[Any]]:
        r"""Return a python scalar for shape `()` or a possibly nested list of values.

        Functionally, these expressions give the same result as `xp.to_list(x)`:

        | Rank | Equivalent expression                            |
        |------|--------------------------------------------------|
        | 0    | `x.item()`                                       |
        | 1    | `[xp.item(x[i : i + 1]) for i in range(len(x))]` |
        | 2    | `[[value.item() for value in row] for row in x]` |

        The rank-1 expression applies to every backend. `pandas`, `polars`,
        and `pyarrow` arrays are one-dimensional. For `numpy` and `torch`,
        higher ranks repeat the same nesting pattern.

        Scalar and missing values follow the backend's native conversion,
        which can return backend-specific scalars such as pandas timestamps.

        References:
            - [`numpy.ndarray.tolist`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.tolist.html)
            - [`torch.Tensor.tolist`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.tolist.html)
            - [`pandas.Series.to_list`](https://pandas.pydata.org/docs/reference/api/pandas.Series.to_list.html)
            - [`polars.Series.to_list`](https://docs.pola.rs/api/python/stable/reference/series/api/polars.Series.to_list.html)
            - [`pyarrow.Array.to_pylist`](https://arrow.apache.org/docs/python/generated/pyarrow.Array.html#pyarrow.Array.to_pylist)
        """

    def shape(self, x: Array, /) -> tuple[int, ...]:
        r"""Return the length of each dimension as a tuple.

        A zero-dimensional array has shape `()`.

        References:
            - [NumPy `shape`](https://numpy.org/devdocs/reference/generated/numpy.shape.html)
        """

    def split(
        self, x: Array, indices: Array | list[int], /, *, axis: int = 0
    ) -> tuple[Array, ...]:
        r"""Split an array at the given positions along an existing axis.

        Positions in nondecreasing order after slice normalization partition
        the array. Repeated positions give empty pieces.

        Args:
            x: Input array.
            indices: Positions to split at, supplied as a list of integers or
                a one-dimensional integer array accepted by the backend.
            axis: Axis to split along. Tabular backends support only `0`.

        Returns:
            tuple[A, ...]: The pieces in split order.

        Raises:
            ValueError: If a tabular backend receives an axis other than zero.

        References:
            - [`numpy.split`](https://numpy.org/doc/stable/reference/generated/numpy.split.html)
            - [`torch.tensor_split`](https://docs.pytorch.org/docs/2.15/generated/torch.tensor_split.html)
        """

    def between(
        self,
        x: Array,
        /,
        min: Array | Scalar | None = None,  # ruff: ignore[A002]
        max: Array | Scalar | None = None,  # ruff: ignore[A002]
        *,
        above: Array | Scalar | None = None,
        below: Array | Scalar | None = None,
    ) -> Array:
        r"""Return a boolean mask of present values inside the interval.

        The table uses inclusive `min` and `max` bounds. The analogous cases
        for `above` and `below` use strict bounds. A bound can be a compatible
        scalar or a broadcastable array.

        An em dash marks a side left unbounded by `None` or a null bound.
        *Other* includes positive and negative infinity. NaN also covers NaT
        where supported.

        | xᵢ      | minᵢ    | maxᵢ    | `between`          |
        |---------|---------|---------|--------------------|
        | null    | any     | any     | null               |
        | NaN     | any     | any     | False              |
        | regular | null    | null    | True               |
        | regular | NaN     | any     | False              |
        | regular | any     | NaN     | False              |
        | regular | null    | regular | `xᵢ ≤ maxᵢ`        |
        | regular | regular | null    | `xᵢ ≥ minᵢ`        |
        | regular | regular | regular | `minᵢ ≤ xᵢ ≤ maxᵢ` |

        Args:
            x: Input array to compare with the bounds.
            min: Optional inclusive lower bound. Must be broadcastable to `x`.
            max: Optional inclusive upper bound. Must be broadcastable to `x`.
            above: Optional strict lower bound. Must be broadcastable to `x`.
            below: Optional strict upper bound. Must be broadcastable to `x`.

        Returns:
            A: Boolean array marking present values inside the interval.

        Invariants:
            At each non-null input position, `(between ^ outside) == ~has_nan`.
            `has_nan` is the elementwise mask for NaN in `x` or any active
            bound. At such a position, both predicates are `False` when
            `has_nan` is true.

        Raises:
            ValueError: If both a strict and an inclusive bound are supplied
                on the same side.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.
        """

    def outside(
        self,
        x: Array,
        /,
        min: Array | Scalar | None = None,  # ruff: ignore[A002]
        max: Array | Scalar | None = None,  # ruff: ignore[A002]
        *,
        above: Array | Scalar | None = None,
        below: Array | Scalar | None = None,
    ) -> Array:
        r"""Return a boolean mask of present values outside the interval.

        Bounds and table notation follow
        [`between`][tsdm.backend2.abstract.ExtendedArrayKernels.between].

        | xᵢ      | minᵢ    | maxᵢ    | `outside`                |
        |---------|---------|---------|--------------------------|
        | null    | any     | any     | null[^2]                 |
        | NaN     | any     | any     | False                    |
        | regular | null    | null    | False                    |
        | regular | NaN     | any     | False                    |
        | regular | any     | NaN     | False                    |
        | regular | null    | regular | `xᵢ > maxᵢ`              |
        | regular | regular | null    | `xᵢ < minᵢ`              |
        | regular | regular | regular | `xᵢ < minᵢ or xᵢ > maxᵢ` |

        Args:
            x: Input array to compare with the bounds.
            min: Optional inclusive lower bound. Must be broadcastable to `x`.
            max: Optional inclusive upper bound. Must be broadcastable to `x`.
            above: Optional strict lower bound. Must be broadcastable to `x`.
            below: Optional strict upper bound. Must be broadcastable to `x`.

        Returns:
            A: Boolean array marking present values outside the interval.

        Invariants:
            At each non-null input position, `(between ^ outside) == ~has_nan`.
            `has_nan` is the elementwise mask for NaN in `x` or any active
            bound. At such a position, both predicates are `False` when
            `has_nan` is true.

        Note:
            Backend-specific [broadcasting rules][tsdm.backend2.abstract--broadcasting] apply.
        """


class BackendTypeAliases[
    ArrayT,
    ScalarT,
    DataTypeT,
    DeviceT,
    RegistryT: DataTypeRegistry,
    NamespaceT: ArrayNamespace,
](Protocol):
    r"""Type exports that describe a backend namespace.

    Each export is a `TypeForm` representing a type assignable to the
    corresponding type parameter. Exports can be type aliases or classes,
    including protocol classes.

    Type Parameters:
        ArrayT: The backend's native array type.
        ScalarT: The backend's native scalar type.
        DataTypeT: The backend's native dtype object type.
        DeviceT: The backend's device specifier type.
        RegistryT: The type of the backend's dtype registry.
        NamespaceT: The type of the backend's full namespace.

    Attributes:
        ArrayType: The backend's array type.
        ScalarType: The backend's scalar type.
        DataType: The type of native dtype objects.
        DeviceType: The type of device specifiers.
        RegistryType: The interface exposed as `DataTypes`.
        NamespaceType: The backend's full interface.
        SupportedDataTypes: The backend's supported data types.

    See Also:
        - [`ArrayNamespace`][tsdm.backend2.abstract.ArrayNamespace] for the
          namespace that exposes these types through `aliases`.
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for the
          interface required of `RegistryT`.
    """

    @property
    def ArrayType(self) -> TypeForm[ArrayT]: ...  # ruff: ignore[N802]
    @property
    def ScalarType(self) -> TypeForm[ScalarT]: ...  # ruff: ignore[N802]
    @property
    def DataType(self) -> TypeForm[DataTypeT]: ...  # ruff: ignore[N802]
    @property
    def DeviceType(self) -> TypeForm[DeviceT]: ...  # ruff: ignore[N802]
    @property
    def RegistryType(self) -> TypeForm[RegistryT]: ...  # ruff: ignore[N802]
    @property
    def NamespaceType(self) -> TypeForm[NamespaceT]: ...  # ruff: ignore[N802]

    @property
    def SupportedDataTypes(self) -> TypeForm[NumericalDataTypes[DataTypeT]]: ...  # ruff: ignore[N802]


class ArrayAPI_Namespace[Array, Scalar, DataType, Device](
    ArrayAPI_Kernels[Array, Scalar, DataType, Device],
    ArrayAPI_DataTypeKernels[Array, DataType],
    ArrayAPI_DataTypes[DataType],  # minimal supported data types.
    Protocol,
):
    r"""Array namespace for the Python Array API interface.

    Combines Array API kernels with named dtypes and dtype functions.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: The backend's native scalar type.
        DataType: The backend's native dtype object type.
        Device: The backend's device specifier type.

    See Also:
        - [`ArrayAPI_Kernels`][tsdm.backend2.abstract.ArrayAPI_Kernels] for
          array computation.
        - [`ArrayAPI_DataTypeExports`][tsdm.backend2.abstract.ArrayAPI_DataTypeExports]
          for the named dtypes and dtype functions.
        - [`ArrayNamespace`][tsdm.backend2.abstract.ArrayNamespace] for the
          full TSDM backend interface.
    """


class ArrayNamespace[
    Array,
    Scalar = Any,
    DataType = Any,
    Device = Any,
    Registry: DataTypeRegistry = DataTypeRegistry[DataType],
](
    ExtendedArrayKernels[Array, Scalar, DataType, Device],
    DataTypeKernels[Array, DataType],
    NumericalDataTypes[DataType],  # minimal supported data types.
    Protocol,
):
    r"""Array namespace for the full TSDM backend interface.

    Combines the extended kernels and common dtype exports with the backend's
    type aliases and dtype registry. `DataTypes` exposes the registry, and
    `aliases.DataTypeNamespace` describes its type.

    Type Parameters:
        Array: The backend's native array type.
        Scalar: The backend's native scalar type.
        DataType: The backend's native dtype object type.
        Device: The backend's device specifier type.
        Registry: The type of the registry exposed as `DataTypes`.

    See Also:
        - [`ArrayAPI_Namespace`][tsdm.backend2.abstract.ArrayAPI_Namespace] for
          the Array API portion of the interface.
        - [`ExtendedArrayKernels`][tsdm.backend2.abstract.ExtendedArrayKernels]
          for the computation interface.
        - [`DataTypeExports`][tsdm.backend2.abstract.DataTypeExports] for
          the dtype attributes and functions.
        - [`DataTypeRegistry`][tsdm.backend2.abstract.DataTypeRegistry] for
          lookup and iteration of registered dtypes.
        - [`BackendTypeAliases`][tsdm.backend2.abstract.BackendTypeAliases]
          for the exports exposed as `aliases`.
    """

    @property
    def aliases(
        self,
    ) -> BackendTypeAliases[
        Array,
        Scalar,
        DataType,
        Device,
        Registry,
        ArrayNamespace[Array, Scalar, DataType, Device, Registry],
    ]: ...

    @property
    def DataTypes(self) -> Registry:  # ruff: ignore[N802]
        r"""The backend's native dtype namespace."""
