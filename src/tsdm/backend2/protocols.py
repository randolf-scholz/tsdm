r"""Protocols for common computational APIs supported by all backends."""

__all__ = [
    # Callbacks
    "ArrayEqualityProto",
    "FullLikeProto",
    "LikeCreationProto",
    "ReductionProto",
    # Protocols
    "ArrayAPI_Extension",
    "ArrayNamespace",
    "SeriesNamespace",
    "DataTypes",
    "TemporalDataTypes",
]


from collections.abc import Sequence
from typing import Any, Protocol

type Axis = tuple[int, ...] | int | None


class ArrayEqualityProto[A](Protocol):
    r"""Compare whole arrays with matching nulls and optional matching NaNs.

    With compatible shapes and metadata, the arrays compare equal when every
    pair of corresponding values agrees. The NaN rules also apply to temporal NaTs.

    | Values at one position                     | Result            |
    |--------------------------------------------|-------------------|
    | `null`, `null`                             | `True`            |
    | `null`, any present value, including `NaN` | `False`           |
    | `NaN`, `NaN`                               | `equal_nan`       |
    | `NaN`, any other present value             | `False`           |
    | Two other present values                   | Ordinary equality |
    """

    def __call__(self, x: A, y: A, /, *, equal_nan: bool = False) -> bool: ...


class FullLikeProto[A, DataType = Any, Device = Any, Scalar = Any](Protocol):
    r"""Create an array like the input and fill it with a scalar."""

    def __call__(
        self,
        x: A,
        fill_value: Scalar | None,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> A: ...


class LikeCreationProto[A, DataType = Any, Device = Any](Protocol):
    r"""Create an array like the input with an optional dtype override."""

    def __call__(
        self, x: A, /, *, dtype: DataType | None = None, device: Device | None = None
    ) -> A: ...


class ReductionProto[A, R = Any](Protocol):
    r"""Protocol for reduction functions like `sum`, `mean`, `min`, `max`, etc."""

    def __call__(self, x: A, /, *, axis: Axis = None, keepdims: bool = False) -> R: ...


class DataTypes[DataType](Protocol):
    r"""Native numeric and boolean dtypes."""

    @property
    def bool(self) -> DataType: ...
    @property
    def int8(self) -> DataType: ...
    @property
    def int16(self) -> DataType: ...
    @property
    def int32(self) -> DataType: ...
    @property
    def int64(self) -> DataType: ...
    @property
    def uint8(self) -> DataType: ...
    @property
    def uint16(self) -> DataType: ...
    @property
    def uint32(self) -> DataType: ...
    @property
    def uint64(self) -> DataType: ...
    @property
    def float32(self) -> DataType: ...
    @property
    def float64(self) -> DataType: ...


class TemporalDataTypes[DataType](DataTypes[DataType], Protocol):
    r"""Native dtypes, including durations and timestamps, for tabular data."""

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
    @property
    def timestamp_ms_utc(self) -> DataType: ...
    @property
    def timestamp_us_utc(self) -> DataType: ...
    @property
    def timestamp_ns_utc(self) -> DataType: ...


class ArrayAPI_Extension[
    A,
    R = Any,
    DataType = Any,
    Scalar = Any,
](Protocol):
    r"""Dtypes and kernels supplied directly by the TSDM backends."""

    @property
    def data_types(self) -> DataTypes[DataType]:
        r"""Native numeric and boolean dtypes grouped by name."""

    def is_null(self, x: A, /) -> A:
        r"""Return whether the array is null (but not NaN)."""

    def is_nan(self, x: A, /) -> A:
        r"""Kernel that detects NaNs while excluding stored nulls."""

    def drop_null(self, x: A, /) -> A:
        r"""Remove stored nulls from a one-dimensional array and retain NaNs and NaTs.

        Raises:
            ValueError: If the input is multidimensional or zero-dimensional.
        """

    def drop_nan(self, x: A, /) -> A:
        r"""Remove floating-point and complex NaNs and temporal NaTs.

        The input must be one-dimensional. Stored nulls are retained,
        including missing temporal values represented as nulls by the backend.

        Raises:
            ValueError: If the input is multidimensional or zero-dimensional.
        """

    def remove_outliers(
        self,
        x: A,
        /,
        *,
        drop: bool = True,
        lower_bound: Scalar | None,
        upper_bound: Scalar | None,
        lower_inclusive: bool | None,
        upper_inclusive: bool | None,
    ) -> A:
        r"""Remove values outside scalar bounds on a one-dimensional orderable array.

        A `None` bound leaves that side unbounded. An inclusive bound admits
        values equal to it. With `drop=False`, replace outliers with missing
        values. Existing nulls and NaNs are retained. The bounds must be
        comparable with the input values under the backend's ordering rules.
        Masking uses the backend's native missing-value representation and
        can promote the input dtype.

        Raises:
            ValueError: If the lower bound exceeds the upper bound or a
                supplied bound lacks a boolean inclusivity flag. NumPy and
                PyTorch also raise if the input is not one-dimensional.
        """

    # comparison
    def array_equal(self, x: A, y: A, /, *, equal_nan: bool = False) -> bool:
        r"""Compare whole arrays with matching nulls and optional matching NaNs.

        With compatible shapes and metadata, the arrays compare equal when every
        pair of corresponding values agrees. The NaN rules also apply to temporal NaTs.

        | Values at one position                     | Result            |
        |--------------------------------------------|-------------------|
        | `null`, `null`                             | `True`            |
        | `null`, any present value, including `NaN` | `False`           |
        | `NaN`, `NaN`                               | `equal_nan`       |
        | `NaN`, any other present value             | `False`           |
        | Two other present values                   | Ordinary equality |
        """

    # reductions
    def nanmax(self, x: A, /, *, axis: Axis = None, keepdims: bool = False) -> R: ...
    def nanmean(self, x: A, /, *, axis: Axis = None, keepdims: bool = False) -> R: ...
    def nanmin(self, x: A, /, *, axis: Axis = None, keepdims: bool = False) -> R: ...
    def nanstd(
        self, x: A, /,
        *,
        axis: Axis = None,
        correction: float = 0,
        keepdims: bool = False,
    ) -> R: ...  # fmt: skip


class ArrayNamespace[
    A,
    R = Any,
    DataType = Any,
    Device = Any,
    Scalar = Any,
](ArrayAPI_Extension[A, R, DataType, Scalar], DataTypes[DataType], Protocol):
    r"""Common computational API supported by all backends.

    `Scalar` describes scalar inputs. `R` describes the result of a reduction.
    """

    # creation
    def full_like(
        self,
        x: A,
        fill_value: Scalar | None,
        /,
        *,
        dtype: DataType | None = None,
        device: Device | None = None,
    ) -> A: ...
    def ones_like(
        self, x: A, /, *, dtype: DataType | None = None, device: Device | None = None
    ) -> A: ...
    def zeros_like(
        self, x: A, /, *, dtype: DataType | None = None, device: Device | None = None
    ) -> A: ...

    def astype(
        self, x: A, dtype: DataType, /,
        *,
        copy: bool = True,
        device: Device | None = None,
    ) -> A:  # fmt: skip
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

        References:
            - [Array API `astype`](https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.astype.html)
        """

    def concat(self, arrays: Sequence[A], /, *, axis: int | None = 0) -> A:
        r"""Join a nonempty sequence of arrays along an existing axis.

        Equal input dtypes are preserved. For tabular backends, inputs must be
        compatible with native concatenation and use `axis=0`.

        Raises:
            ValueError: If a tabular backend receives an axis other than zero.

        References:
            - [Array API `concat`](https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.concat.html)
        """

    def split(
        self, x: A, indices: A | list[int], /, *, axis: int | None = 0
    ) -> Sequence[A]:
        r"""Split an array at the given positions along an existing axis.

        Supply the positions as a list of integers or a one-dimensional integer
        array accepted by the backend. Positions in nondecreasing order after
        slice normalization partition the array. Repeated positions give empty
        pieces. The tabular backends support only `axis=0`.

        Raises:
            ValueError: If a tabular backend receives an axis other than zero.

        References:
            - [NumPy `split`](https://numpy.org/doc/stable/reference/generated/numpy.split.html)
            - [PyTorch `tensor_split`](https://docs.pytorch.org/docs/2.15/generated/torch.tensor_split.html)
        """

    # unary
    def abs(self, x: A, /) -> A:
        r"""Return the absolute value of each element in the array."""

    def clip(
        self,
        x: A,
        /,
        min: A | Scalar | None = None,  # ruff: ignore[A002]
        max: A | Scalar | None = None,  # ruff: ignore[A002]
    ) -> A:
        r"""Clamp real-valued elements to optional lower and upper bounds.

        A bound can be a compatible scalar or a broadcastable array of the
        input dtype. A `None` bound leaves that side unbounded. The result
        retains the input dtype and propagates NaNs in any operand. Tabular
        arrays also propagate nulls, giving them precedence over NaNs.
        Supported dtypes follow the backend's native comparisons.

        References:
            - [Array API `clip`](https://data-apis.org/array-api/2025.12/API_specification/generated/array_api.clip.html)
        """

    def where(self, condition: A, x: A | Scalar | None, y: A | Scalar | None, /) -> A:
        r"""Select `x` for true, `y` for false, and null for a null condition."""


class SeriesNamespace[
    A,
    R = Any,
    DataType = Any,
    Device = Any,
    Scalar = Any,
](
    ArrayNamespace[A, R, DataType, Device, Scalar],
    TemporalDataTypes[DataType],
    Protocol,
):
    r"""Computational API for pandas and Polars series and PyArrow arrays.

    Reductions return scalars and require `keepdims=False` with `axis` set to
    `None`, `()`, `0`, or `(0,)`.
    """

    @property
    def data_types(self) -> TemporalDataTypes[DataType]:
        r"""Native tabular dtypes grouped by name."""
