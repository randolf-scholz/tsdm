r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = [
    "Scalar",
    "DType",
    "Device",
    "Namespace",
    "array_equal",
    "data_types",
    "drop_nan",
    "drop_null",
    "is_nan",
    "is_null",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "remove_outliers",
    "split",
]

import builtins
from builtins import bool as boolean
from collections import Counter
from collections.abc import Callable
from operator import ge, gt, le, lt
from typing import TYPE_CHECKING, Any, cast
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.torch import *  # ruff: ignore[F403]

import array_api_compat.torch as xp
import torch
from torch import Tensor

from . import _torch_dtypes as data_types
from .protocols import ArrayAPI_Extension, Axis
from .universal import _validate_outlier_bounds

__all__ += xp.__all__

type Scalar = boolean | builtins.int | builtins.float | builtins.complex
type DType = torch.dtype
type Device = torch.device
type Namespace = ArrayAPI_Extension[Tensor, Tensor, DType, Scalar]

is_nan = torch.isnan
split = torch.tensor_split


def __reduce_ex__(_protocol: int, /):  # ruff: ignore[N807]
    r"""Support pickling this module by reference rather than by value."""
    # See: https://docs.python.org/3/library/pickle.html#object.__reduce_ex__
    # See: https://github.com/python/cpython/issues/87259
    # A non-empty fromlist ensures __import__ returns the requested
    # submodule rather than the top-level package.
    # See: https://docs.python.org/3/library/functions.html#__import__
    return __import__, (__name__, None, None, ("",))


def __dir__() -> list[str]:
    return __all__


def __getattr__(name: str, /) -> Any:
    return getattr(xp, name)


def is_null(x: Tensor, /) -> Tensor:
    return torch.zeros_like(x, dtype=torch.bool)


def drop_null(x: Tensor, /) -> Tensor:
    r"""Return a one-dimensional tensor unchanged."""
    if x.ndim != 1:
        raise ValueError("drop_null requires a one-dimensional tensor.")
    return x


def drop_nan(x: Tensor, /) -> Tensor:
    r"""Remove NaNs from a one-dimensional tensor."""
    if x.ndim != 1:
        raise ValueError("drop_nan requires a one-dimensional tensor.")
    return x[~is_nan(x)] if x.is_floating_point() or x.is_complex() else x


def array_equal(x: Tensor, y: Tensor, /, *, equal_nan: boolean = False) -> boolean:
    r"""Compare tensor shapes and values, optionally matching NaNs.

    See the [equality table][tsdm.backend2.protocols.ArrayEqualityProto].
    """
    if x.shape != y.shape:
        return False

    # Preserve Array API dtype promotion for zero-dimensional tensors.
    r = x == y
    if (
        equal_nan
        and (x.dtype.is_floating_point or x.dtype.is_complex)
        and (y.dtype.is_floating_point or y.dtype.is_complex)
    ):
        r = r | (x.isnan() & y.isnan())
    return boolean(r.all())


def remove_outliers(
    x: Tensor,
    /,
    *,
    drop: boolean = True,
    lower_bound: Scalar | Tensor | None,
    upper_bound: Scalar | Tensor | None,
    lower_inclusive: boolean | None,
    upper_inclusive: boolean | None,
) -> Tensor:
    r"""Filter outliers from a one-dimensional tensor or replace them with NaN."""
    if x.ndim != 1:
        raise ValueError("remove_outliers requires a one-dimensional tensor.")
    if lower_bound is None and upper_bound is None:
        return x
    _validate_outlier_bounds(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        lower_inclusive=lower_inclusive,
        upper_inclusive=upper_inclusive,
    )

    outliers = torch.zeros_like(x, dtype=torch.bool)
    for bound, compare in (
        (lower_bound, lt if lower_inclusive else le),
        (upper_bound, gt if upper_inclusive else ge),
    ):
        if bound is not None:
            compare_tensor = cast(
                "Callable[[Tensor, Scalar | Tensor], Tensor]", compare
            )
            outliers = outliers | compare_tensor(x, bound)
    return x[~outliers] if drop else torch.where(outliers, torch.nan, x)


def nanmax(x: Tensor, /, *, axis: Axis = None, keepdims: boolean = False) -> Tensor:
    r"""Return the maximum along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    if dim == ():
        return x
    if not x.is_floating_point():
        return x.amax(dim=dim, keepdim=keepdims)

    mask = x.isnan()
    return (
        x.masked_fill(mask, -torch.inf)
        .amax(dim=dim, keepdim=keepdims)
        .masked_fill(mask.all(dim=dim, keepdim=keepdims), torch.nan)
    )


def nanmin(x: Tensor, /, *, axis: Axis = None, keepdims: boolean = False) -> Tensor:
    r"""Return the minimum along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    if dim == ():
        return x
    if not x.is_floating_point():
        return x.amin(dim=dim, keepdim=keepdims)

    mask = x.isnan()
    return (
        x.masked_fill(mask, torch.inf)
        .amin(dim=dim, keepdim=keepdims)
        .masked_fill(mask.all(dim=dim, keepdim=keepdims), torch.nan)
    )


def nanmean(x: Tensor, /, *, axis: Axis = None, keepdims: boolean = False) -> Tensor:
    r"""Return the mean along the selected axes, ignoring NaNs."""
    if axis == ():
        # PyTorch reduces all dimensions for dim=(). Reduce a singleton instead.
        x, axis, keepdims = x.unsqueeze(-1), -1, False
    return torch.nanmean(x, dim=axis, keepdim=keepdims)


def nanstd(
    x: Tensor,
    /,
    *,
    axis: Axis = None,
    correction: float = 0,
    keepdims: boolean = False,
) -> Tensor:
    r"""Return the standard deviation along the selected axes, ignoring NaNs."""
    dim = axis if axis is not None else tuple(range(x.ndim))
    assert correction >= 0
    if not (x.is_floating_point() or x.is_complex()):
        raise TypeError("Expected a floating-point or complex tensor.")
    if dim == ():
        x, dim, keepdims = x.unsqueeze(-1), -1, False

    mask = x.isnan()
    count = (~mask).sum(dim=dim, keepdim=True)
    dof = count - correction

    mu = nanmean(x, axis=dim, keepdims=True)
    r = (x - mu).masked_fill(mask, 0).abs()
    scaled = r / dof.sqrt()
    result = scaled.square().sum(dim=dim, keepdim=True).sqrt()
    return result if keepdims else result.squeeze(dim)


def _check_for_duplicate() -> None:
    op_count = Counter(__all__)
    duplicates = sorted(name for name, count in op_count.items() if count > 1)
    if duplicates:
        _warn(
            f"Duplicate exports in {__name__}: {', '.join(duplicates)}",
            RuntimeWarning,
            stacklevel=2,
        )


_check_for_duplicate()
