r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = [
    "drop_nan",
    "drop_null",
    "equals",
    "nanmax",
    "nanmean",
    "nanmin",
    "nanstd",
    "remove_outliers",
]

import builtins
from collections import Counter
from operator import ge, gt, le, lt
from typing import TYPE_CHECKING, Any
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.torch import *  # ruff: ignore[F403]

import array_api_compat.torch as xp
import torch
from torch import Tensor

from .universal import _validate_outlier_bounds, equals

__all__ += xp.__all__


is_nan = torch.isnan
split = torch.tensor_split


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


def remove_outliers(
    x: Tensor,
    /,
    *,
    drop: builtins.bool = True,
    lower_bound: Any | None,
    upper_bound: Any | None,
    lower_inclusive: builtins.bool | None,
    upper_inclusive: builtins.bool | None,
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
            outliers = outliers | compare(x, bound)
    return x[~outliers] if drop else torch.where(outliers, torch.nan, x)


def nanmax(x: Tensor, /) -> Tensor:
    r"""Return a zero-dimensional maximum, ignoring NaNs.

    An all-NaN tensor yields NaN. The result remains on the input device.
    """
    if not x.is_floating_point() or x.is_complex():
        return x.min()

    mask = x.isnan()
    return (
        x.masked_fill(mask, -torch.inf)
        .amax()  # reduce
        .masked_fill(mask.all(), torch.nan)
    )


def nanmin(x: Tensor, /) -> Tensor:
    r"""Return a zero-dimensional minimum, ignoring NaNs."""
    if not x.is_floating_point() or x.is_complex():
        return x.min()

    mask = x.isnan()
    return (
        x.masked_fill(mask, torch.inf)
        .amin()  # reduce
        .masked_fill(mask.all(), torch.nan)
    )


def nanmean(x: Tensor, /) -> Tensor:
    r"""Return a zero-dimensional mean, ignoring NaNs."""
    return torch.nanmean(x)


def nanstd(x: Tensor, /, *, correction: int = 0) -> Tensor:
    r"""Return the zero-dimensional standard deviation, ignoring NaNs."""
    mask = x.isnan()
    count = (~mask).sum()
    mu = torch.nanmean(x)
    r = (x - mu).masked_fill(mask, 0) / torch.sqrt(count - correction)
    return torch.sqrt(r.abs().square().sum())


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
