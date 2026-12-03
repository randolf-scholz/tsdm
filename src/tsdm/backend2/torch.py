r"""PyTorch Array API namespace with TSDM extensions."""

__all__ = ["equals", "nanmax", "nanmean", "nanmin", "nanstd"]


from collections import Counter
from typing import TYPE_CHECKING, Any
from warnings import warn as _warn

if TYPE_CHECKING:
    from array_api_compat.torch import *  # ruff: ignore[F403]

import array_api_compat.torch as xp
import torch
from torch import Tensor, get_default_dtype

from .universal import equals

__all__ += xp.__all__


def __getattr__(name: str, /) -> Any:
    return getattr(xp, name)


def __dir__() -> list[str]:
    return __all__


def _valid_values(x: Tensor, /) -> Tensor:
    if x.is_floating_point() or x.is_complex():
        return x[~x.isnan()]
    return x.to(dtype=get_default_dtype())


is_nan = torch.isnan


def is_null(x: Tensor, /) -> Tensor:
    return torch.zeros_like(x, dtype=torch.bool)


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
