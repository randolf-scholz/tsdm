r"""Encoders for ensuring bounds on the input data."""

__all__ = ["BoundaryEncoder"]

import math
from dataclasses import KW_ONLY, InitVar, dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from tsdm.backend import Backend, get_backend
from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr

type FloatArray = Any


@pretty_repr
@dataclass(slots=True)
class BoundaryEncoder(FittableEncoder[Any, Any]):
    r"""Clip or mask values outside a given range.

    Args:
        lower_bound: the lower boundary. If not provided, it is determined by the fitting data.
        upper_bound: the upper boundary. If not provided, it is determined by the fitting data.
        lower_included: whether the lower boundary is included in the range.
        upper_included: whether the upper boundary is included in the range.
        mode: Either `'mask'` or `'clip'`, or a pair specifying the lower and upper modes.
            Masking replaces out-of-range values with `NA`; clipping moves them to the boundary.

    Note:
        Fitting is required when either bound is omitted. Missing bounds are
        determined from the minimum and maximum of the fitting data.

    Examples:
        - `BoundaryEncoder()` will mask values outside the range `[data_min, data_max]`
        - `BoundaryEncoder(mode='clip')` will clip values to the range `[data_min, data_max]`
        - `BoundaryEncoder(0, 1)` will mask values outside the range `[0, 1]`
        - `BoundaryEncoder(0, 1, mode='clip')` will clip values to the range `[0, 1]`
        - `BoundaryEncoder(0, 1, mode=('mask', 'clip'))` will mask values below 0 and clip values above 1 to 1.
        - `BoundaryEncoder(0, mode=('mask', 'clip'))` will mask values below 0 and clip values above 1 to `data_max`.
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "lower_bound",
        "upper_bound",
        "lower_included",
        "upper_included",
        "lower_mode",
        "upper_mode",
        "backend",
        "lower_value",
        "upper_value",
    )

    class MODES(StrEnum):
        r"""Type Hint for clipping mode."""

        mask = "mask"
        clip = "clip"

    lower_bound: float | None = UNDEFINED
    upper_bound: float | None = UNDEFINED

    _: KW_ONLY

    lower_included: bool = True
    upper_included: bool = True

    mode: InitVar[MODES | str | tuple[MODES | str, MODES | str]] = "mask"

    # dependent fields
    lower_mode: MODES = field(init=False)
    upper_mode: MODES = field(init=False)
    # fitted fields
    backend: Backend = field(init=False, default=UNDEFINED)
    lower_value: float = field(init=False, default=UNDEFINED)
    upper_value: float = field(init=False, default=UNDEFINED)

    def __post_init__(
        self, mode: MODES | str | tuple[MODES | str, MODES | str]
    ) -> None:
        r"""Initialize the BoundaryEncoder."""
        match mode:
            case (self.MODES() | str()) as value:
                self.lower_mode = self.MODES(value)
                self.upper_mode = self.MODES(value)
            case [
                (self.MODES() | str()) as lower,
                (self.MODES() | str()) as upper,
            ]:
                self.lower_mode = self.MODES(lower)
                self.upper_mode = self.MODES(upper)
            case _:
                raise ValueError(f"Invalid mode: {mode}")

        if self.lower_mode == self.MODES.clip and not self.lower_included:
            raise ValueError(
                f"Incompatible combination: {self.lower_included=} and {self.lower_mode=!s}."
            )
        if self.upper_mode == self.MODES.clip and not self.upper_included:
            raise ValueError(
                f"Incompatible combination: {self.upper_included=} and {self.upper_mode=!s}."
            )

    def validate_params(self) -> None:
        r"""Validate the encoder configuration."""
        super().validate_params()  # check for UNDEFINED

        if (
            self.upper_bound is not None
            and self.lower_bound is not None
            and self.upper_bound <= self.lower_bound
        ):
            raise ValueError("lower_bound must be smaller than upper_bound.")

    def fit(self, data: FloatArray, /) -> None:
        if len(data.shape) != 1:
            raise ValueError(
                f"BoundaryEncoder expected one-dimensional data, got shape {data.shape}."
            )
        # select the backend
        self.backend: Backend = get_backend(data)

        # set lower_bound
        if self.lower_bound is UNDEFINED:
            self.lower_bound = float(self.backend.nanmin(data))
        elif self.lower_bound is None:
            pass
        elif math.isnan(self.lower_bound):
            self.lower_bound = None

        # set upper_bound
        if self.upper_bound is UNDEFINED:
            self.upper_bound = float(self.backend.nanmax(data))
        elif self.upper_bound is None:
            pass
        elif math.isnan(self.upper_bound):
            self.upper_bound = None

        # set lower_value
        if self.lower_bound is None:
            self.lower_value = -math.inf
        elif self.lower_mode is self.MODES.mask:
            self.lower_value = math.nan
        elif self.lower_mode is self.MODES.clip:
            self.lower_value = self.lower_bound
        else:
            raise NotImplementedError

        # set upper_value
        if self.upper_bound is None:
            self.upper_value = math.inf
        elif self.upper_mode is self.MODES.mask:
            self.upper_value = math.nan
        elif self.upper_mode is self.MODES.clip:
            self.upper_value = self.upper_bound
        else:
            raise NotImplementedError

    def lower_satisfied[Arr: FloatArray](self, x: Arr, /) -> Arr:
        r"""Return a boolean mask for the lower boundary (true: value ok)."""
        if self.lower_bound is None:
            return self.backend.true_like(x)
        r = (x >= self.lower_bound) if self.lower_included else (x > self.lower_bound)
        return self.backend.where(self.backend.is_null(x), self.backend.true_like(x), r)

    def upper_satisfied[Arr: FloatArray](self, x: Arr, /) -> Arr:
        r"""Return a boolean mask for the upper boundary (true: value ok)."""
        if self.upper_bound is None:
            return self.backend.true_like(x)
        r = (x <= self.upper_bound) if self.upper_included else (x < self.upper_bound)
        return self.backend.where(self.backend.is_null(x), self.backend.true_like(x), r)

    def encode[Arr: FloatArray](self, data: Arr, /) -> Arr:
        # NOTE: frame.where(cond, other) replaces with other if condition is false!
        data = self.backend.where(self.lower_satisfied(data), data, self.lower_value)
        data = self.backend.where(self.upper_satisfied(data), data, self.upper_value)
        return data

    def decode[Arr: FloatArray](self, data: Arr, /) -> Arr:
        return data
