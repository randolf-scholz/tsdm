r"""Encoders for ensuring bounds on the input data."""

__all__ = ["BoundaryEncoder"]

import math
from dataclasses import KW_ONLY, InitVar, dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from tsdm.backend2 import array_namespace
from tsdm.backend2.protocols import ArrayAPI_Extension
from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr


@pretty_repr
@dataclass(slots=True)
class BoundaryEncoder[Arr](FittableEncoder[Arr, Arr]):
    r"""Clip or mask values outside a given range.

    Args:
        lower_bound: the lower boundary. If not provided, it is determined by the fitting data.
        upper_bound: the upper boundary. If not provided, it is determined by the fitting data.
        lower_included: whether the lower boundary is included in the range.
        upper_included: whether the upper boundary is included in the range.
        mode: Either `'mask'` or `'clip'`, or a pair specifying the lower and upper modes.
            Masking replaces out-of-range values with missing values. Clipping moves
            them to the boundary.

    Invariants:
        - Fitting selects the backend for one-dimensional inputs.
        - `lower_bound`, `upper_bound`: Omitted bounds are learned from the
          fitting data, which must contain a nonmissing value. A bound of
          `None` or an explicit NaN leaves that side unbounded.
        - Clipping requires the corresponding boundary to be included.

    Note:
        This encoder is lossy. Existing missing values are preserved, and
        decoding returns the transformed data without restoring outliers.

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
    backend: ArrayAPI_Extension[Arr, Any] = field(init=False, default=UNDEFINED)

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

        upper = self.upper_bound
        lower = self.lower_bound
        if isinstance(upper, float) and math.isnan(upper):
            raise ValueError("upper bound cannot be NaN.")
        if isinstance(lower, float) and math.isnan(lower):
            raise ValueError("lower bound cannot be NaN.")
        if upper is not None and lower is not None and upper <= lower:
            raise ValueError("lower_bound must be smaller than upper_bound.")

    def fit(self, data: Arr, /) -> None:
        # Report the rank error for unsupported multidimensional containers as well.
        self.backend = xp = array_namespace(data)
        if len(shape := xp.shape(data)) != 1:
            raise ValueError(
                f"BoundaryEncoder expected one-dimensional data, got shape {shape}."
            )

        lower_bound = self.lower_bound
        upper_bound = self.upper_bound
        if lower_bound is UNDEFINED:
            lower_bound = xp.nanmin(data)
        elif lower_bound is not None and math.isnan(lower_bound):
            lower_bound = None
        if upper_bound is UNDEFINED:
            upper_bound = xp.nanmax(data)
        elif upper_bound is not None and math.isnan(upper_bound):
            upper_bound = None

        self.lower_bound = lower_bound
        self.upper_bound = upper_bound

    def _mask(
        self,
        data: Arr,
        /,
        *,
        lower_bound: float | None = None,
        upper_bound: float | None = None,
    ) -> Arr:
        return self.backend.remove_outliers(
            data,
            drop=False,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            lower_inclusive=self.lower_included,
            upper_inclusive=self.upper_included,
        )

    def encode(self, data: Arr, /) -> Arr:
        xp = self.backend
        lower, upper = self.lower_bound, self.upper_bound
        match self.lower_mode, self.upper_mode:
            case self.MODES.clip, self.MODES.clip:
                return xp.clip(data, min=lower, max=upper)
            case self.MODES.mask, self.MODES.mask:
                return self._mask(data, lower_bound=lower, upper_bound=upper)
            case self.MODES.mask, self.MODES.clip:
                return xp.clip(self._mask(data, lower_bound=lower), max=upper)
            case self.MODES.clip, self.MODES.mask:
                return xp.clip(self._mask(data, upper_bound=upper), min=lower)

    def decode(self, data: Arr, /) -> Arr:
        return data
