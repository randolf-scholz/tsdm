r"""Periodic encoding for numeric Series."""

__all__ = ["CyclicEncoder"]

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from math import ceil, exp, isfinite, log, pi, tau
from numbers import Rational
from sys import float_info
from typing import ClassVar, SupportsFloat, overload

import numpy as np
from numpy.typing import NDArray
from pandas import DataFrame, Series
from pandas.api.types import is_integer_dtype

from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr


def _cycle_fraction(x: Series, period: float | Fraction, /) -> NDArray[np.float64]:
    if not isinstance(period, Fraction) or not is_integer_dtype(x.dtype):
        length = float(period)
        return (x.to_numpy(dtype=np.float64, na_value=np.nan) % length) / length

    # For ρ = p/q, (t mod ρ)/ρ = (tq mod p)/p. Reduce before multiplying.
    p = period.numerator
    q = period.denominator % p
    if max(p, (p - 1) * q) > np.iinfo(np.int64).max:
        x = x.astype(object)
    else:
        x = x.astype("UInt64" if x.dtype.kind == "u" else "Int64")
    turns = (((x % p) * q) % p) / p
    return turns.to_numpy(dtype=np.float64, na_value=np.nan)


def _assert_frequency(arg: float) -> None:
    if not isfinite(arg) or arg <= 0:
        raise ValueError("frequency must be finite and positive.")


def _assert_num(num: int, /) -> None:
    if isinstance(num, bool) or not isinstance(num, int):
        raise TypeError("num must be an integer.")
    if num < 1:
        raise ValueError("num must be positive.")


@pretty_repr
@dataclass(slots=True, init=False)
class CyclicEncoder(FittableEncoder[Series, DataFrame]):
    r"""Encode a numeric Series with cosine and sine features.

    $$ yᵢ(t) = (\cos(2πfᵢ(t \bmod ρᵢ)), \sin(2πfᵢ(t \bmod ρᵢ))), \qquad ρᵢ = 1/fᵢ $$

    Columns are ordered by increasing frequency, with `<name>_cos_<i>` before
    `<name>_sin_<i>` for each pair, starting at one. Decoding uses the first
    pair to recover a position within its period. A constant-only basis
    decodes to zero. A lone cosine on the integer domain decodes to zero or one.

    Args:
        frequencies: Strictly increasing positive frequencies in hertz (cycles
            per input unit). Accepts rational values such as `Fraction`.
        periods: Strictly increasing positive periods in input units. Accepts
            rational values such as `Fraction`. Mutually exclusive with
            `frequencies`. Supply exactly one of the two sequences.
        include_constant: Prepend the zero-frequency cosine `<name>_cos_0`.
            An empty sequence is valid when this is enabled.
        integer_domain: Treat inputs as integer positions. A frequency with
            $2fᵢ ∈ ℤ$ has a redundant sine on this grid. Such a frequency is
            allowed only at the end of the frequency sequence and contributes
            just its cosine.

    Note:
        `from_cardinality(k)` yields exactly $k$ columns for the integer grid
        $0, …, k-1$. The constant, cosine, and sine columns form the real
        Fourier basis on that grid, so a linear model can learn arbitrary
        category effects. For even $k$, the highest frequency contributes a
        cosine column. All components use unit amplitude.

    Examples:
        Fit arbitrary effects for the seven weekdays using a linear model with
        the intercept supplied as a feature. The same features repeat every week.

        ```pycon
        >>> import numpy as np
        >>> from pandas import Series
        >>> from pandas.testing import assert_series_equal
        >>> from tsdm.encoders.pandas import CyclicEncoder
        >>> weekday = Series(range(7), name="weekday")
        >>> encoder = CyclicEncoder.from_cardinality(7)
        >>> encoder.fit(weekday)
        >>> features = encoder.encode(weekday)
        >>> features.shape
        (7, 7)
        >>> features["weekday_cos_0"].unique().tolist()
        [1.0]
        >>> design = features.to_numpy()
        >>> effects = [3, 5, 2, 8, 4, 10, 1]
        >>> weights, *_ = np.linalg.lstsq(design, effects, rcond=None)
        >>> np.testing.assert_allclose(design @ weights, effects)
        >>> np.testing.assert_array_equal(encoder.encode(weekday + 7 * 10**16), features)
        >>> assert_series_equal(encoder.decode(features), weekday)

        ```

        An even cardinality contributes just a cosine at the highest frequency.

        ```pycon
        >>> grid = Series(range(4), name="grid")
        >>> encoder = CyclicEncoder.from_cardinality(4)
        >>> encoder.fit(grid)
        >>> features = encoder.encode(grid)
        >>> features.columns.tolist()
        ['grid_cos_0', 'grid_cos_1', 'grid_sin_1', 'grid_cos_2']
        >>> assert_series_equal(encoder.decode(features), grid)

        ```

        Specify periods directly in input units.

        ```pycon
        >>> x = Series([0, 2, 5], name="x")
        >>> encoder = CyclicEncoder(periods=[4, 8])
        >>> encoder.fit(x)
        >>> features = encoder.encode(x)
        >>> features.columns.tolist()
        ['x_cos_1', 'x_sin_1', 'x_cos_2', 'x_sin_2']
        >>> assert_series_equal(encoder.decode(features), x)

        ```

    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "frequencies",
        "periods",
        "include_constant",
        "integer_domain",
        "drop_last",
        "original_dtype",
        "original_name",
        "rounding",
    )

    frequencies: tuple[float | Fraction, ...]
    r"""Positive frequencies in ascending order."""
    periods: tuple[float | Fraction, ...]
    r"""Periods corresponding to the frequencies, in descending order."""
    include_constant: bool
    integer_domain: bool
    drop_last: bool = field(init=False)
    r"""Whether the highest frequency contributes only a cosine."""

    # fitted fields
    original_dtype: object = field(init=False)
    original_name: str | None = field(init=False)
    rounding: bool = field(init=False)

    def __init__(
        self,
        frequencies: Sequence[SupportsFloat] | None = None,
        *,
        periods: Sequence[SupportsFloat] | None = None,
        include_constant: bool = False,
        integer_domain: bool = False,
    ) -> None:
        if (frequencies is None) == (periods is None):
            raise ValueError("specify exactly one of frequencies and periods.")
        values = periods if periods is not None else frequencies
        assert values is not None
        name = "periods" if periods is not None else "frequencies"
        ordered = tuple(
            Fraction(int(value.numerator), int(value.denominator))
            if isinstance(value, Rational)
            else float(value)
            for value in values
        )
        if not ordered and not include_constant:
            raise ValueError("at least one frequency or a constant term is required.")
        if any(not 0 < value <= float_info.max for value in ordered):
            raise ValueError(f"{name} must be finite and positive.")
        if any(low >= high for low, high in pairwise(ordered)):
            raise ValueError(f"{name} must be strictly increasing.")
        reciprocals = tuple(1 / value for value in ordered)
        if any(not 0 < value <= float_info.max for value in reciprocals):
            raise ValueError("frequencies and periods must have finite reciprocals.")

        if periods is None:
            self.frequencies = ordered
            descending_periods = reciprocals
        else:
            self.frequencies = reciprocals[::-1]
            descending_periods = ordered[::-1]
        self.periods = tuple(
            Fraction(p) if isinstance(p, float) and p.is_integer() else p
            for p in descending_periods
        )
        self.include_constant = include_constant
        self.integer_domain = integer_domain
        redundant_sines = (
            [f % 1 in (0, 0.5) for f in self.frequencies] if integer_domain else []
        )
        if any(redundant_sines[:-1]):
            raise ValueError(
                "only the last frequency may satisfy 2f ∈ ℤ on an integer domain."
            )
        self.drop_last = bool(redundant_sines and redundant_sines[-1])

        self.original_dtype = UNDEFINED
        self.original_name = UNDEFINED
        self.rounding = UNDEFINED

    @classmethod
    def from_cardinality(cls, k: int, /) -> CyclicEncoder:
        r"""Construct the unnormalized real Fourier basis of $ℤₖ$.

        | Domain | Cosine frequencies    | Sine frequencies |
        |--------|-----------------------|------------------|
        | ℤ₃     | 0, 1/3                | 1/3              |
        | ℤ₄     | 0, 1/4, 1/2           | 1/4              |
        | ℤ₅     | 0, 1/5, 2/5           | 1/5, 2/5         |
        | ℤ₆     | 0, 1/6, 2/6, 3/6      | 1/6, 2/6         |
        | ℤ₇     | 0, 1/7, 2/7, 3/7      | 1/7, 2/7, 3/7    |
        | ℤ₈     | 0, 1/8, 2/8, 3/8, 4/8 | 1/8, 2/8, 3/8    |
        """
        _assert_num(k)
        return CyclicEncoder(
            frequencies=[Fraction(i, k) for i in range(1, k // 2 + 1)],
            include_constant=True,
            integer_domain=True,
        )

    @classmethod
    @overload
    def from_linear_spacing(
        cls, start: float, *, num: int, stop: float
    ) -> CyclicEncoder: ...
    @classmethod
    @overload
    def from_linear_spacing(
        cls, start: float, *, num: int, step: float | None = None
    ) -> CyclicEncoder: ...
    @classmethod
    def from_linear_spacing(
        cls,
        start: float,
        *,
        num: int,
        stop: float | None = None,
        step: float | None = None,
    ) -> CyclicEncoder:
        r"""Construct pairs at linearly spaced frequencies in hertz.

        $$ fᵢ = f₀ + iΔf = f₀(1 + iγ), \qquad i = 0, …, n-1 $$

        Args:
            start: The starting frequency $f₀$.
            num: The number of frequencies to generate.
            stop: The ending frequency $fₙ₋₁$. Then, $∆f = (fₙ₋₁-f₀)/(n-1)$.
                Mutually exclusive with `step`.
            step: The step size between frequencies. Then, $fₙ₋₁ = f₀ + (n-1)∆f$.
                Defaults to `start` if neither stop nor step is provided.
                This is equivalent to harmonic frequencies.

        With `num=1`, the sole frequency is `start`. Zero contributes only a
        cosine column.
        """
        _assert_num(num)
        match stop, step:
            case None, delta:
                delta = start if delta is None else delta
                stop = start + (num - 1) * delta
            case _, None:
                delta = (stop - start) / (num - 1) if num > 1 else 0.0
            case _:
                raise ValueError("stop and step are mutually exclusive.")

        # Include the exact endpoint before sorting.
        frequencies = [start, *(start + i * delta for i in range(1, num - 1)), stop]
        frequencies = sorted(frequencies[:num])
        if frequencies[0] == 0:
            return cls(frequencies[1:], include_constant=True)
        return CyclicEncoder(frequencies=frequencies)

    @classmethod
    @overload
    def from_geometric_spacing(
        cls, start: float, *, num: int, stop: float
    ) -> CyclicEncoder: ...
    @classmethod
    @overload
    def from_geometric_spacing(
        cls, start: float, *, num: int, ratio: float = 2.0
    ) -> CyclicEncoder: ...
    @classmethod
    def from_geometric_spacing(
        cls,
        start: float,
        *,
        num: int,
        stop: float | None = None,
        ratio: float | None = None,
    ) -> CyclicEncoder:
        r"""Construct pairs at geometrically spaced frequencies in hertz.

        $$ fᵢ = f₀γⁱ, \qquad i = 0, …, n-1 $$

        Args:
            start: The starting frequency $f₀$.
            num: The number of frequencies $n$.
            stop: The last frequency $fₙ₋₁$. Then $γ = (fₙ₋₁/f₀)^{1/(n-1)}$.
                Mutually exclusive with `ratio`.
            ratio: The ratio $γ$ between frequencies. Then $fₙ₋₁ = f₀γ^{n-1}$.
                Defaults to $2$ if neither stop nor ratio is provided.
                This is equivalent to octave spacing.

        With `num=1`, the sole frequency is `start`.
        """
        _assert_num(num)
        frequencies = [start]
        match stop, ratio:
            case None, gamma:
                gamma = 2.0 if gamma is None else gamma
                if num > 1 and (not isfinite(gamma) or gamma <= 0):
                    raise ValueError("ratio must be finite and positive.")
                for _ in range(num - 1):
                    frequencies.append(frequencies[-1] * gamma)
            case _, None:
                if num > 1:
                    _assert_frequency(start)
                    _assert_frequency(stop)
                    log_start = log(start)
                    delta = (log(stop) - log_start) / (num - 1)
                    low, high = sorted((start, stop))
                    frequencies.extend(
                        min(high, max(low, exp(log_start + i * delta)))
                        for i in range(1, num - 1)
                    )
                    frequencies.append(stop)
            case _:
                raise ValueError("stop and ratio are mutually exclusive.")

        return CyclicEncoder(frequencies=sorted(frequencies))

    def fit(self, x: Series, /) -> None:
        r"""Fit the encoder."""
        self.original_dtype = x.dtype
        self.original_name = x.name
        self.rounding = is_integer_dtype(self.original_dtype)

    def encode(self, x: Series, /) -> DataFrame:
        r"""Evaluate each sinusoid and preserve the input index."""
        columns: dict[str, float | NDArray[np.float64]] = {}
        if self.include_constant:
            columns[f"{self.original_name}_cos_0"] = 1.0
        for i, period in enumerate(self.periods, start=1):
            # TODO: Use sinpi / cospi once available in numpy/scipy.
            angle = tau * _cycle_fraction(x, period)
            columns[f"{self.original_name}_cos_{i}"] = np.cos(angle)
            columns[f"{self.original_name}_sin_{i}"] = np.sin(angle)
        if self.drop_last:
            columns.pop(f"{self.original_name}_sin_{len(self.periods)}")
        return DataFrame(columns, index=x.index)

    def decode(self, y: DataFrame, /) -> Series:
        r"""Recover the position using the first frequency pair."""
        if not self.periods:
            position = Series(0, index=y.index)
        elif self.drop_last and len(self.periods) == 1:
            cosine = y[f"{self.original_name}_cos_1"]
            position = np.arccos(cosine) / pi
        else:
            cosine = y[f"{self.original_name}_cos_1"]
            sine = y[f"{self.original_name}_sin_1"]
            period = float(self.periods[0])
            position = np.arctan2(sine, cosine) / tau * period
            if self.rounding and period.is_integer():
                position = position.round() % period
            elif self.rounding:
                position = (position % period).round() % ceil(period)
            else:
                position %= period
        return position.astype(self.original_dtype).rename(self.original_name)
