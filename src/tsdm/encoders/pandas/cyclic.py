r"""Periodic encoding for numeric Series."""

__all__ = ["CyclicEncoder"]

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from fractions import Fraction
from itertools import pairwise
from math import ceil, exp, gcd, isfinite, lcm, log, tau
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


def _find_bezout_coefficients(harmonics: Sequence[int], /) -> tuple[int, ...]:
    r"""Express the GCD of the harmonics as an integer linear combination."""
    divisor = harmonics[0]
    coefficients = [1]
    for harmonic in harmonics[1:]:
        if divisor == 1:
            break
        common = gcd(divisor, harmonic)
        modulus = harmonic // common
        # Find a small multiplier for the current GCD modulo the new harmonic.
        left = pow(divisor // common, -1, modulus)
        if left > modulus // 2:
            left -= modulus
        right = (common - left * divisor) // harmonic
        coefficients = [left * coefficient for coefficient in coefficients]
        coefficients.append(right)
        divisor = common

    return tuple(coefficients + [0] * (len(harmonics) - len(coefficients)))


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
    `<name>_sin_<i>` for each pair, starting at one. For rational frequencies,
    decoding reconstructs the position modulo the fundamental period using
    Bézout coefficients. Otherwise, it starts from the lowest frequency and
    refines that estimate using each higher frequency in turn. A lone cosine
    on the integer domain decodes to zero or one.

    Args:
        frequencies: A nonempty sequence of strictly increasing positive
            frequencies in hertz (cycles per input unit). Accepts `Fraction`.
        periods: A nonempty sequence of strictly increasing positive periods
            in input units. Accepts `Fraction`. Supply exactly one of
            `frequencies` and `periods`.
        include_constant: Prepend the zero-frequency cosine `<name>_cos_0`.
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
        >>> np.testing.assert_array_equal(
        ...     encoder.encode(weekday + 7 * 10**16), features
        ... )
        >>> assert_series_equal(encoder.decode(features), weekday)

        An even cardinality contributes just a cosine at the highest frequency.

        >>> grid = Series(range(4), name="grid")
        >>> encoder = CyclicEncoder.from_cardinality(4)
        >>> encoder.fit(grid)
        >>> features = encoder.encode(grid)
        >>> features.columns.tolist()
        ['grid_cos_0', 'grid_cos_1', 'grid_sin_1', 'grid_cos_2']
        >>> assert_series_equal(encoder.decode(features), grid)

        Periods of four and six time units give a fundamental period of twelve.

        >>> x = Series([0, 2, 11], name="x")
        >>> encoder = CyclicEncoder(periods=[4, 6])
        >>> encoder.fit(x)
        >>> features = encoder.encode(x)
        >>> features.columns.tolist()
        ['x_cos_1', 'x_sin_1', 'x_cos_2', 'x_sin_2']
        >>> assert_series_equal(encoder.decode(features), x)
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "frequencies",
        "periods",
        "fundamental_frequency",
        "fundamental_period",
        "bezout_coefficients",
        "include_constant",
        "integer_domain",
        "drop_last",
        "original_dtype",
        "original_name",
        "rounding",
    )

    _: KW_ONLY

    frequencies: tuple[float | Fraction, ...]
    r"""Positive frequencies in ascending order."""
    periods: tuple[float | Fraction, ...]
    r"""Periods corresponding to the frequencies, in descending order."""

    include_constant: bool
    integer_domain: bool
    drop_last: bool = field(init=False)
    r"""Whether the highest frequency contributes only a cosine."""

    # derived fields
    fundamental_frequency: Fraction | None = field(init=False)
    r"""GCD of the frequencies, or `None` if any frequency is a float."""
    fundamental_period: Fraction | None = field(init=False)
    r"""Reciprocal of the fundamental frequency, when defined."""
    bezout_coefficients: tuple[int, ...] | None = field(init=False)
    r"""Integer weights whose combination of the frequencies gives their GCD."""

    # fitted fields
    original_dtype: object = field(init=False)
    original_name: str | None = field(init=False)
    rounding: bool = field(init=False)

    def __init__(
        self,
        *,
        frequencies: Sequence[SupportsFloat] | None = None,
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
        if not ordered:
            raise ValueError(f"{name} must be nonempty.")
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
        self.fundamental_frequency = None
        self.fundamental_period = None
        self.bezout_coefficients = None
        rational_frequencies = [f for f in self.frequencies if isinstance(f, Fraction)]
        if len(rational_frequencies) == len(self.frequencies):
            numerator = gcd(*(f.numerator for f in rational_frequencies))
            denominator = lcm(*(f.denominator for f in rational_frequencies))
            fundamental = Fraction(numerator, denominator)
            self.fundamental_frequency = fundamental
            self.fundamental_period = 1 / fundamental
            harmonics = [f // fundamental for f in rational_frequencies]
            self.bezout_coefficients = _find_bezout_coefficients(harmonics)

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
        r"""Construct the unnormalized real Fourier basis of $ℤₖ$ for $k ≥ 2$.

        | Domain | Cosine frequencies    | Sine frequencies |
        |--------|-----------------------|------------------|
        | ℤ₂     | 0, 1/2                |                  |
        | ℤ₃     | 0, 1/3                | 1/3              |
        | ℤ₄     | 0, 1/4, 1/2           | 1/4              |
        | ℤ₅     | 0, 1/5, 2/5           | 1/5, 2/5         |
        | ℤ₆     | 0, 1/6, 2/6, 3/6      | 1/6, 2/6         |
        | ℤ₇     | 0, 1/7, 2/7, 3/7      | 1/7, 2/7, 3/7    |
        | ℤ₈     | 0, 1/8, 2/8, 3/8, 4/8 | 1/8, 2/8, 3/8    |
        """
        _assert_num(k)
        if k == 1:
            raise ValueError("k must be at least 2.")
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

        With `num=1`, the sole frequency is `start` and must be positive.
        A leading zero adds a constant column alongside the positive frequencies.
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
        r"""Recover the position using the phases of all frequency components."""
        name = self.original_name
        size = len(self.frequencies)
        phases = (
            np.stack(
                [
                    np.arctan2(
                        0.0
                        if self.drop_last and i == size
                        else y[f"{name}_sin_{i}"].to_numpy(
                            dtype=np.float64, na_value=np.nan
                        ),
                        y[f"{name}_cos_{i}"].to_numpy(
                            dtype=np.float64, na_value=np.nan
                        ),
                    )
                    for i in range(1, size + 1)
                ],
                axis=-1,
            )
            / tau
        )

        period = self.fundamental_period
        if self.drop_last and size == 1:
            # The cosine on the integer grid distinguishes even and odd positions.
            position = 2 * phases[:, 0]
        else:
            if period is None:
                position = self._decode_progressive(phases)
            else:
                position = self._decode_bezout(phases)
            if self.rounding:
                rounding_period = self.periods[0] if period is None else period
                position = np.rint(position) % float(ceil(rounding_period))
        return Series(position, index=y.index, dtype=self.original_dtype, name=name)

    def _decode_bezout(self, phases: NDArray[np.float64], /) -> NDArray[np.float64]:
        r"""Reconstruct the fundamental phase and refine it by least squares."""
        assert self.fundamental_period is not None
        assert self.bezout_coefficients is not None
        period = float(self.fundamental_period)
        periods = np.asarray(self.periods, dtype=np.float64)
        coefficients = np.asarray(self.bezout_coefficients, dtype=np.float64)
        position = np.remainder(phases @ coefficients, 1.0) * period

        # Scale the least-squares weights by the highest frequency before squaring.
        frequencies = np.asarray(self.frequencies, dtype=np.float64)
        scaled = frequencies / frequencies[-1]
        residual = phases - (position[:, None] % periods) / periods
        residual -= np.rint(residual)
        position += ((residual @ scaled) / (scaled @ scaled)) * periods[-1]
        wrapped = position % period
        # Roundoff can place a position at the start of the cycle near its end.
        upper_edge = period * (1.0 - 16 * float_info.epsilon)
        return np.where(wrapped >= upper_edge, 0.0, wrapped)

    def _decode_progressive(
        self, phases: NDArray[np.float64], /
    ) -> NDArray[np.float64]:
        r"""Refine the lowest-frequency estimate by progressively unwrapping phases."""
        position = (phases[:, 0] % 1.0) * float(self.periods[0])
        weight = 1.0
        for i, (previous, current) in enumerate(pairwise(self.periods), start=1):
            period = float(current)
            residual = phases[:, i] - (position % period) / period
            residual -= np.rint(residual)

            # Express the accumulated squared-frequency weight in units of fᵢ².
            weight = 1.0 + weight * (period / float(previous)) ** 2
            position += (residual / weight) * period
        return position
