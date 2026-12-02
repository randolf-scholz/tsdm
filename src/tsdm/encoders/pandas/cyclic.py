r"""Periodic encoding for numeric Series."""

__all__ = ["CyclicEncoder"]

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from math import gcd, lcm, tau
from operator import index
from sys import float_info
from typing import ClassVar, SupportsFloat, SupportsIndex, overload

import numpy as np
from pandas import DataFrame, Series
from pandas._typing import DtypeObj
from pandas.api.types import is_integer_dtype

from tsdm.encoders.base import FittableEncoder
from tsdm.utils import pretty_repr


def _normalize_values(
    values: Iterable[SupportsIndex | SupportsFloat], /
) -> tuple[Fraction | int | float, ...]:
    r"""Materialize finite, positive values as fractions, integers, or floats."""
    normalized: list[Fraction | int | float] = []
    for value in values:
        match value:
            case Fraction():
                number = value.numerator if value.denominator == 1 else value
            case SupportsIndex():
                number = index(value)
            case _:
                number = float(value)
        if not 0 < number <= float_info.max:
            raise ValueError(
                "frequencies and periods must be finite and positive in float64."
            )
        normalized.append(number)
    if not normalized:
        raise ValueError("specify nonempty frequencies or periods.")
    return tuple(normalized)


def _bezout(harmonics: Sequence[int], /) -> tuple[int, ...]:
    r"""Express the GCD of integers as an integer linear combination.

    Given integers h₁, …, hₙ, compute integers a₁, …, aₙ such that

    $$ ∑ᵢ aᵢ hᵢ = gcd(h₁, …, hₙ) $$
    """
    g = 0  # GCD of the processed harmonics.
    coefs: list[int] = []  # Bézout coefficients representing g.

    for h in harmonics:
        # Updated GCD, including the current harmonic h.
        g_prior = g
        g = gcd(g_prior, h)

        # The existing linear combination already represents the new GCD.
        if g == g_prior:
            coefs.append(0)
            continue

        # Find integers u, v satisfying u⋅g + v⋅h = d.
        m = abs(h) // g  # Modulus of the reduced Bézout equation.
        u = pow(g_prior // g, -1, m)  # Modular inverse of g/d modulo m.

        # Choose the centered modular representative to limit coefficient growth.
        if 2 * u > m:
            u -= m

        v = (g - u * g_prior) // h  # Complementary Bézout coefficient.

        # Substitute the existing linear combination for g.
        coefs = [*(u * a for a in coefs), v]

    return tuple(coefs)


def _check_integer(
    num: int, /, *, lower: int | None = None, upper: int | None = None
) -> None:
    if isinstance(num, bool) or not isinstance(num, int):
        raise TypeError("value must be an integer.")
    if lower is not None and num < lower:
        raise ValueError(f"value must be at least {lower}.")
    if upper is not None and num > upper:
        raise ValueError(f"value must be at most {upper}.")


@pretty_repr
@dataclass(init=False)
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
        "frequencies", "periods", "fundamental_frequency", "bezout_coefficients",
        "include_constant", "integer_domain",
        "original_dtype", "original_name",
    )  # fmt: skip

    frequencies: tuple[Fraction | int | float, ...]
    periods: tuple[Fraction | int | float, ...]
    include_constant: bool
    integer_domain: bool

    # dependent fields
    fundamental_frequency: Fraction | None = field(init=False, default=None)
    harmonics: tuple[int, ...] | None = field(init=False, default=None)
    bezout_coefficients: tuple[int, ...] | None = field(init=False, default=None)
    ls_coefficients: tuple[Fraction, ...] | None = field(init=False, default=None)

    # fitted fields
    original_dtype: DtypeObj | None = field(init=False, default=None)
    original_name: str | None = field(init=False, default=None)

    @overload
    def __init__(
        self, *, frequencies: Iterable[SupportsIndex | SupportsFloat],
        include_constant: bool = False, integer_domain: bool = False,
    ) -> None: ...  # fmt: skip
    @overload
    def __init__(
        self, *, periods: Iterable[SupportsIndex | SupportsFloat],
        include_constant: bool = False, integer_domain: bool = False,
    ) -> None: ...  # fmt: skip
    def __init__(
        self,
        *,
        frequencies: Iterable[SupportsIndex | SupportsFloat] | None = None,
        periods: Iterable[SupportsIndex | SupportsFloat] | None = None,
        include_constant: bool = False,
        integer_domain: bool = False,
    ) -> None:
        self.integer_domain = integer_domain
        self.include_constant = include_constant

        match frequencies, periods:
            case None, None:
                raise ValueError("specify exactly one of frequencies and periods.")
            case values, None:
                _1 = Fraction(1)
                self.frequencies = _normalize_values(values)
                self.periods = _normalize_values(_1 / f for f in self.frequencies)
            case None, values:
                _1 = Fraction(1)
                self.periods = _normalize_values(values)
                self.frequencies = _normalize_values(_1 / t for t in self.periods)
            case _:
                raise ValueError("specify exactly one of frequencies and periods.")

        exact = [f for f in self.frequencies if isinstance(f, Fraction | int)]
        if len(exact) == len(self.frequencies):
            p = gcd(*(f.numerator for f in exact))
            q = lcm(*(f.denominator for f in exact))

            fundamental = Fraction(p, q)
            harmonics = tuple(f // fundamental for f in exact)
            norm_squared = sum(h**2 for h in harmonics)

            self.fundamental_frequency = fundamental
            self.harmonics = harmonics
            self.ls_coefficients = tuple(Fraction(h, norm_squared) for h in harmonics)
            self.bezout_coefficients = _bezout(harmonics)

        self._check()

    def _check(self, /) -> None:
        if (  # check ordering
            any(low >= high for low, high in pairwise(self.frequencies))
            or any(high <= low for high, low in pairwise(self.periods))
        ):
            raise ValueError(
                "frequencies must be strictly increasing, "
                "periods must be strictly decreasing."
            )

        if self.integer_domain and not self.frequencies_exact:
            raise ValueError("integer-domain frequencies must be exact.")

        if self.integer_domain and self.fundamental_frequency is None:
            raise ValueError("integer-domain frequencies must be exact.")

        if self.integer_domain and self.frequencies[-1] > 0.5:
            raise ValueError("integer-domain frequencies must be at most ½.")

    @property
    def fundamental_period(self) -> Fraction | None:
        r"""The fundamental period over ℝ for an exact configuration."""
        frequency = self.fundamental_frequency
        return None if frequency is None else 1 / frequency

    @property
    def frequencies_exact(self) -> bool:
        return all(isinstance(f, Fraction | int) for f in self.frequencies)

    @property
    def drop_last_sine(self) -> bool:
        return self.integer_domain and self.frequencies[-1] == 0.5

    @classmethod
    def from_cardinality(cls, k: int, /) -> CyclicEncoder:
        r"""Construct the real Fourier basis of $ℤₖ$ with exactly $k ≥ 2$ columns.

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
        _check_integer(k, lower=2)
        encoder = CyclicEncoder(
            frequencies=(Fraction(i, k) for i in range(1, k // 2 + 1)),
            include_constant=True,
            integer_domain=True,
        )
        encoder.original_dtype = int
        return encoder

    @classmethod
    @overload
    def from_linear_spacing(
        cls, start: Fraction | float, *, num: int, stop: Fraction | float
    ) -> CyclicEncoder: ...
    @classmethod
    @overload
    def from_linear_spacing(
        cls, start: Fraction | float, *, num: int, step: Fraction | float | None = None
    ) -> CyclicEncoder: ...
    @classmethod
    def from_linear_spacing(
        cls, start: Fraction | float, *, num: int,
        stop: Fraction | float | None = None, step: Fraction | float | None = None,
    ) -> CyclicEncoder:  # fmt: skip
        r"""Construct linearly spaced frequencies $fᵢ = f₀ + iΔf = f₀(1 + iγ)$.

        Args:
            start: The starting frequency $f₀$.
            num: The number of frequencies to generate.
            stop: The ending frequency $fₙ₋₁$. Then, $∆f = (fₙ₋₁-f₀)/(n-1)$.
                Mutually exclusive with `step`.
            step: The step size between frequencies. Then, $fₙ₋₁ = f₀ + (n-1)∆f$.
                Defaults to `start` if neither stop nor step is provided.
                This is equivalent to harmonic frequencies.
        """
        _check_integer(num, lower=1)
        if stop is not None and step is not None:
            raise ValueError("stop and step are mutually exclusive.")
        if num == 1:  # avoid division by zero error
            frequencies = [start]
        elif stop is None:
            delta = start if step is None else step
            frequencies = [start + i * delta for i in range(num)]
        else:
            delta = (stop - start) / (num - 1)
            frequencies = [start + i * delta for i in range(num)]
        return CyclicEncoder(frequencies=sorted(frequencies), integer_domain=False)

    @classmethod
    @overload
    def from_geometric_spacing(
        cls, start: Fraction | float, *, num: int, stop: Fraction | float
    ) -> CyclicEncoder: ...
    @classmethod
    @overload
    def from_geometric_spacing(
        cls, start: Fraction | float, *, num: int, ratio: Fraction | float = 2
    ) -> CyclicEncoder: ...
    @classmethod
    def from_geometric_spacing(
        cls, start: Fraction | float, *, num: int,
        stop: Fraction | float | None = None, ratio: Fraction | float | None = None,
    ) -> CyclicEncoder:  # fmt: skip
        r"""Construct geometrically spaced frequencies $fᵢ = f₀γⁱ$.

        Args:
            start: The starting frequency $f₀$.
            num: The number of frequencies $n$.
            stop: The last frequency $fₙ₋₁$. Then $γ = (fₙ₋₁/f₀)^{1/(n-1)}$.
                Mutually exclusive with `ratio`.
            ratio: The ratio $γ$ between frequencies. Then $fₙ₋₁ = f₀γ^{n-1}$.
                Defaults to $2$ if neither stop nor ratio is provided.
                This is equivalent to octave spacing.
        """
        _check_integer(num, lower=1)
        if stop is not None and ratio is not None:
            raise ValueError("stop and ratio are mutually exclusive.")
        if num == 1:  # avoid division by zero error
            frequencies = [start]
        elif stop is None:
            gamma = ratio if ratio is not None else 2
            frequencies = [start * gamma**i for i in range(num)]
        else:
            gamma = (stop / start) ** (1 / (num - 1))
            frequencies = [start * gamma**i for i in range(num)]
        return CyclicEncoder(frequencies=sorted(frequencies), integer_domain=False)

    def fit(self, x: Series, /) -> None:
        r"""Record the name and dtype used to restore the decoded Series."""
        self.original_dtype = x.dtype
        self.original_name = x.name

        if self.integer_domain and not is_integer_dtype(x.dtype):
            raise ValueError("x must be integer-valued if integer_domain is True.")

    def encode(self, x: Series, /) -> DataFrame:
        """Evaluate the configured sinusoidal features."""
        name = self.original_name
        columns: dict[str, Series] = {}

        if self.include_constant:
            columns[f"{name}_cos_0"] = 1.0
        for k, f in enumerate(self.frequencies, start=1):
            # Compute the fractional phase using exact arithmetic where possible.
            if self.integer_domain:
                # For f = p/q, compute fx mod 1 = ((px) mod q)/q exactly.
                p, q = f.as_integer_ratio()
                phase = ((x % q) * p % q) / q
            else:
                # sin(2π x) = sin(2π (x mod 1))
                phase = (x * float(f)) % 1.0

            # TODO: use sinpi and cospi once available.
            angle = tau * phase
            columns[f"{name}_cos_{k}"] = np.cos(angle)
            columns[f"{name}_sin_{k}"] = np.sin(angle)
        if self.drop_last_sine:
            del columns[f"{name}_sin_{k}"]

        return DataFrame(columns, index=x.index)

    def decode(self, y: DataFrame, /) -> Series:
        """Recover the input from the encoded sinusoidal features."""
        name = self.original_name
        N = len(self.periods)

        phases: list[Series] = []
        for k in range(1, N + 1):
            cos = y[f"{name}_cos_{k}"]
            sin = y[f"{name}_sin_{k}"] if (k < N or not self.drop_last_sine) else 0.0
            phases.append(np.arctan2(sin, cos) / tau)

        if self.integer_domain:
            assert self.fundamental_frequency is not None
            p, q = self.fundamental_frequency.as_integer_ratio()
            phase = self._decode_bezout(phases)

            # For f∗ = p/q, recover x = p⁻¹ round(qu) mod q via modular inversion.
            residue = (q * phase).round().astype(int) % q
            x = (pow(p, -1, q) * residue) % q

        elif self.fundamental_frequency is not None:
            phase = self._decode_bezout(phases)
            x = phase * float(self.fundamental_period)

        else:
            x = self._decode_progressive(phases)

        return Series(x, index=y.index, name=name, dtype=self.original_dtype)

    def _decode_bezout(self, phases: Sequence[Series], /) -> Series:
        r"""Recover the fundamental phase using Bézout's identity."""
        assert (coefs := self.bezout_coefficients) is not None
        assert (harmonics := self.harmonics) is not None
        assert (weights := self.ls_coefficients) is not None

        # Recover the fundamental phase: u = (∑ᵢ aᵢ θᵢ) mod 1.
        u = sum(float(a) * θ for a, θ in zip(coefs, phases, strict=True))
        u = u % 1.0

        # Refine the fundamental phase by least squares.
        correction = 0.0
        for h, β, θ in zip(harmonics, weights, phases, strict=True):
            r = θ - (float(h) * u) % 1.0
            correction = correction + β * (r - r.round())

        return (u + correction) % 1.0

    def _decode_progressive(self, phases: Sequence[Series], /) -> Series:
        r"""Recover the input by progressive phase unwrapping.

        Initialize the position from the lowest frequency f₁, selecting
        the representative in [0, 1/f₁). Progressively incorporate higher
        frequencies to resolve phase ambiguities and refine the estimate
        via incremental least squares.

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
        Invariants:
            - Frequencies are positive and strictly increasing.
            - Phases are expressed in cycles rather than radians.
            - After step k, weight = ∑ᵢ₌₁ᵏ (fᵢ/fₖ)².

        Notes:
            Reconstruction is greedy and does not guarantee global inversion.
            Refinement may move the estimate outside the initial interval.
        """
        # Initialize at the center of the fundamental frequency's cycle.
        x = 0.5 / float(self.frequencies[0])
        w = 0.0
        f_prior = 0.0

        for f, θ in zip(map(float, self.frequencies), phases, strict=True):
            # Compute the shortest signed phase residual in [-½, ½].
            r = θ - (f * x) % 1.0
            r = r - r.round()

            # Accumulate squared frequencies, normalized by fₖ².
            w = 1.0 + w * float(f_prior / f) ** 2

            # Express the accumulated squared-frequency weight in units of fᵢ².
            weight = 1.0 + weight * (period / float(previous)) ** 2
            position += (residual / weight) * period
        return position
            # Refine the position by incremental least squares.
            x = x + r / (w * f)
            f_prior = f

        return x
