r"""Periodic encoding for numeric Series."""

__all__ = ["CyclicEncoder"]

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import pairwise
from math import gcd, lcm, tau
from operator import index
from sys import float_info
from typing import ClassVar, SupportsFloat, SupportsIndex, overload, override

import numpy as np
from pandas import DataFrame, Series
from pandas._typing import DtypeObj
from pandas.api.types import (
    is_float_dtype,
    is_integer_dtype,
    is_unsigned_integer_dtype,
)

from tsdm.encoders.base import FittableEncoder
from tsdm.utils import pretty_repr


def _mulmod(x: Series, p: int, q: int, /) -> Series:
    r"""Compute px mod q for signed or unsigned integer Series.

    Assumes 0 < q < 2**63.
    Intermediate signed integer wraparound is intentional.
    """
    p = p % q
    b = (p << 32) % q

    dtype = "UInt64" if is_unsigned_integer_dtype(x.dtype) else "Int64"
    x = x.astype(dtype)

    lo = (x & 0xFFFF_FFFF).astype("Int64")
    hi = np.right_shift(x, 32).astype("Int64")

    k = np.rint(lo * (p / q) + hi * (b / q)).astype("Int64")
    r = lo * p + hi * b - k * q
    return r + (r < 0) * q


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

    Given integers $h₁, …, hₙ$, compute coefficients $c₁, …, cₙ$ such that

    $$ ∑ⱼ cⱼ hⱼ = \gcd(h₁, …, hₙ) $$
    """
    gₖ = 0  # Start at g₀ = 0 before processing any harmonics.
    coefs: list[int] = []  # Coefficients cⱼ for the current GCD.

    for hₖ in harmonics:
        # Save gₖ₋₁ before updating gₖ = gcd(gₖ₋₁, hₖ).
        g_prior = gₖ
        gₖ = gcd(g_prior, hₖ)

        # If gₖ = gₖ₋₁, keep the previous coefficients and set cₖ = 0.
        if gₖ == g_prior:
            coefs.append(0)
            continue

        # Divide uₖ⋅gₖ₋₁ + vₖ⋅hₖ = gₖ by gₖ and reduce modulo mₖ = |hₖ|/gₖ.
        # This gives uₖ⋅(gₖ₋₁/gₖ) ≡ 1 (mod mₖ).
        mₖ = abs(hₖ) // gₖ
        uₖ = pow(g_prior // gₖ, -1, mₖ)

        # Choose uₖ ∈ (−mₖ/2, mₖ/2] to limit coefficient growth.
        if 2 * uₖ > mₖ:
            uₖ = uₖ - mₖ

        vₖ = (gₖ - uₖ * g_prior) // hₖ

        # Substitute the expansion of gₖ₋₁ by scaling each prior cⱼ by uₖ.
        # The new coefficient of hₖ is vₖ.
        coefs = [*(uₖ * cⱼ for cⱼ in coefs), vₖ]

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
@dataclass(slots=True, init=False)
class CyclicEncoder(FittableEncoder[Series, DataFrame]):
    r"""Encode a numeric Series with cosine and sine features at ordinary frequencies.

    Supply positive frequencies in strictly increasing order or positive periods
    in strictly decreasing order. Features interleave `<name>_cos_<i>` and
    `<name>_sin_<i>` in ascending frequency order from i = 1. With
    `include_constant`, `<name>_cos_0` is one.
    Integer-domain inputs require 0 < fᵢ ≤ ½ and omit the sine at fᵢ = ½.

    For rational frequencies with GCD f∗ = p/q, round trips recover the
    representative in [0, q/p) over ℝ or [0, q) over ℤ, up to numerical error
    and subject to the fitted dtype. Large Bézout coefficients amplify phase
    errors. Float configurations start from the longest period and unwrap
    phases greedily, without a global inversion guarantee.

    Invariants:
        - On the integer domain, the reduced numerators and denominators of
          the configured and fundamental frequencies fit in signed `int64`.

    Examples:
        >>> from pandas import Series
        >>> x = Series(range(4))
        >>> encoder = CyclicEncoder.from_cardinality(4)
        >>> encoder.fit(x)
        >>> y = encoder.encode(x)
        >>> y.shape, encoder.decode(y).equals(x)
        ((4, 4), True)
        >>> CyclicEncoder(periods=[6, 4]).fundamental_period
        Fraction(12, 1)
        >>> CyclicEncoder(periods=[6.0, 4.0]).fundamental_period is None
        True
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "frequencies",
        "periods",
        "include_constant",
        "integer_domain",
        # dependent fields
        "fundamental_frequency",
        "harmonics",
        "bezout_coefficients",
        "ls_coefficients",
        "original_dtype",
        "original_name",
    )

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

    @property
    def fundamental_period(self) -> Fraction | None:
        r"""The fundamental period over ℝ for an exact configuration."""
        frequency = self.fundamental_frequency
        return None if frequency is None else 1 / frequency

    @property
    def rational_frequencies(self) -> tuple[Fraction | int, ...] | None:
        r"""Return the frequencies if all are ints or Fractions, otherwise None."""
        if all(isinstance(f, Fraction | int) for f in self.frequencies):
            return self.frequencies  # type: ignore
        return None

    @property
    def drop_last_sine(self) -> bool:
        r"""Return True if the last sine should be dropped."""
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
        match k:
            case _ if k <= np.iinfo(np.uint8).max:
                target_dtype = np.dtype(np.uint8)
            case _ if k <= np.iinfo(np.uint16).max:
                target_dtype = np.dtype(np.uint16)
            case _ if k <= np.iinfo(np.uint32).max:
                target_dtype = np.dtype(np.uint32)
            case _ if k <= np.iinfo(np.uint64).max:
                target_dtype = np.dtype(np.uint64)
            case _:
                raise ValueError(f"k must be smaller than {np.iinfo(np.uint64).max}.")
        encoder = CyclicEncoder(
            frequencies=(Fraction(i, k) for i in range(1, k // 2 + 1)),
            include_constant=True,
            integer_domain=True,
        )
        encoder.original_dtype = target_dtype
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
            ratio: The ratio $γ$ between frequencies. Then $fₙ₋₁ = f₀γⁿ⁻¹$.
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

        # initialize fields
        self.original_dtype = None
        self.original_name = None
        self.fundamental_frequency = None
        self.harmonics = None
        self.ls_coefficients = None
        self.bezout_coefficients = None

        if exact := self.rational_frequencies:
            p = gcd(*(f.numerator for f in exact))
            q = lcm(*(f.denominator for f in exact))

            fundamental = Fraction(p, q)
            harmonics = tuple(f // fundamental for f in exact)
            norm_squared = sum(h**2 for h in harmonics)

            self.fundamental_frequency = fundamental
            self.harmonics = harmonics
            self.ls_coefficients = tuple(Fraction(h, norm_squared) for h in harmonics)
            self.bezout_coefficients = _bezout(harmonics)

        self.validate_params()

    @override
    def validate_params(self) -> None:
        super().validate_params()

        if (  # check ordering
            any(low >= high for low, high in pairwise(self.frequencies))
            or any(high <= low for high, low in pairwise(self.periods))
        ):
            raise ValueError(
                "frequencies must be strictly increasing, "
                "periods must be strictly decreasing."
            )

        if self.integer_domain:
            if not self.rational_frequencies:
                raise ValueError("integer-domain frequencies must be exact.")
            if self.frequencies[-1] > 0.5:
                raise ValueError("integer-domain frequencies must be at most ½.")
            if (fstar := self.fundamental_frequency) is None:
                raise AssertionError("Fundamental frequency must be computed.")

            int64_max = np.iinfo(np.int64).max
            if any(
                max(f.as_integer_ratio()) > int64_max
                for f in (*self.frequencies, fstar)
            ):
                raise ValueError(
                    "integer-domain frequency numerators and denominators must fit "
                    "in int64, including those of the fundamental frequency."
                )

        if (dtype := self.original_dtype) is not None:
            if self.integer_domain:
                dtype_check = is_integer_dtype
                expected = "integer"
            else:
                dtype_check = is_float_dtype
                expected = "floating-point"
            if not dtype_check(dtype):
                raise ValueError(f"Expected {expected} dtype, got {dtype}.")

        if (period := self.fundamental_period) is not None:
            if (coefs := self.bezout_coefficients) is None:
                raise AssertionError("Bézout coefficients must be computed.")
            if max(period, sum(abs(coef) for coef in coefs)) > float_info.max:
                raise ValueError("fundamental period or Bézout weights exceed float64.")

    def fit(self, x: Series, /) -> None:
        r"""Record the name and dtype used to restore the decoded Series."""
        self.original_dtype = x.dtype
        self.original_name = x.name

    def encode(self, x: Series, /) -> DataFrame:
        r"""Evaluate the configured sinusoidal features."""
        name = self.original_name
        columns: dict[str, Series] = {}

        if self.include_constant:
            columns[f"{name}_cos_0"] = 1.0
        for k, fₖ in enumerate(self.frequencies, start=1):
            # Compute the fractional phase uₖ using exact arithmetic where possible.
            if self.integer_domain:
                # For fₖ = pₖ/qₖ, compute rₖ ≡ pₖ⋅x (mod qₖ) with 0 ≤ rₖ < qₖ.
                pₖ, qₖ = fₖ.as_integer_ratio()
                rₖ = _mulmod(x, pₖ, qₖ)
                # Shift rₖ into (−qₖ/2, qₖ/2] before dividing by qₖ, so the
                # phase satisfies uₖ ≡ fₖ⋅x (mod 1) with uₖ ∈ (−½, ½].
                uₖ = (rₖ - (rₖ > qₖ // 2) * qₖ) / qₖ
            else:
                # Reduce fₖ⋅x to a phase in [0, 1).
                uₖ = (x * float(fₖ)) % 1.0

            # TODO: use sinpi and cospi once available.
            angle = tau * uₖ
            columns[f"{name}_cos_{k}"] = np.cos(angle)
            columns[f"{name}_sin_{k}"] = np.sin(angle)
        if self.drop_last_sine:
            del columns[f"{name}_sin_{k}"]

        return DataFrame(columns, index=x.index)

    def decode(self, y: DataFrame, /) -> Series:
        r"""Recover the input from the encoded sinusoidal features."""
        name = self.original_name
        N = len(self.periods)

        # Recover each phase in cycles as atan2(sinₖ, cosₖ)/(2π).
        phases: list[Series] = []
        for k in range(1, N + 1):
            cos = y[f"{name}_cos_{k}"]
            sin = y[f"{name}_sin_{k}"] if (k < N or not self.drop_last_sine) else 0.0
            phases.append(np.arctan2(sin, cos) / tau)

        if self.integer_domain:
            x = self._decode_bezout_integer(phases)

        elif self.fundamental_frequency is not None:
            x = self._decode_bezout(phases)

        else:
            x = self._decode_progressive(phases)

        return Series(x, index=y.index, name=name, dtype=self.original_dtype)

    def _decode_bezout_integer(self, phases: Sequence[Series], /) -> Series:
        r"""Recover the canonical integer representative using Bézout's identity.

        Write $fₖ = pₖ/qₖ$ and $f∗ = p/q$, and let $x$ be the original
        integer input. For the measured phase $uₖ$, the rounded residue
        $rₖ = \operatorname{round}(qₖ uₖ)$ satisfies $rₖ ≡ pₖ x \pmod{qₖ}$
        when the absolute phase error is less than $1/(2qₖ)$ cycles.
        Since $qₖ ∣ q$ and $∑ₖ cₖ fₖ = p/q$, use the inverse $p⁻¹$ modulo $q$
        to recover the representative $x̂ ∈ [0, q)$.

        $$ x̂ ≡ p⁻¹ ∑ₖ cₖ (q/qₖ) rₖ ≡ x \pmod{q} $$
        """
        if (  # fmt
            (fstar := self.fundamental_frequency) is None
            or (coefs := self.bezout_coefficients) is None
            or (freqs := self.rational_frequencies) is None
        ):
            raise AssertionError("Bézout coefficients must be computed.")
        if not is_integer_dtype(self.original_dtype):
            raise AssertionError("Integer dtype required.")

        # Accumulate x̂ in a signed dtype since the modular differences can be negative.
        x̂ = Series(0, index=phases[0].index, dtype="Int64")
        p, q = fstar.as_integer_ratio()
        p_inv = pow(p, -1, q)

        for fₖ, cₖ, uₖ in zip(freqs, coefs, phases, strict=True):
            qₖ = fₖ.denominator
            # Compute wₖ by combining cₖ p⁻¹ with the factor q/qₖ.
            wₖ = cₖ * p_inv * (q // qₖ) % q

            # For the original input x, uₖ ≡ pₖ⋅x/qₖ (mod 1), so rounding
            # qₖ⋅uₖ recovers rₖ ≡ pₖ⋅x (mod qₖ).
            rₖ = (qₖ * uₖ).round().astype("Int64")

            # Multiply the residue rₖ by its weight wₖ to get sₖ = (rₖ⋅wₖ) mod q.
            # The difference dₖ = x̂ₖ₋₁ − (q − sₖ) lies in [−q, q), so it fits
            # in int64 even when x̂ₖ₋₁ + sₖ would overflow.
            dₖ = x̂ - (q - _mulmod(rₖ, wₖ, q))
            x̂ = dₖ + (dₖ < 0) * q

        return x̂

    def _decode_bezout(self, phases: Sequence[Series], /) -> Series:
        r"""Recover the canonical real representative using Bézout's identity."""
        if (
            (period := self.fundamental_period) is None
            or (coefs := self.bezout_coefficients) is None
            or (harmonics := self.harmonics) is None
            or (weights := self.ls_coefficients) is None
        ):
            raise AssertionError("Bézout parameters must be computed.")

        # Recover the fundamental phase u ≡ ∑ₖ aₖ θₖ (mod 1), using ∑ₖ aₖ hₖ = 1.
        u = sum(a * θ for a, θ in zip(coefs, phases, strict=True)) % 1.0

        # Add Δu = ∑ₖ βₖ δₖ with βₖ = hₖ/∑ⱼ hⱼ² and wrapped residuals δₖ.
        # With correct unwrapping, u + Δu gives the local least-squares estimate.
        # For independent phase errors of common variance σ², the
        # refined variance σ² / ∑ₖ hₖ² is at most the initial variance σ² ∑ₖ aₖ².
        # By Cauchy–Schwarz, ∑ₖ aₖ² ∑ₖ hₖ² ≥ (∑ₖ aₖ hₖ)² = 1.
        correction = 0.0
        for hₖ, βₖ, θₖ in zip(harmonics, weights, phases, strict=True):
            # Wrap rₖ ≡ θₖ − hₖu (mod 1) to δₖ = rₖ − round(rₖ) ∈ [−½, ½].
            rₖ = θₖ - (hₖ * u) % 1.0
            correction = correction + float(βₖ) * (rₖ - rₖ.round())

        # Convert the corrected phase to x̂ ∈ [0, T), where T = 1/f∗.
        return ((u + correction) % 1.0) * float(period)

    def _decode_progressive(self, phases: Sequence[Series], /) -> Series:
        r"""Recover the input by progressive phase unwrapping.

        Initialize the position from the lowest frequency f₁, selecting
        the representative in [0, 1/f₁). Progressively incorporate higher
        frequencies to resolve phase ambiguities and refine the estimate
        via incremental least squares.

        Invariants:
            - Frequencies are positive and strictly increasing.
            - Phases are expressed in cycles rather than radians.
            - After step $k$, the weight is $wₖ = ∑ᵢ₌₁ᵏ (fᵢ/fₖ)²$.

        Notes:
            Reconstruction is greedy and does not guarantee global inversion.
            Refinement may move the estimate outside the initial interval.
        """
        # Start at x̂₀ = 1/(2f₁), the center of the longest period.
        x̂ = 0.5 / float(self.frequencies[0])
        wₖ = 0.0
        f_prior = 0.0

        for fₖ, θₖ in zip(map(float, self.frequencies), phases, strict=True):
            # Wrap θₖ − fₖ x̂ₖ₋₁ into [−½, ½] to get the phase residual rₖ.
            rₖ = θₖ - (fₖ * x̂) % 1.0
            rₖ = rₖ - rₖ.round()

            # Rescale the prior weight so wₖ = 1 + wₖ₋₁ (fₖ₋₁/fₖ)².
            wₖ = 1.0 + wₖ * float(f_prior / fₖ) ** 2
            f_prior = fₖ

            # Update x̂ₖ = x̂ₖ₋₁ + rₖ/(wₖ fₖ) by incremental least squares.
            x̂ = x̂ + rₖ / (wₖ * fₖ)

        return x̂
