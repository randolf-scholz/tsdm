r"""Periodic encoding for numeric Series."""

__all__ = ["CyclicEncoder"]

from dataclasses import KW_ONLY, dataclass, field
from math import isfinite, pi
from typing import ClassVar

import numpy as np
from pandas import DataFrame, Series
from pandas.api.types import is_integer_dtype

from tsdm.encoders.base import UNDEFINED, FittableEncoder
from tsdm.utils import pretty_repr


@pretty_repr
@dataclass(slots=True)
class CyclicEncoder(FittableEncoder[Series, DataFrame]):
    r"""Encode a numeric Series with Fourier harmonics.

    $$ yₖ = (\cos(ωₖx), \sin(ωₖx)) \qquad  ωₖ = (2π/ρ)k $$

    Set `period` to the length of one full cycle in the input's units, such as
    `7` for a weekday index or `24` for hours since midnight.

    `num_harmonics` sets how many sine/cosine pairs to generate. For a period
    $P$, harmonic $k$ evaluates the angle $2πkx/P$ and produces the columns
    `<name>_cos_<k>` and `<name>_sin_<k>`. Fewer harmonics favor smoother effects.
    For continuous inputs, choose the count according to the detail you want
    to represent within each cycle.

    Set `use_bias=True` to supply the intercept as a feature. This prepends
    `<name>_cos_0`, a column of ones from the zero-frequency cosine.

    Note:
        Each harmonic adds two columns, and `use_bias=True` adds one more.
        For $N$ evenly spaced categories per cycle, $⌊N/2⌋$ harmonics plus a
        constant term let a linear model represent arbitrary category effects,
        just like one-hot encoding.

        On a zero-based grid with even $N$, only the cosine at harmonic $N/2$
        adds an independent feature. The encoder emits both columns so the same
        configuration works on fractional positions.

        With balanced sampling, the independent Fourier columns and the
        constant are orthogonal. Normalizing them gives an orthogonal change
        of basis from one-hot encoding. Feature scaling, regularization, and
        uneven sampling can affect the fit.

    Examples:
        Fit arbitrary effects for the seven weekdays using a linear model with
        the intercept supplied as a feature. The same features repeat every week.

        ```pycon
        >>> import numpy as np
        >>> from pandas import Series
        >>> from pandas.testing import assert_series_equal
        >>> from tsdm.encoders.pandas import CyclicEncoder
        >>> weekday = Series(range(7), name="weekday")
        >>> encoder = CyclicEncoder(period=7, num_harmonics=3, use_bias=True)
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
        >>> np.testing.assert_allclose(encoder.encode(weekday + 7), features)
        >>> assert_series_equal(encoder.decode(features), weekday)

        ```
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "period",
        "num_harmonics",
        "use_bias",
        "frequencies",
        "original_dtype",
        "original_name",
        "rounding",
    )

    period: float
    r"""Length of a full cycle in input units."""

    _: KW_ONLY

    num_harmonics: int = 1
    r"""Number of sine/cosine pairs, starting at the fundamental frequency."""
    use_bias: bool = False
    r"""Whether to prepend a constant column of ones."""

    # derived fields
    frequencies: list[float] = field(init=False)
    r"""Angular frequencies of the positive harmonics, in ascending order."""

    # fitted fields
    original_dtype: object = field(init=False, default=UNDEFINED)
    original_name: str | None = field(init=False, default=UNDEFINED)
    rounding: bool = field(init=False, default=UNDEFINED)

    def __post_init__(self) -> None:
        if isinstance(self.num_harmonics, bool) or not isinstance(
            self.num_harmonics, int
        ):
            raise TypeError("harmonics must be an integer.")
        if self.num_harmonics < 1:
            raise ValueError("harmonics must be positive.")
        if not isfinite(self.period) or self.period <= 0:
            raise ValueError("period must be finite and positive.")

        fundamental = 2 * pi / self.period
        self.frequencies = [k * fundamental for k in range(1, self.num_harmonics + 1)]

    def fit(self, x: Series, /) -> None:
        r"""Fit the encoder."""
        self.original_dtype = x.dtype
        self.original_name = x.name
        self.rounding = is_integer_dtype(self.original_dtype) and self.period % 1 == 0

    def encode(self, x: Series, /) -> DataFrame:
        r"""Evaluate each harmonic and preserve the input index."""
        # Reduce the input modulo the period to preserve precision for large values.
        position = x % self.period
        columns: dict[str, Series] = {}
        if self.use_bias:
            columns[f"{self.original_name}_cos_0"] = Series(1.0, index=x.index)
        for k, frequency in enumerate(self.frequencies, start=1):
            angle = frequency * position
            columns[f"{self.original_name}_cos_{k}"] = np.cos(angle)
            columns[f"{self.original_name}_sin_{k}"] = np.sin(angle)
        return DataFrame(columns, index=x.index)

    def decode(self, y: DataFrame, /) -> Series:
        r"""Recover the position in `[0, period)` from the first harmonic.

        Round integer positions before wrapping so small negative offsets
        map to zero.
        """
        cosine = y[f"{self.original_name}_cos_1"]
        sine = y[f"{self.original_name}_sin_1"]
        position = np.arctan2(sine, cosine) / self.frequencies[0]
        if self.rounding:
            position = position.round()
        return Series(
            position % self.period,
            dtype=self.original_dtype,
            name=self.original_name,
        )
