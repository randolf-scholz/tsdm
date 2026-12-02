r"""Social time encoder."""

__all__ = ["CalendarEncoder", "CalendarFeatureEncoder"]

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import pandas as pd
from pandas._typing import DtypeObj

from tsdm.encoders.base import FittableEncoder
from tsdm.utils import pretty_repr

from .cyclic import CyclicEncoder
from .frame_encoder import FrameEncoder


@pretty_repr
@dataclass(slots=True)
class CalendarEncoder(FittableEncoder[pd.Series, pd.DataFrame]):
    r"""Encode a datetime Series as a DataFrame of calendar components.

    Examples:
        >>> from pandas import Series, to_datetime
        >>> from pandas.testing import assert_series_equal
        >>> from tsdm.encoders.pandas import CalendarEncoder
        >>> s = Series(to_datetime(["2024-01-01 08:15:00", "2024-01-02 17:30:45"]))
        >>> encoder = CalendarEncoder()
        >>> # encoder.fit(s)  # can be skipped in this case
        >>> encoded = encoder.encode(s)
        >>> encoded
           year  month  day_of_week  day  hour  minute  second
        0  2024      1            0    1     8      15       0
        1  2024      1            1    2    17      30      45
        >>> assert_series_equal(encoder.decode(encoded), s)
    """

    PARAMETERS: ClassVar[tuple[str, ...]] = (
        "level_codes",
        "original_name",
        "original_dtype",
    )

    LEVEL_CODES: ClassVar[Mapping[str, str]] = {
        "Y": "year",
        "M": "month",
        "W": "day_of_week",
        "D": "day",
        "h": "hour",
        "m": "minute",
        "s": "second",
    }

    level_codes: str = "YMWDhms"

    # fitted fields
    original_name: str | None = field(init=False, default=None)
    original_dtype: DtypeObj | None = field(init=False, default=None)

    @property
    def levels(self) -> Iterator[str]:
        return map(self.LEVEL_CODES.__getitem__, self.level_codes)

    def fit(self, x: pd.Series, /) -> None:
        r"""Fit the encoder."""
        self.original_name = x.name
        self.original_dtype = x.dtype

    def encode(self, x: pd.Series, /) -> pd.DataFrame:
        r"""Encode the data."""
        return pd.DataFrame.from_dict(
            {level: getattr(x.dt, level) for level in self.levels}
        )

    def decode(self, x: pd.DataFrame, /) -> pd.Series:
        r"""Decode the data."""
        needed_cols = [level for level in self.levels if level != "day_of_week"]
        s = pd.to_datetime(x[needed_cols])
        return pd.Series(s, name=self.original_name, dtype=self.original_dtype)


@pretty_repr
@dataclass(slots=True, init=False)
class CalendarFeatureEncoder(FittableEncoder[pd.Series, pd.DataFrame]):
    r"""Combines `SocialTimeEncoder` with `PeriodicEncoder` using the right frequencies."""

    PARAMETERS: ClassVar[tuple[str, ...]] = ("encoder", "levels")

    DEFAULT_FREQUENCIES: ClassVar[Mapping[str, int]] = frozendict({
        "year"        : 1,
        "month"       : 12,
        "weekday"     : 7,
        "day"         : 365,
        "hour"        : 24,
        "minute"      : 60,
        "second"      : 60,
    })  # fmt: skip
    r"""The frequencies of the used `PeriodicEncoder`."""

    levels: str = "YMWDhms"
    r"""The levels to encode."""

    encoder: FittableEncoder[pd.Series, pd.DataFrame] = field(init=False)

    def __init__(
        self,
        *,
        levels: str = "YMWDhms",
        frequencies: Mapping[str, int] = DEFAULT_FREQUENCIES,
    ) -> None:
        encoder = CalendarEncoder(levels) >> FrameEncoder(
            {level: CyclicEncoder(frequencies=[frequencies[level]]) for level in levels}
        )
        super().__init__()
        object.__setattr__(self, "encoder", encoder)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "frequencies", frequencies)
