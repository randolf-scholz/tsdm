r"""Tests for periodic calendar-component encoding."""

import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_series_equal

from tsdm.encoders.pandas import CalendarFeatureEncoder


def test_periodic_social_time_round_trip() -> None:
    data = pd.Series(
        pd.to_datetime(["2023-12-31 23:59:59", "2024-02-29 00:00:00", None]),
        index=pd.Index([30, 5, 17], name="row"),
    )
    encoder = CalendarFeatureEncoder()

    assert set(encoder.params) == {"levels", "frequencies"}
    encoder.fit(data)
    assert not encoder.requires_fit

    encoded = encoder.encode(data)
    assert encoded.index.equals(data.index)
    assert encoded.columns[:3].tolist() == ["year", "cos_month", "sin_month"]
    assert_series_equal(encoded["year"], data.dt.year.rename("year"))
    assert_series_equal(encoder.decode(encoded), data)


def test_periodic_social_time_custom_period_and_refit() -> None:
    data = pd.Series(
        pd.to_datetime(["2024-12-31 12:59:59.123456789"], utc=True),
        name="timestamp",
    )
    frequencies = dict(CalendarFeatureEncoder.DEFAULT_FREQUENCIES, hour=48)
    encoder = CalendarFeatureEncoder(levels="YMDhmsµn", frequencies=frequencies)
    encoder.fit(data.rename("first_fit"))
    encoder.fit(data)

    encoded = encoder.encode(data)
    assert_allclose(encoded["cos_hour"], [0.0], atol=1e-15)
    assert_allclose(encoded["sin_hour"], [1.0])
    assert_series_equal(encoder.decode(encoded), data)
