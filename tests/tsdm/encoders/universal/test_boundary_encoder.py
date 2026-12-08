r"""Tests for Boundary Encoders."""

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from tsdm.backend2 import array_namespace
from tsdm.encoders import BoundaryEncoder

DATA_1D = [
    float("-inf"),
    -1.1,
    -1.0,
    -0.9,
    -0.0,
    +0.0,
    +0.3,
    +1.0,
    +1.5,
    float("+inf"),
]
BOUNDS: list[tuple[float | None, float | None]] = [
    (-1, +1),
    (0, 1),
    (0, float("inf")),
    (0, None),
    (0, float("nan")),
]

TENSORS: dict[str, Any] = {
    "numpy-1D"             : np.array(DATA_1D),
    "torch-1D"             : torch.tensor(DATA_1D),
    # "pandas[numpy]-index"  : pd.Index(DATA_1D, dtype=float),
    "pandas[numpy]-series" : pd.Series(DATA_1D, dtype=float),
    # "pandas[arrow]-index"  : pd.Index(DATA_1D, dtype="float[pyarrow]"),
    "pandas[arrow]-series" : pd.Series(DATA_1D, dtype="float[pyarrow]"),
}  # fmt: skip
r"""Example data for testing."""

NULLABLE_FACTORIES = {
    "pandas-arrow": partial(pd.Series, dtype="float32[pyarrow]", name="values"),
    "polars": partial(pl.Series, "values", dtype=pl.Float32),
    "pyarrow": lambda array: array,
}


@pytest.mark.parametrize("case", NULLABLE_FACTORIES)
def test_boundary_encoder_mixed_modes(case: str, tmp_path: Path) -> None:
    r"""Learn the clipping bound and mask outliers while retaining nulls and NaNs."""
    factory = NULLABLE_FACTORIES[case]
    nan = float("nan")
    data = factory(pa.array([-2.0, -1.0, 0.0, 1.0, 2.0, nan, None], type=pa.float32()))
    expected = factory(
        pa.array([None, None, 0.0, 1.0, 1.0, nan, None], type=pa.float32())
    )
    encoder = BoundaryEncoder(-1.0, lower_included=False, mode=("mask", "clip"))
    encoder.fit(data[1:4])

    path = tmp_path / "boundary.pkl"
    encoder.serialize(path)
    restored = BoundaryEncoder.deserialize(path)
    assert restored.upper_bound == 1.0
    xp = array_namespace(data)
    encoded = restored.encode(data)
    assert xp.array_equal(encoded, expected, equal_nan=True)
    assert restored.decode(encoded) is encoded


@pytest.mark.parametrize("case", NULLABLE_FACTORIES)
def test_boundary_encoder_cannot_learn_bounds_from_missing_values(case: str) -> None:
    factory = NULLABLE_FACTORIES[case]
    data = factory(pa.array([None, float("nan")], type=pa.float32()))
    encoder = BoundaryEncoder()
    with pytest.raises(ValueError, match="cannot be NaN"):
        encoder.fit(data)
    assert encoder.requires_fit


def test_boundary_encoder_clips_lower_and_masks_upper() -> None:
    data = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan])
    encoder = BoundaryEncoder(-1.0, 1.0, upper_included=False, mode=("clip", "mask"))
    encoder.fit(data[1:4])

    encoded = encoder.encode(data)
    expected = np.array([-1.0, -1.0, 0.0, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(encoded, expected)


def test_boundary_encoder_masks_pandas_integers_without_rounding() -> None:
    data = pd.Series(
        [0, 2**64 - 1, 2], index=["b", "a", "b"], name="values", dtype="uint64"
    )
    fit_data = data.iloc[1:]
    encoder = BoundaryEncoder(upper_bound=None)
    encoder.fit(fit_data)

    pd.testing.assert_series_equal(encoder.encode(fit_data), fit_data)
    expected = pd.Series(
        [pd.NA, 2**64 - 1, 2], index=data.index, name=data.name, dtype="UInt64"
    )
    pd.testing.assert_series_equal(encoder.encode(data), expected)


@pytest.mark.parametrize(
    ("lower", "upper", "expected"), [(-1, 1, [0, 1, None]), (1, 256, [None, 1, 2])]
)
def test_boundary_encoder_masks_arrow_integers_with_wider_bounds(
    lower: int, upper: int, expected: list[int | None]
) -> None:
    data = pa.array([0, 1, 2], type=pa.uint8())
    encoder = BoundaryEncoder(lower, upper)
    encoder.fit(data)

    assert encoder.encode(data).equals(pa.array(expected, type=data.type))


@pytest.mark.parametrize(
    ("valid", "invalid"),
    [
        (np.array(DATA_1D), np.array([[0.0, 1.0], [2.0, 3.0]])),
        (torch.tensor(DATA_1D), torch.tensor([[0.0, 1.0], [2.0, 3.0]])),
    ],
    ids=["numpy", "torch"],
)
def test_boundary_encoder_rejects_non_1d(valid: Any, invalid: Any) -> None:
    r"""Test that BoundaryEncoder rejects non-one-dimensional data."""
    encoder = BoundaryEncoder()

    with pytest.raises(ValueError, match="expected one-dimensional data"):
        encoder.fit(invalid)

    encoder.fit(valid)


@pytest.mark.parametrize("bounds", BOUNDS, ids=str)
@pytest.mark.parametrize(
    ("mode", "lower_included", "upper_included"),
    [
        ("clip", True, True),
        ("mask", True, True),
        ("mask", True, False),
        ("mask", False, True),
        ("mask", False, False),
    ],
)
# @pytest.mark.parametrize("data", TENSORS.values())
@pytest.mark.parametrize("case", TENSORS)
def test_boundary_encoder2(
    case: str,
    *,
    mode: str,
    bounds: tuple[float | None, float | None],
    lower_included: bool,
    upper_included: bool,
) -> None:
    r"""Test the boundary encoder."""
    data = TENSORS[case]
    # create the encoder
    encoder = BoundaryEncoder(
        bounds[0],
        bounds[1],
        mode=mode,
        lower_included=lower_included,
        upper_included=upper_included,
    )
    # fit the encoder
    encoder.fit(data)

    # compute the encoded data
    encoded = encoder.encode(data)
    assert type(encoded) is type(data)
    assert encoded.shape == data.shape
    assert encoded.dtype == data.dtype

    lb, ub = encoder.lower_bound, encoder.upper_bound
    nan_data = np.isnan(data)
    nan_encoded = np.isnan(encoded)

    match mode, lower_included:
        case _ if lb is None or pd.isna(lb):
            lower_mask = np.zeros_like(data, dtype=bool)
        case "clip", _:
            lower_mask = data <= lb
        case "mask", True:
            lower_mask = data < lb
        case "mask", False:
            lower_mask = data <= lb
        case _:
            raise ValueError(f"Unexpected combination: {mode=} {lower_included=}")

    match mode, upper_included:
        case _ if ub is None or pd.isna(ub):
            upper_mask = np.zeros_like(data, dtype=bool)
        case "clip", _:
            upper_mask = data >= ub
        case "mask", True:
            upper_mask = data > ub
        case "mask", False:
            upper_mask = data >= ub
        case _:
            raise ValueError(f"Unexpected combination: {mode=} {upper_included=}")

    match mode:
        case "clip":
            assert (nan_data == nan_encoded).all()
            assert ((encoded == ub) == upper_mask).all()
            assert ((encoded == lb) == lower_mask).all()
        case "mask":
            assert (nan_encoded == (nan_data | lower_mask | upper_mask)).all()
        case _:
            raise ValueError(f"Unexpected mode: {mode=}")


@pytest.mark.parametrize("case", TENSORS)
def test_boundary_encoder(case: str) -> None:
    r"""Test the boundary encoder."""
    data = TENSORS[case]
    encoder = BoundaryEncoder(-1.0, +1.0, mode="clip")
    encoder.fit(data)
    encoded = encoder.encode(data)
    assert isinstance(encoded, type(data))
    assert type(encoded) is type(data)
    assert encoded.shape == data.shape
    assert encoded.dtype == data.dtype
    assert ((encoded >= -1) & (encoded <= 1)).all()
    assert ((encoded == -1) == (data <= -1)).all()
    assert ((encoded == +1) == (data >= +1)).all()

    # match encoded, data:
    #     case np.ndarray() as transformed, np.ndarray() as original:
    #         assert transformed.dtype == original.dtype
    #     case torch.Tensor() as transformed, torch.Tensor() as original:
    #         assert transformed.device == original.device
    #         assert transformed.dtype == data.dtype
    #     case pd.Index() as transformed, pd.Index() as original:
    #         assert transformed.name == original.name
    #     case pd.Series() as transformed, pd.Series() as original:
    #         assert transformed.name == original.name
    #         assert transformed.index.equals(original.index)
    #     case pd.DataFrame() as transformed, pd.DataFrame() as original:
    #         assert transformed.columns.equals(original.columns)
    #         assert transformed.index.equals(original.index)
    #     case _:
    #         raise TypeError(f"Unexpected type: {type(data)}")

    # test mode="mask" (fixed bounds)
    encoder = BoundaryEncoder(-1.0, +1.0, mode="mask")
    encoder.fit(data)
    encoded = encoder.encode(data)
    original_invalid = (data < -1) | (data > +1)
    encoded_valid = (encoded >= -1) & (encoded <= 1)
    encoded_missing = np.isnan(encoded)
    assert (encoded_missing ^ encoded_valid).all()
    assert (encoded_missing == original_invalid).all()

    # test mode="mask" (learned bounds)
    encoder = BoundaryEncoder(mode="mask")
    encoder.fit(data)
    encoded = encoder.encode(data)
    decoded = encoder.decode(encoded)
    assert not (np.isnan(encoded)).any()
    assert (data == encoded).all()
    assert (data == decoded).all()

    # encode some data that violates bounds
    data2 = data * 2
    encoded2 = encoder.encode(data2)
    xmin, xmax = data.min(), data.max()
    mask = (data2 >= xmin) & (data2 <= xmax)
    assert (encoded2[mask] == data2[mask]).all()
    assert np.isnan(encoded2[~mask]).all()

    # test half-open interval with clip
    encoder = BoundaryEncoder(0.0, None, mode="clip")
    encoder.fit(data)
    encoded = encoder.encode(data)
    assert (encoded >= 0).all()
    assert ((encoded == 0) == (data <= 0)).all()

    # test half-open unbounded interval with mask
    encoder = BoundaryEncoder(0.0, None, mode="mask")
    encoder.fit(data)
    encoded = encoder.encode(data)
    encoded_missing = np.isnan(encoded)
    assert (encoded_missing ^ (encoded >= 0)).all()
    assert (encoded_missing == (data < 0)).all()

    # test half-open and bounded interval with mask
    encoder = BoundaryEncoder(0.0, 1.0, mode="mask", lower_included=False)
    encoder.fit(data)
    encoded = encoder.encode(data)
    encoded_missing = np.isnan(encoded)
    original_invalid = (data <= 0) | (data > 1)
    assert (encoded_missing ^ (encoded > 0)).all()
    assert (encoded_missing == original_invalid).all()
