import subprocess
import sys
from datetime import UTC, datetime, timedelta
from functools import partial
from itertools import accumulate
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from tsdm.backend2 import array_namespace
from tsdm.types.aliases import Axis

TEST_LAZY_IMPORT = """
import sys
import tsdm.backend2

assert "torch" not in sys.modules
assert "numpy" not in sys.modules
assert "pandas" not in sys.modules
assert "polars" not in sys.modules
assert "pyarrow" not in sys.modules
"""


def test_lazy_imports() -> None:
    r"""Ensure actual backends are not imported."""
    subprocess.run([sys.executable, "-c", TEST_LAZY_IMPORT], check=True)


@pytest.mark.parametrize("case", ["numpy", "torch"])
@pytest.mark.parametrize("axis", [None, (), 0, -1, (0,), (0, 2)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_multidimensional_nan_reductions(
    case: str, *, axis: Axis, keepdims: bool
) -> None:
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    data[0] = np.nan
    data[1, 0, 0] = np.nan
    array = torch.from_numpy(data) if case == "torch" else data
    xp = array_namespace(array)
    for name in ("nanmax", "nanmin", "nanmean", "nanstd"):
        kwargs = {"correction": 0.5} if name == "nanstd" else {}
        with catch_warnings():
            simplefilter("ignore", RuntimeWarning)
            expected = getattr(np, name)(data, axis=axis, keepdims=keepdims, **kwargs)
            actual = getattr(xp, name)(array, axis=axis, keepdims=keepdims, **kwargs)
        assert actual.shape == np.shape(expected)
        np.testing.assert_allclose(np.asarray(actual), expected)


class TestKernelAvailability:
    _DATA = [0.0, 2.0, 8.0, float("nan"), -6.0]
    _EXPECTED = [0.0, 0.25, 1.0, float("nan"), -0.75]

    ARRAYS = {
        "numpy": np.array(_DATA),
        "pandas": pd.Series(_DATA),
        "torch": torch.tensor(_DATA),
        "polars": pl.Series(_DATA),
        "pyarrow": pa.array(_DATA),
    }
    EXPECTED = {
        "numpy": np.array(_EXPECTED),
        "pandas": pd.Series(_EXPECTED),
        "torch": torch.tensor(_EXPECTED),
        "polars": pl.Series(_EXPECTED),
        "pyarrow": pa.array(_EXPECTED),
    }

    @staticmethod
    def normalize(x, /):
        r"""Normalize by maximum absolute value."""
        xp = array_namespace(x)
        return x / xp.nanmax(xp.abs(x))

    @pytest.mark.parametrize("case", ARRAYS)
    def test_normalize(self, case: str) -> None:
        r"""Exercise standard operations, extensions, and native division."""
        array = self.ARRAYS[case]
        expected = self.EXPECTED[case]
        xp = array_namespace(array)
        result = self.normalize(array)
        assert not xp.array_equal(result, expected)
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_array_equal_mismatch(self, case: str) -> None:
        r"""Reject differently shaped arrays and a NaN paired with a finite value."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        finite = array[:1]
        missing = array[2:3]
        assert not xp.array_equal(array, finite)
        assert not xp.array_equal(finite, missing)
        assert not xp.array_equal(finite, missing, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_boolean_creation(self, case: str) -> None:
        r"""Create boolean fills and distinguish input NaNs from nulls."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        zeros = xp.zeros_like(array, dtype=xp.bool)
        ones = xp.ones_like(array, dtype=xp.bool)
        for result, value in ((zeros, False), (ones, True)):
            dtype = result.type if isinstance(result, pa.Array) else result.dtype
            assert dtype == xp.bool
            assert list(map(bool, result)) == [value] * len(array)
        assert xp.array_equal(xp.is_null(array), zeros)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_full_like(self, case: str) -> None:
        r"""Fill a native array with a scalar and the requested dtype."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        assert xp.data_types.int16 == xp.int16
        result = xp.full_like(array, 7, dtype=xp.data_types.int16)
        dtype = result.type if isinstance(result, pa.Array) else result.dtype
        assert dtype == xp.int16
        assert list(map(int, result)) == [7] * len(array)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_clip_bounds(self, case: str) -> None:
        r"""Clip with scalar bounds and broadcast length-one arrays in either role."""
        array = self.ARRAYS[case][:3]
        xp = array_namespace(array)

        assert xp.array_equal(xp.clip(array), array)
        result = xp.clip(array, 1, max=3)
        assert list(map(float, result)) == [1, 2, 3]
        upper = xp.full_like(array[:1], 3)
        assert xp.array_equal(xp.clip(array, 1, upper), result)
        assert xp.array_equal(xp.clip(array[:1], min=array), array)
        result = xp.clip(array[:1], 1, max=array[1:])
        assert xp.array_equal(result, xp.full_like(array[1:], 1))
        assert xp.array_equal(xp.clip(array[:0], max=upper), array[:0])

    @pytest.mark.parametrize("case", ARRAYS)
    def test_split_after_concat(self, case: str) -> None:
        r"""Recover all original pieces, including empty ones, after concatenation."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        parts = [array[:0], array[:2], array[2:2], array[2:4], array[4:]]
        indices = list(accumulate(len(part) for part in parts))[:-1]

        result = xp.split(xp.concat(parts), indices)
        assert isinstance(result, tuple)
        for actual, expected in zip(result, parts, strict=True):
            assert xp.array_equal(actual, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_concat_after_split(self, case: str) -> None:
        r"""Recover the input from splits at endpoints, repeats, and negative positions."""
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        native_indices = xp.astype(array[:2], xp.int64)

        for indices in ([], [0, 2, 2, len(array)], [-4, -1], native_indices):
            parts = xp.split(array, indices, axis=0)
            assert len(parts) == len(indices) + 1
            assert xp.array_equal(xp.concat(parts), array, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_drop_nan_preserves_non_nan_values(self, case: str) -> None:
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        expected = xp.concat([array[:3], array[4:]])
        assert xp.array_equal(xp.drop_nan(array), expected)
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)


class TestArrayNamespace:
    @pytest.mark.parametrize("case", TestKernelAvailability.ARRAYS)
    def test_homogeneous_nested_arrays(self, case: str) -> None:
        array = TestKernelAvailability.ARRAYS[case]
        data = {"chunks": frozendict(parts=[(array[:2], array[2:])])}
        expected = array_namespace(array)
        assert array_namespace(data) is expected

    def test_arrays_in_sets(self) -> None:
        array = torch.tensor([1, 2])
        data = {frozenset({array[:1], array[1:]})}
        expected = array_namespace(array)
        assert array_namespace(data) is expected

    def test_mixed_namespaces(self) -> None:
        data = {"left": [np.array([1])], "right": (torch.tensor([2]),)}
        with pytest.raises(TypeError, match=r"^Multiple namespaces for array inputs"):
            array_namespace(data)

    def test_ignores_auxiliary_data(self) -> None:
        array = np.array([1, 2])
        data = {
            "metadata": {"name": "measurements", "scale": 0.5, "count": 2},
            "chunks": [(array, True, None), []],
        }
        expected = array_namespace(array)
        assert array_namespace(data) is expected

    def test_no_supported_arrays(self) -> None:
        data = {"metadata": [1, "measurements", None]}
        with pytest.raises(TypeError, match=r"^Unsupported array type"):
            array_namespace(data)


def _numpy_nullable_float(data: pa.Array, /) -> pd.Series:
    r"""Preserve the Arrow null mask and any unmasked NaNs."""
    values = data.to_numpy(zero_copy_only=False)
    mask = data.is_null().to_numpy(zero_copy_only=False)
    return pd.Series(pd.arrays.FloatingArray(values, mask))


class TestNullableFloatTypes:
    _DATA = pa.array([0.0, 2.0, 8.0, float("nan"), -6.0, None], type=pa.float64())
    REDUCTION_ARRAYS = {
        "pandas-arrow": pd.Series(_DATA, dtype="double[pyarrow]"),
        "pandas-numpy": _numpy_nullable_float(_DATA),
        "polars": pl.Series(_DATA),
        "pyarrow": pa.array(_DATA),
    }

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    def test_remove_outliers(self, case: str) -> None:
        r"""Apply inclusive and exclusive bounds while preserving nulls and NaNs."""
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        expected = xp.concat([array[:1], array[3:4], array[5:]])
        expected_masked = xp.concat(
            [
                array[:1],
                xp.full_like(array[1:3], None),
                array[3:4],
                xp.full_like(array[4:5], None),
                array[5:],
            ]
        )

        result = xp.remove_outliers(
            array,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=True,
            upper_inclusive=False,
        )
        masked = xp.remove_outliers(
            array,
            drop=False,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=True,
            upper_inclusive=False,
        )
        assert xp.array_equal(result, expected, equal_nan=True)
        assert xp.array_equal(masked, expected_masked, equal_nan=True)

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    def test_remove_outliers_with_one_bound(self, case: str) -> None:
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        expected = xp.concat([array[1:4], array[5:]])
        result = xp.remove_outliers(
            array,
            lower_bound=0,
            upper_bound=None,
            lower_inclusive=False,
            upper_inclusive=None,
        )
        assert xp.array_equal(result, expected, equal_nan=True)

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    def test_remove_outliers_validates_bounds(self, case: str) -> None:
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)

        with pytest.raises(ValueError, match="greater than upper bound"):
            xp.remove_outliers(
                array,
                lower_bound=2,
                upper_bound=0,
                lower_inclusive=True,
                upper_inclusive=True,
            )
        with pytest.raises(ValueError, match="upper_inclusive"):
            xp.remove_outliers(
                array,
                lower_bound=None,
                upper_bound=0,
                lower_inclusive=None,
                upper_inclusive=None,
            )

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    @pytest.mark.parametrize("axis", [None, (), 0, (0,)])
    def test_nan_reductions(self, case: str, *, axis: Axis) -> None:
        r"""Return native scalars for all supported tabular axes."""
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        kwargs = {"axis": axis, "keepdims": False}
        results = (
            (xp.nanmax(array, **kwargs), 8.0),
            (xp.nanmin(array, **kwargs), -6.0),
            (xp.nanmean(array, **kwargs), 1.0),
            (xp.nanstd(array, **kwargs), 5.0),
            (xp.nanstd(array, correction=1, **kwargs), (100 / (4 - 1)) ** 0.5),
            (xp.nanstd(array, correction=0.5, **kwargs), (100 / (4 - 0.5)) ** 0.5),
        )
        for result, expected in results:
            assert isinstance(result, (float, np.floating, pa.Scalar))
            assert float(result) == pytest.approx(expected)

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    def test_nan_reductions_reject_keepdims(self, case: str) -> None:
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        for reduce in (xp.nanmax, xp.nanmin, xp.nanmean, xp.nanstd):
            with pytest.raises(ValueError, match="keepdims=False"):
                reduce(array, keepdims=True)

    @pytest.mark.parametrize("case", REDUCTION_ARRAYS)
    @pytest.mark.parametrize("axis", [1, -1, (0, 0), (1,), (-1,)])
    def test_nan_reductions_reject_invalid_axes(self, case: str, *, axis: Axis) -> None:
        array = self.REDUCTION_ARRAYS[case]
        xp = array_namespace(array)
        for reduce in (xp.nanmax, xp.nanmin, xp.nanmean, xp.nanstd):
            with pytest.raises(ValueError, match="Expected axis"):
                reduce(array, axis=axis)

    _NULL_DATA = pa.array([0.0, None, float("nan")], type=pa.float64())
    PANDAS_NULLABLE_FLOAT = {
        "pandas-numpy": _numpy_nullable_float(_NULL_DATA),
        "pandas-arrow": pd.Series(_NULL_DATA, dtype="float64[pyarrow]"),
    }
    NULLABLE_FLOAT = {
        **PANDAS_NULLABLE_FLOAT,
        "polars": pl.Series(_NULL_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NULL_DATA, type=pa.float64()),
    }

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_nullable_data(self, case: str) -> None:
        r"""Nulls and NaNs have separate equality rules."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, True, False]
        assert list(map(bool, xp.is_nan(array))) == [False, False, True]

    @pytest.mark.parametrize("case", PANDAS_NULLABLE_FLOAT)
    def test_pandas_array_equal_with_nulls_and_nans(self, case: str) -> None:
        x = self.PANDAS_NULLABLE_FLOAT[case].set_axis(["a", "a", "b"])
        y = x.rename("values")
        swapped = x.iloc[[0, 2, 1]].set_axis(x.index)
        relabeled = x.set_axis(["a", "a", "c"])
        finite = x.iloc[:1]
        cast = finite.astype("float64")
        xp = array_namespace(x)

        assert not xp.array_equal(x, y)
        assert xp.array_equal(x, y, equal_nan=True)
        assert not xp.array_equal(x, swapped, equal_nan=True)
        assert not xp.array_equal(x, relabeled, equal_nan=True)
        assert not xp.array_equal(finite, cast)

    def test_polars_array_equal_nulls_and_nans(self) -> None:
        nan = float("nan")
        x = pl.Series("x", [1.0, None, nan], dtype=pl.Float32)
        y = pl.Series("y", [1.0, None, nan], dtype=pl.Float64)
        swapped = pl.Series("y", [1.0, nan, None], dtype=pl.Float64)
        different = pl.Series("y", [2.0, None, nan], dtype=pl.Float64)
        integers = pl.Series("ints", [1, None, 2])
        xp = array_namespace(x)

        assert xp.array_equal(x[:2], y[:2])
        assert xp.array_equal(x[:2], integers[:2])
        for a, b in ((x, y), (y, x)):
            assert not xp.array_equal(a, b)
            assert xp.array_equal(a, b, equal_nan=True)
        assert not xp.array_equal(x, swapped, equal_nan=True)
        assert not xp.array_equal(x, different, equal_nan=True)
        assert not xp.array_equal(x, integers, equal_nan=True)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_drop_distinguishes_nulls_and_nans(self, case: str) -> None:
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)

        non_null = xp.drop_null(array)
        assert list(map(bool, xp.is_nan(non_null))) == [False, True]
        assert list(map(bool, xp.is_null(non_null))) == [False, False]

        non_nan = xp.drop_nan(array)
        assert list(map(bool, xp.is_null(non_nan))) == [False, True]
        assert list(map(bool, xp.is_nan(non_nan))) == [False, False]

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_nullable_astype(self, case: str) -> None:
        r"""Require a copy and preserve nulls and NaNs when casting nullable floats."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        original_dtype = array.type if isinstance(array, pa.Array) else array.dtype
        for dtype in (original_dtype, xp.float32):
            with pytest.raises(NotImplementedError):
                xp.astype(array, dtype, copy=False)
        with pytest.raises(NotImplementedError):
            xp.astype(array, xp.float32, device="cpu")

        copied = xp.astype(array, original_dtype)
        assert copied is not array
        assert xp.array_equal(copied, array, equal_nan=True)

        result = xp.astype(array, xp.float32, device=None)
        dtype = result.type if isinstance(result, pa.Array) else result.dtype
        assert dtype == xp.float32
        assert list(map(bool, xp.is_null(result))) == [False, True, False]
        assert list(map(bool, xp.is_nan(result))) == [False, False, True]

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_clip_propagates_missing_operands(self, case: str) -> None:
        r"""Propagate NaNs and nulls from both the input and the bounds."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        bounds = xp.full_like(array, float("nan"))

        for result in (xp.clip(array, min=bounds), xp.clip(array, max=float("nan"))):
            assert list(map(bool, xp.is_nan(result))) == [True, False, True]
            assert list(map(bool, xp.is_null(result))) == [False, True, False]

        result = xp.clip(bounds, min=array, max=1)
        assert list(map(bool, xp.is_nan(result))) == [True, False, True]
        assert list(map(bool, xp.is_null(result))) == [False, True, False]

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_concat_preserves_nullable_values(self, case: str) -> None:
        r"""Preserve dtype, nulls, and NaNs when joining arrays in order."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        parts = (array[:1], array[:0], array[1:])
        result = xp.concat(parts)
        assert xp.array_equal(result, array, equal_nan=True)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.concat(parts, axis=axis)

    @pytest.mark.parametrize("case", NULLABLE_FLOAT)
    def test_split_rejects_other_axes(self, case: str) -> None:
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)

        for axis in (-1, 1, None):
            with pytest.raises(ValueError, match="axis=0"):
                xp.split(array, [1], axis=axis)

    CONCAT_SCHEMA_ERRORS = {
        "polars": pl.exceptions.SchemaError,
        "pyarrow": pa.ArrowInvalid,
    }

    @pytest.mark.parametrize("case", CONCAT_SCHEMA_ERRORS)
    def test_concat_rejects_incompatible_dtypes(self, case: str) -> None:
        r"""Use the native schema check for incompatible input dtypes."""
        array = self.NULLABLE_FLOAT[case]
        xp = array_namespace(array)
        signed = xp.full_like(array[:1], -1, dtype=xp.int8)
        unsigned = xp.full_like(array[1:2], 255, dtype=xp.uint8)

        with pytest.raises(self.CONCAT_SCHEMA_ERRORS[case]):
            xp.concat([signed, unsigned], axis=0)

    _NAN_DATA = pa.array([0.0, float("nan")], type=pa.float64())
    NAN_DATA = {
        "pandas": pd.Series(_NAN_DATA, dtype="float64"),
        "pandas-numpy": _numpy_nullable_float(_NAN_DATA),
        "pandas-arrow": pd.Series(_NAN_DATA, dtype="float64[pyarrow]"),
        "polars": pl.Series(_NAN_DATA, dtype=pl.Float64),
        "pyarrow": pa.array(_NAN_DATA, type=pa.float64()),
        "torch": torch.tensor(_NAN_DATA, dtype=torch.float64),
        "numpy": np.array(_NAN_DATA, dtype=np.float64),
    }

    @pytest.mark.parametrize("case", NAN_DATA)
    def test_floating_nan(self, case: str) -> None:
        array = self.NAN_DATA[case]
        xp = array_namespace(array)
        assert list(map(bool, xp.is_null(array))) == [False, False]
        assert list(map(bool, xp.is_nan(array))) == [False, True]


class TestDropMissing:
    STANDARD_ARRAYS = {
        "numpy": np.array([complex(float("nan"), 1), 2 + 3j, complex(1, float("nan"))]),
        "torch": torch.tensor(
            [complex(float("nan"), 1), 2 + 3j, complex(1, float("nan"))]
        ),
    }

    @pytest.mark.parametrize("case", STANDARD_ARRAYS)
    def test_drop_complex_nans(self, case: str) -> None:
        array = self.STANDARD_ARRAYS[case]
        xp = array_namespace(array)
        assert xp.array_equal(xp.drop_nan(array), array[1:2])
        assert xp.array_equal(xp.drop_null(array), array, equal_nan=True)

    @pytest.mark.parametrize("case", STANDARD_ARRAYS)
    def test_drop_requires_one_dimension(self, case: str) -> None:
        array = self.STANDARD_ARRAYS[case]
        xp = array_namespace(array)
        for invalid in (array.reshape(1, -1), array[:1].reshape(())):
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_nan(invalid)
            with pytest.raises(ValueError, match="one-dimensional"):
                xp.drop_null(invalid)

    _DATETIME = np.array(["NaT", "2025-01-01"], dtype="datetime64[ns]")
    _TIMEDELTA = np.array(["NaT", 1], dtype="timedelta64[ns]")
    NUMPY_TEMPORAL_ARRAYS = {
        "numpy-datetime": _DATETIME,
        "numpy-timedelta": _TIMEDELTA,
    }
    TEMPORAL_ARRAYS = {
        **NUMPY_TEMPORAL_ARRAYS,
        "pandas-datetime": pd.Series(_DATETIME),
        "pandas-timedelta": pd.Series(_TIMEDELTA),
    }

    @pytest.mark.parametrize("case", TEMPORAL_ARRAYS)
    def test_drop_nat(self, case: str) -> None:
        array = self.TEMPORAL_ARRAYS[case]
        xp = array_namespace(array)
        assert xp.array_equal(xp.drop_nan(array), array[1:])
        retained = xp.drop_null(array)
        assert len(retained) == len(array)
        # Native temporal equality considers NaT unequal to itself.
        assert list(map(bool, np.isnat(np.asarray(retained)))) == [True, False]

    @pytest.mark.parametrize("case", NUMPY_TEMPORAL_ARRAYS)
    def test_array_equal_nat(self, case: str) -> None:
        array = self.NUMPY_TEMPORAL_ARRAYS[case]
        xp = array_namespace(array)
        copied = array.copy()
        assert not xp.array_equal(array, copied)
        assert xp.array_equal(array, copied, equal_nan=True)
        assert not xp.array_equal(array[:1], array[1:], equal_nan=True)


def test_numpy_array_equal_across_dtypes() -> None:
    integers = np.array([1, 2, 3], dtype=np.int64)
    floats = np.array([1, 2, 3], dtype=np.float64)
    xp = array_namespace(integers)
    assert xp.array_equal(integers, floats)


class TestWhereOperator:
    WHERE_ARRAY_FACTORIES = {
        "pandas-numpy-nullable": (
            partial(pd.Series, dtype="boolean"),
            partial(pd.Series, dtype="Float64"),
        ),
        "pandas-arrow-nullable": (
            partial(pd.Series, dtype="bool[pyarrow]"),
            partial(pd.Series, dtype="float64[pyarrow]"),
        ),
        "polars": (
            partial(pl.Series, dtype=pl.Boolean),
            partial(pl.Series, dtype=pl.Float64),
        ),
        "pyarrow": (
            partial(pa.array, type=pa.bool_()),
            partial(pa.array, type=pa.float64()),
        ),
    }

    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_conformance(self, case: str) -> None:
        r"""Select values elementwise and propagate null conditions."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        condition = make_condition([True, False, None])
        x = make_data([1.0, None, 3.0])
        y = make_data([4.0, 5.0, 6.0])
        xp = array_namespace(condition)

        assert xp.array_equal(xp.where(condition, x, y), make_data([1.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, y, x), make_data([4.0, None, None]))
        assert xp.array_equal(xp.where(condition, 0.0, y), make_data([0.0, 5.0, None]))
        assert xp.array_equal(xp.where(condition, x, 0.0), make_data([1.0, 0.0, None]))

    @pytest.mark.parametrize("case", WHERE_ARRAY_FACTORIES)
    def test_scalar_branches(self, case: str) -> None:
        r"""Broadcast both scalar branches to the condition and propagate its null."""
        make_condition, make_data = self.WHERE_ARRAY_FACTORIES[case]
        condition = make_condition([True, False, None])
        if isinstance(condition, pd.Series):
            condition = condition.set_axis(["a", "b", "c"]).rename("condition")

        xp = array_namespace(condition)
        result = xp.where(condition, 1.0, 2.0)

        if isinstance(condition, pd.Series):
            expected = pd.Series(
                [1.0, 2.0, np.nan], index=condition.index, name=condition.name
            )
            pd.testing.assert_series_equal(result, expected)
        else:
            assert xp.array_equal(result, make_data([1.0, 2.0, None]))

    def test_pandas_aligns_to_series_branch(self) -> None:
        r"""Propagate missing conditions after alignment and retain branch metadata."""
        condition = pd.Series(
            [True, False, pd.NA], index=["c", "d", "a"], dtype="boolean"
        )
        y = pd.Series(
            [1, 2, 3, 4], index=["a", "b", "c", "d"], name="right", dtype="Int16"
        )
        expected = pd.Series(
            [pd.NA, pd.NA, 0, 4], index=y.index, name=y.name, dtype=y.dtype
        )
        xp = array_namespace(y)

        pd.testing.assert_series_equal(xp.where(condition, 0, y), expected)

    def test_pandas_preserves_large_integers(self) -> None:
        r"""Represent a null condition without rounding large integer values."""
        condition = pd.Series([True, pd.NA], dtype="bool[pyarrow]")
        x = pd.Series([2**64 - 1, 1], dtype="uint64")
        expected = pd.Series([2**64 - 1, pd.NA], dtype="UInt64")
        xp = array_namespace(x)

        pd.testing.assert_series_equal(xp.where(condition, x, 0), expected)


class TestTemporalTypes:
    TEMPORAL_DTYPES = {
        "duration_ms": pa.duration("ms"),
        "duration_us": pa.duration("us"),
        "duration_ns": pa.duration("ns"),
        "timestamp_ms": pa.timestamp("ms"),
        "timestamp_us": pa.timestamp("us"),
        "timestamp_ns": pa.timestamp("ns"),
        "timestamp_ms_utc": pa.timestamp("ms", tz="UTC"),
        "timestamp_us_utc": pa.timestamp("us", tz="UTC"),
        "timestamp_ns_utc": pa.timestamp("ns", tz="UTC"),
    }

    @pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
    @pytest.mark.parametrize("name", TEMPORAL_DTYPES)
    def test_temporal_dtype(self, backend: str, name: str) -> None:
        r"""Preserve the unit, timezone, and validity of temporal data."""
        arrow_dtype = self.TEMPORAL_DTYPES[name]
        data = pa.array([1, 0, None], type=arrow_dtype)
        mask = pa.array([True, False, None], type=pa.bool_())
        match backend:
            case "pandas":
                condition = pd.Series(mask, dtype="boolean")
                expected = pd.Series(data, dtype=pd.ArrowDtype(arrow_dtype))
            case "polars":
                condition = pl.Series(mask)
                expected = pl.Series(data)
            case "pyarrow":
                condition = mask
                expected = data
            case _:
                raise ValueError(f"Unknown backend {backend!r}")

        xp = array_namespace(condition)
        dtype = getattr(xp.data_types, name)
        assert dtype is getattr(xp, name)
        expected_dtype = (
            expected.type if isinstance(expected, pa.Array) else expected.dtype
        )
        assert dtype == expected_dtype

        zeros = xp.zeros_like(condition, dtype=dtype)
        ones = xp.ones_like(condition, dtype=dtype)
        assert xp.array_equal(xp.where(condition, ones, zeros), expected)
        nulls = xp.full_like(expected, None, dtype=dtype)
        assert list(map(bool, xp.is_null(nulls))) == [True, True, True]

        assert xp.array_equal(xp.drop_nan(expected), expected)
        assert xp.array_equal(xp.drop_null(expected), expected[:2])


class TestStandardOutlierRemoval:
    ARRAYS = {
        "numpy": np.array([0.0, 1.0, 2.0, float("nan")], dtype=np.float32),
        "torch": torch.tensor([0.0, 1.0, 2.0, float("nan")], dtype=torch.float32),
    }

    @pytest.mark.parametrize("case", ARRAYS)
    def test_remove_outliers(self, case: str) -> None:
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        remove = partial(
            xp.remove_outliers,
            lower_bound=0,
            upper_bound=2,
            lower_inclusive=False,
            upper_inclusive=False,
        )
        expected = xp.concat([array[1:2], array[3:]])
        assert xp.array_equal(remove(array), expected, equal_nan=True)
        masked = remove(array, drop=False)
        expected = xp.concat(
            [
                xp.full_like(array[:1], float("nan")),
                array[1:2],
                xp.full_like(array[2:], float("nan")),
            ]
        )
        assert masked.dtype == array.dtype
        assert xp.array_equal(masked, expected, equal_nan=True)

    @pytest.mark.parametrize("case", ARRAYS)
    def test_remove_outliers_requires_one_dimension(self, case: str) -> None:
        array = self.ARRAYS[case]
        xp = array_namespace(array)
        for invalid in (array.reshape(2, 2), array[:1].reshape(())):
            for drop in (True, False):
                with pytest.raises(ValueError, match="one-dimensional"):
                    xp.remove_outliers(
                        invalid,
                        drop=drop,
                        lower_bound=0,
                        upper_bound=None,
                        lower_inclusive=True,
                        upper_inclusive=None,
                    )


class TestOrderedOutlierBounds:
    FACTORIES = {
        "pandas": lambda data: pd.Series(data, dtype=pd.ArrowDtype(data.type)),
        "polars": pl.Series,
        "pyarrow": pa.array,
    }
    ORDERED_VALUES = {
        "timestamps": (
            pa.timestamp("ms", tz="UTC"),
            [datetime(2025, 1, day, tzinfo=UTC) for day in (1, 2, 3)],
        ),
        "durations": (pa.duration("ns"), [timedelta(seconds=n) for n in (1, 2, 3)]),
        "strings": (pa.string(), ["a", "m", "z"]),
    }

    @pytest.mark.parametrize("backend", FACTORIES)
    @pytest.mark.parametrize("case", ORDERED_VALUES)
    def test_remove_outliers_orders_scalar_bounds(
        self, backend: str, case: str
    ) -> None:
        dtype, values = self.ORDERED_VALUES[case]
        factory = self.FACTORIES[backend]
        data = pa.array([*values, None], type=dtype)
        array = factory(data)
        xp = array_namespace(array)
        lower_bound = data[1] if backend == "pyarrow" else values[1]
        upper_bound = data[2] if backend == "pyarrow" else values[2]
        remove = partial(
            xp.remove_outliers,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            lower_inclusive=True,
            upper_inclusive=False,
        )

        assert xp.array_equal(remove(array), xp.concat([array[1:2], array[3:]]))
        expected = factory(pa.array([None, values[1], None, None], type=dtype))
        assert xp.array_equal(remove(array, drop=False), expected)
