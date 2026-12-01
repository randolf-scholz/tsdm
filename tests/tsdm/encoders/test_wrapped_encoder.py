r"""Tests for readiness and transform delegation in `WrappedEncoder`."""

from dataclasses import dataclass

import numpy as np
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from tsdm.encoders import WrappedEncoder


class OffsetEncoder:
    r"""An encoder with its own readiness check and no parameter mapping."""

    offset: float | None = None

    @property
    def requires_fit(self) -> bool:
        return self.offset is None

    def fit(self, value: float, /) -> None:
        self.offset = value

    def encode(self, value: float, /) -> float:
        assert self.offset is not None
        return value - self.offset

    def decode(self, value: float, /) -> float:
        assert self.offset is not None
        return value + self.offset


@dataclass(slots=True, frozen=True)
class StandardScalerAdapter:
    r"""Expose a scikit-learn scaler through the encoder interface for these tests."""

    estimator: StandardScaler

    @property
    def params(self) -> dict[str, object]:
        return self.estimator.get_params(deep=False)

    @property
    def requires_fit(self) -> bool:
        try:
            check_is_fitted(self.estimator)
        except NotFittedError:
            return True
        return False

    def fit(self, data: NDArray[np.float64], /) -> None:
        self.estimator.fit(data)

    def encode(self, data: NDArray[np.float64], /) -> NDArray[np.float64]:
        return self.estimator.transform(data)

    def decode(self, data: NDArray[np.float64], /) -> NDArray[np.float64]:
        return self.estimator.inverse_transform(data)


def test_wrapped_encoder_delegates_readiness_without_params() -> None:
    wrapped = WrappedEncoder(encoder=OffsetEncoder())

    assert wrapped.requires_fit
    wrapped.fit(2.0)
    assert not wrapped.requires_fit
    assert wrapped.encode(5.0) == 3.0
    assert wrapped.decode(3.0) == 5.0


def test_wrapped_sklearn_scaler() -> None:
    estimator = StandardScaler()
    wrapped = WrappedEncoder(encoder=StandardScalerAdapter(estimator))
    inverse = ~wrapped
    training_data = np.array([[1.0], [3.0]])
    data = np.array([[0.0], [4.0]])

    assert wrapped.requires_fit
    assert inverse.requires_fit
    assert wrapped.params == estimator.get_params(deep=False)
    wrapped.fit(training_data)
    assert not wrapped.requires_fit
    assert not inverse.requires_fit
    encoded = wrapped.encode(data)
    assert_allclose(encoded, [[-2.0], [2.0]])
    assert_allclose(wrapped.decode(encoded), data)


def test_wrapped_sklearn_scaler_follows_external_fit() -> None:
    estimator = StandardScaler()
    wrapped = WrappedEncoder(encoder=StandardScalerAdapter(estimator))

    assert wrapped.requires_fit
    estimator.fit(np.array([[1.0], [3.0]]))
    assert not wrapped.requires_fit
