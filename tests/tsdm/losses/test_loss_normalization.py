r"""Test loss function normalization."""

import pytest
import torch

from tsdm.losses import BaseLoss, pointwise

BATCH_SHAPES = [
    (),
    (1,),
    (128,),
    (8, 16),
]
CHANNEL_SHAPES = [
    (64,),
    (5, 16),
]
TIME_SHAPES = [(1,), (32,)]


@pytest.mark.parametrize(
    ("loss", "expected"),
    [
        (pointwise.MAE_Loss, 2.0),
        (pointwise.MSE_Loss, 4.0),
        (pointwise.RMSE_Loss, 2.0),
    ],
)
@pytest.mark.parametrize("channel_shape", CHANNEL_SHAPES, ids=lambda cs: f"{cs=}")
@pytest.mark.parametrize("batch_shape", BATCH_SHAPES, ids=lambda bs: f"{bs=}")
def test_loss_normalization(
    loss: type[BaseLoss],
    expected: float,
    batch_shape: tuple[int, ...],
    channel_shape: tuple[int, ...],
) -> None:
    r"""Test whether the modular losses are normalized."""
    loss_func = loss(scaled=True)
    shape = batch_shape + channel_shape

    targets = torch.ones(shape)
    predictions = torch.full(shape, 3.0)
    result = loss_func(predictions=predictions, targets=targets)

    assert result.item() == pytest.approx(expected)
