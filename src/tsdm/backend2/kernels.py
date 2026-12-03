# TODO: kernels we need:
# - where
# - nanmean, nanmax, nanmin, nanstd
# - clip
# - true_like, false_like
# - cast


__all__ = ["array_namespace"]

from typing import cast

import numpy as np
import pandas as pd
import torch

from . import (
    numpy as np_backend,
    pandas as pd_backend,
    torch as torch_backend,
)
from .abstract import ArrayNamespace


def array_namespace[A](x: A, /) -> ArrayNamespace[A]:
    if isinstance(x, np.ndarray):
        backend = np_backend
    elif isinstance(x, torch.Tensor):
        backend = torch_backend
    elif isinstance(x, pd.Series):
        backend = pd_backend
    else:
        raise TypeError(type(x))

    return cast("ArrayNamespace[A]", backend)
