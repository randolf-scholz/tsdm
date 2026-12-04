import pickle
from types import ModuleType

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
import torch

from tsdm.backend2 import array_namespace

ARRAYS = {
    "numpy": np.array([1]),
    "pandas": pd.Series([1]),
    "polars": pl.Series([1]),
    "pyarrow": pa.array([1]),
    "torch": torch.tensor([1]),
}


class HoldsNamespace:
    def __init__(self, namespace: ModuleType, /) -> None:
        self.xp = namespace


@pytest.mark.parametrize("backend", ARRAYS)
def test_pickle(backend: str) -> None:
    namespace = array_namespace(ARRAYS[backend])
    obj = HoldsNamespace(namespace)

    restored = pickle.loads(pickle.dumps(obj))

    assert restored.xp is namespace
