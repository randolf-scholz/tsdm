__all__ = [
    "TestArrayNamespace",
    "test_lazy_imports",
    "test_pickle",
]

import pickle
import subprocess
import sys
from types import ModuleType

import numpy as np
import pytest
import torch

from tsdm.backend2 import array_namespace

from .fixtures import ARRAY_FACTORIES, STANDARD_FLOAT_DATA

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


class TestArrayNamespace:
    @pytest.mark.parametrize("case", ARRAY_FACTORIES)
    def test_homogeneous_nested_arrays(self, case: str) -> None:
        array = ARRAY_FACTORIES[case](STANDARD_FLOAT_DATA)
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


class HoldsNamespace:
    def __init__(self, namespace: ModuleType, /) -> None:
        self.xp = namespace


@pytest.mark.parametrize("backend", ARRAY_FACTORIES)
def test_pickle(backend: str) -> None:
    namespace = array_namespace(ARRAY_FACTORIES[backend]([1]))
    obj = HoldsNamespace(namespace)

    restored = pickle.loads(pickle.dumps(obj))

    assert restored.xp is namespace
