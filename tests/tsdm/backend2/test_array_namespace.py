__all__ = [
    "TestArrayNamespace",
    "TestImport",
    "test_pickle",
]

import pickle
import subprocess
import sys
from textwrap import dedent
from types import ModuleType

import numpy as np
import pytest
import torch

import tsdm.backend2 as B
from tsdm.backend2 import array_namespace

from .fixtures import ARRAY_FACTORIES, STANDARD_FLOAT_DATA


class TestImport:
    BACKEND_DEPENDENCIES = {
        B.numpy.__name__: {"numpy"},
        # pandas uses NumPy and exposes Arrow dtypes.
        B.pandas.__name__: {"pandas", "numpy", "pyarrow"},
        B.polars.__name__: {"polars"},
        B.pyarrow.__name__: {"pyarrow", "numpy"},
        B.torch.__name__: {"torch", "numpy"},
    }
    LIBS = frozenset(*deps for deps in BACKEND_DEPENDENCIES.values())  # pyrefly: ignore[not-a-type]

    def test_lazy_imports(self) -> None:
        r"""Ensure actual backends are not imported."""
        script = f"""
            import sys
            import {B.__name__}

            assert {B.__name__!r} in sys.modules
            assert not any(lib in sys.modules for lib in {self.LIBS})
            """
        subprocess.run([sys.executable, "-I", "-c", dedent(script)], check=True)

    @pytest.mark.parametrize("backend", BACKEND_DEPENDENCIES)
    def test_backend_import(self, backend: str) -> None:
        r"""Import the backend's library and keep unrelated libraries unloaded."""
        deps = self.BACKEND_DEPENDENCIES[backend]
        script = f"""
            import sys
            import {backend}

            assert all(lib in sys.modules for lib in {deps})
            assert not any(lib in sys.modules for lib in {self.LIBS - deps})
            """
        subprocess.run([sys.executable, "-I", "-c", dedent(script)], check=True)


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
