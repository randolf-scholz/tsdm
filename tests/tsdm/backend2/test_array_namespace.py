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
import pandas as pd
import pytest
import torch

import tsdm.backend2 as B
from tsdm.backend2 import array_namespace

from .fixtures import ARRAY_SAMPLES, FLOAT_SAMPLES
from .namespaces import BACKENDS, Backend


class TestImport:
    BACKEND_DEPENDENCIES = {
        Backend.numpy: {"numpy"},
        # pandas uses NumPy and exposes Arrow dtypes.
        Backend.pandas_arrow: {"pandas", "numpy", "pyarrow"},
        Backend.pandas_numpy: {"pandas", "numpy", "pyarrow"},
        Backend.polars: {"polars"},
        Backend.pyarrow: {"pyarrow", "numpy"},
        Backend.torch: {"torch", "numpy"},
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
    def test_backend_import(self, backend: Backend) -> None:
        r"""Import the backend's library and keep unrelated libraries unloaded."""
        deps = self.BACKEND_DEPENDENCIES[backend]
        namespace = BACKENDS[backend]
        assert isinstance(namespace, ModuleType)
        script = f"""
            import sys
            import {namespace.__name__}

            assert all(lib in sys.modules for lib in {deps})
            assert not any(lib in sys.modules for lib in {self.LIBS - deps})
            """
        subprocess.run([sys.executable, "-I", "-c", dedent(script)], check=True)


class TestArrayNamespace:
    PANDAS_NAMESPACES = {
        "int32": B.pandas.numpy,
        "Int32": B.pandas.numpy,
        "int32[pyarrow]": B.pandas.arrow,
        "string[python]": B.pandas.numpy,
        "string[pyarrow]": B.pandas.arrow,
    }

    @pytest.mark.parametrize("case", FLOAT_SAMPLES)
    def test_homogeneous_nested_arrays(self, case: Backend) -> None:
        array = FLOAT_SAMPLES[case]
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

    @pytest.mark.parametrize("dtype", PANDAS_NAMESPACES)
    def test_pandas_dispatch_uses_value_storage(self, dtype: str) -> None:
        r"""Dispatch from the Series dtype even when the index uses other storage."""
        index = pd.Index(
            [0, 1], dtype="int64[pyarrow]" if dtype == "int32" else "int64"
        )
        series = pd.Series([1, 2], dtype=dtype, index=index)
        assert array_namespace(series) is self.PANDAS_NAMESPACES[dtype]

    def test_rejects_object_dtype_pandas_series(self) -> None:
        series = pd.Series([1], dtype=object)
        with pytest.raises(TypeError, match="pandas Series with object dtype"):
            array_namespace(series)

        data = {"series": (pd.Series([2], dtype="int64"), series)}
        with pytest.raises(TypeError, match="pandas Series with object dtype"):
            array_namespace(data)

    def test_mixed_pandas_namespaces(self) -> None:
        numpy = pd.Series([1], dtype="int32")
        nullable = pd.Series([2], dtype="Int32")
        arrow = pd.Series([3], dtype="int32[pyarrow]")
        assert array_namespace((numpy, nullable)) is B.pandas.numpy
        with pytest.raises(TypeError, match=r"^Multiple namespaces for array inputs"):
            array_namespace({"series": (numpy, arrow)})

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


@pytest.mark.parametrize("backend", ARRAY_SAMPLES)
def test_pickle(backend: Backend) -> None:
    namespace = array_namespace(ARRAY_SAMPLES[backend]["i64"])
    assert isinstance(namespace, ModuleType)
    assert namespace is BACKENDS[backend]
    obj = HoldsNamespace(namespace)

    restored = pickle.loads(pickle.dumps(obj))

    assert restored.xp is namespace
