r"""Check the dependencies between backend kernels."""

__all__ = [
    "TestExtraction",
    "TestKernelDependencies",
]

from graphlib import CycleError
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[3] / "scripts" / "kernel_graph.py"


def _load_script() -> ModuleType:
    spec = spec_from_file_location("kernel_graph", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kg = _load_script()
GRAPHS = {
    backend: kg.combine(kg.kernel_graph(modules), kg.PLANNED)
    for backend, modules in kg.BACKENDS.items()
}


class TestKernelDependencies:
    @pytest.mark.parametrize(
        ("backend", "kernel"),
        [(backend, kernel) for backend in GRAPHS for kernel in sorted(GRAPHS[backend])],
    )
    def test_kernel(self, backend: str, kernel: str) -> None:
        r"""Use only allowed kernels, and none that depend on this one."""
        graph = GRAPHS[backend]
        forbidden = sorted(kg.disallowed(graph, kernel))
        cycle = sorted(
            used for used in graph[kernel] if kernel in kg.dependencies(graph, used)
        )
        assert not forbidden, f"{kernel} must not use {forbidden}"
        assert not cycle, f"{kernel} is in a cycle through {cycle}"

    def test_common_order(self) -> None:
        r"""Allow a single implementation order for all backends."""
        graph = kg.combine(*GRAPHS.values())
        ordered = {kernel for group in kg.levels(graph) for kernel in group}
        assert ordered >= graph.keys()


class TestExtraction:
    COMMON = """
def helper(x):
    return x
"""
    KERNELS = """
from tsdm.backend2 import common
from .common import helper as renamed

base = abs

def _private(x):
    return [base(y) for y in x]

def shadowed(base):
    return base

def direct(x):
    return renamed(shadowed(x))

def indirect(x):
    return common.helper(_private(x))

def recursive(x):
    return recursive(x)
"""
    EXPECTED = {
        "base": set(),
        "shadowed": set(),
        "direct": {"shadowed"},
        "indirect": {"base"},
        "recursive": set(),
    }

    def test_dependencies(self, tmp_path: Path) -> None:
        r"""Look through helpers, and ignore parameters named like a kernel."""
        (tmp_path / "common.py").write_text(self.COMMON, encoding="utf-8")
        (tmp_path / "kernels.py").write_text(self.KERNELS, encoding="utf-8")
        assert kg.kernel_graph(["kernels"], root=tmp_path) == self.EXPECTED

    def test_cycle(self) -> None:
        r"""Report kernels that depend on each other."""
        graph = {"equal": {"asarray"}, "asarray": {"equal"}}
        with pytest.raises(CycleError):
            kg.levels(graph)

    def test_disallowed(self) -> None:
        r"""Report direct dependencies on later layers only."""
        graph = {
            "full_like": {"where"},
            "zeros_like": {"full_like"},
            "safe_asarray": {"asarray", "isclose"},
            "not_equal": {"equal"},
        }
        actual = {kernel: kg.disallowed(graph, kernel) for kernel in graph}
        expected = {
            "full_like": {"where"},
            "zeros_like": set(),
            "safe_asarray": {"isclose"},
            "not_equal": set(),
        }
        assert actual == expected
