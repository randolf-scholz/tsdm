r"""Print the order in which to implement the kernels of `tsdm.backend2`.

Parses the kernel modules without importing them and sorts the kernels so that
each one comes after the kernels it uses. Private functions and the helpers in
`backend2/common.py` are folded into the kernels that call them.

The analysis follows references to module-level names, including `module.name`.
It does not see native operations or namespaces passed as arguments (`xp.where`).

Usage:
    uv run python scripts/kernel_graph.py            # all backends
    uv run python scripts/kernel_graph.py polars     # a single backend
    uv run python scripts/kernel_graph.py combined --dot | dot -Tsvg > graph.svg
"""
# ruff: file-ignore[INP001]

__all__ = [
    "BACKENDS",
    "LAYERS",
    "PLANNED",
    "Graph",
    "combine",
    "dependencies",
    "disallowed",
    "kernel_graph",
    "levels",
    "to_dot",
]

import argparse
import ast
import symtable
from collections.abc import Iterable, Mapping, Set as AbstractSet
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

type Graph = dict[str, set[str]]
r"""Maps each kernel to the kernels it uses."""
type Node = tuple[str, str]
r"""A module, relative to the root package, and a name defined in it."""

ROOT = Path(__file__).parents[1] / "src" / "tsdm" / "backend2"
PACKAGE = "tsdm.backend2"
HELPER_MODULE = "common"

_PANDAS = ("pandas.common", "pandas.shared_kernels", "pandas.reductions")
BACKENDS: dict[str, tuple[str, ...]] = {
    "numpy": ("numpy.data_types", "numpy.kernels", "numpy.reductions"),
    "torch": ("torch.data_types", "torch.kernels", "torch.reductions"),
    "polars": ("polars.data_types", "polars.kernels", "polars.reductions"),
    "pyarrow": ("pyarrow.data_types", "pyarrow.kernels", "pyarrow.reductions"),
    "pandas.numpy": (
        *_PANDAS,
        "pandas.numpy.data_types",
        "pandas.numpy.kernels",
    ),
    "pandas.numpy_nullable": (
        *_PANDAS,
        "pandas.numpy_nullable.data_types",
        "pandas.numpy_nullable.kernels",
    ),
    "pandas.pyarrow": (
        *_PANDAS,
        "pandas.pyarrow.data_types",
        "pandas.pyarrow.kernels",
    ),
}
r"""The modules that define the kernels of each backend."""

LAYERS: tuple[frozenset[str], ...] = (
    # validate conversions
    frozenset({"array_allclose", "array_equal", "safe_asarray", "safe_cast"}),
    # convert scalar operands to arrays
    frozenset({"as_array_like"}),
    # accept scalar operands
    frozenset({
        "allclose",
        "between",
        "clip",
        "equal",
        "isclose",
        "masked_replace",
        "maximum",
        "minimum",
        "not_equal",
        "outside",
        "where",
    }),
)
r"""Groups of kernels that may only use their own group, earlier groups, and
kernels that are not listed. Unlisted kernels may only use each other."""

PLANNED: Graph = {
    "array_allclose": {"is_null", "isnan"},
    "safe_asarray": {"array_allclose", "array_equal", "asarray"},
    "as_array_like": {"asarray", "astype", "result_type", "safe_asarray"},
    "allclose": {"array_allclose", "as_array_like", "broadcast_arrays"},
    "between": {"as_array_like", "broadcast_arrays"},
    "clip": {"as_array_like", "broadcast_arrays"},
    "equal": {"as_array_like", "broadcast_arrays"},
    "isclose": {"as_array_like", "broadcast_arrays"},
    "maximum": {"as_array_like", "broadcast_arrays"},
    "minimum": {"as_array_like", "broadcast_arrays"},
    "outside": {"as_array_like", "broadcast_arrays"},
    "where": {"as_array_like", "broadcast_arrays"},
}
r"""Dependencies the code does not have yet. Remove entries once it does."""


def _global_names(table: symtable.SymbolTable, /) -> set[str]:
    r"""Collect the global names used in a scope, excluding shadowed ones."""
    names = {s.get_name() for s in table.get_symbols() if s.is_global()}
    return names.union(*(_global_names(child) for child in table.get_children()))


def _imports(tree: ast.Module, module: str, /) -> dict[str, Node]:
    r"""Map names imported from the root package to their origin."""
    parents = f"{PACKAGE}.{module}".split(".")
    result: dict[str, Node] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        prefix = parents[: -node.level] if node.level else []
        origin = ".".join([*prefix, *filter(None, [node.module])])
        if origin == PACKAGE or origin.startswith(f"{PACKAGE}."):
            source = origin.removeprefix(PACKAGE).removeprefix(".")
            result |= {a.asname or a.name: (source, a.name) for a in node.names}
    return result


def _references(module: str, root: Path, /) -> dict[Node, set[Node]]:
    r"""Map each function and variable of a module to the names it may refer to."""
    path = root.joinpath(*module.split(".")).with_suffix(".py")
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = _imports(tree, module)

    scopes: dict[str, set[str]] = {}
    for table in symtable.symtable(source, str(path), "exec").get_children():
        scopes.setdefault(table.get_name(), set()).update(_global_names(table))

    result: dict[Node, set[Node]] = {}
    for statement in tree.body:
        match statement:
            case ast.FunctionDef(name=name):
                used = scopes[name]
            case (
                ast.Assign(targets=[ast.Name(id=name)], value=value)
                | ast.AnnAssign(target=ast.Name(id=name), value=value)
            ) if name != "__all__" and value is not None:
                used = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
            case _:
                continue

        references = result.setdefault((module, name), set())
        references |= {imports.get(n, (module, n)) for n in used}
        # resolve `module.name` for imported modules
        references |= {
            (".".join(filter(None, imports[n.value.id])), n.attr)
            for n in ast.walk(statement)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id in used & imports.keys()
        }
    return result


def kernel_graph(modules: Iterable[str], /, *, root: Path = ROOT) -> Graph:
    r"""Extract the dependencies between the kernels defined in the given modules.

    Definitions of the same kernel in several modules are merged. Direct and
    indirect recursion through helpers is ignored.
    """
    references = {
        node: used
        for module in (HELPER_MODULE, *modules)
        for node, used in _references(module, root).items()
    }

    def is_helper(node: Node, /) -> bool:
        module, name = node
        return module == HELPER_MODULE or name.startswith("_")

    def used_kernels(node: Node, seen: set[Node], /) -> set[str]:
        r"""Find the kernels used by a node, looking through helpers."""
        new = (references[node] & references.keys()) - seen
        seen |= new
        kernels = {name for module, name in new if not is_helper((module, name))}
        helpers = [n for n in new if is_helper(n)]
        return kernels.union(*(used_kernels(n, seen) for n in helpers))

    graph: Graph = {}
    for node in references:
        if not is_helper(node):
            _, name = node
            graph.setdefault(name, set()).update(used_kernels(node, set()) - {name})
    return graph


def combine(*graphs: Mapping[str, AbstractSet[str]]) -> Graph:
    r"""Merge the dependencies of several graphs."""
    result: Graph = {}
    for graph in graphs:
        for name, used in graph.items():
            result.setdefault(name, set()).update(used)
    return result


def dependencies(graph: Mapping[str, AbstractSet[str]], name: str, /) -> set[str]:
    r"""Return all direct and indirect dependencies of a kernel."""
    result: set[str] = set()
    stack = [name]
    while stack:
        new = graph.get(stack.pop(), set()) - result
        result |= new
        stack.extend(new)
    return result


def disallowed(graph: Mapping[str, AbstractSet[str]], name: str, /) -> set[str]:
    r"""Return the direct dependencies of a kernel that belong to a later layer.

    If this is empty for every kernel, indirect dependencies respect the layers too.
    """
    layer = {kernel: i for i, group in enumerate(LAYERS, 1) for kernel in group}
    return {used for used in graph[name] if layer.get(used, 0) > layer.get(name, 0)}


def levels(graph: Mapping[str, AbstractSet[str]], /) -> list[list[str]]:
    r"""Group kernels so that each one only uses kernels from earlier groups.

    Raises:
        CycleError: If kernels depend on each other.
    """
    sorter = TopologicalSorter(graph)
    sorter.prepare()
    result: list[list[str]] = []
    while sorter.is_active():
        ready = sorter.get_ready()
        result.append(sorted(ready))
        sorter.done(*ready)
    return result


def to_dot(graph: Mapping[str, AbstractSet[str]], /) -> str:
    r"""Render the graph in Graphviz DOT format, with edges to the dependencies."""
    nodes = sorted(graph.keys() | set().union(*graph.values()))
    edges = sorted((name, dep) for name, used in graph.items() for dep in used)
    lines = [f'  "{n}";' for n in nodes] + [f'  "{a}" -> "{b}";' for a, b in edges]
    return "\n".join(["digraph kernels {", "  rankdir=BT;", *lines, "}"])


def main() -> None:
    r"""Print the implementation order, or the graph in DOT format."""
    parser = argparse.ArgumentParser(
        description="Order backend2 kernels by dependency."
    )
    parser.add_argument("backend", nargs="?", choices=[*BACKENDS, "combined"])
    parser.add_argument("--dot", action="store_true", help="print Graphviz DOT")
    parser.add_argument(
        "--no-planned", action="store_true", help="only use dependencies in the code"
    )
    args = parser.parse_args()
    if args.dot and args.backend is None:
        parser.error("--dot requires a backend or 'combined'")

    graphs = {name: kernel_graph(modules) for name, modules in BACKENDS.items()}
    graphs["combined"] = combine(*graphs.values())
    planned = {} if args.no_planned else PLANNED

    for name in graphs if args.backend is None else [args.backend]:
        graph = combine(graphs[name], planned)
        if args.dot:
            print(to_dot(graph))
            continue
        print(f"\n{name}")
        try:
            groups = levels(graph)
        except CycleError as exc:
            # graphlib lists each kernel before the one that uses it.
            raise SystemExit(f"  cycle: {' → '.join(reversed(exc.args[1]))}") from None
        for level, kernels in enumerate(groups):
            print(f"  {level}: {', '.join(kernels)}")


if __name__ == "__main__":
    main()
