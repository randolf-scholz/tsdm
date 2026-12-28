r"""Prepare Zensical sources: stage content and assets, and generate API Markdown."""
# ruff: noqa: INP001

import ast
import operator
import posixpath
import shutil
import sys
import tomllib
from collections.abc import (
    Callable,
    Collection,
    Iterator,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import griffe

DOCS_DIR = Path(__file__).resolve().parent
SOURCE_DIR = DOCS_DIR.parent / "src"
REFERENCE_DIR = Path("reference")
REFERENCE_INDEX = REFERENCE_DIR / "index.md"
type NavigationTree = dict[str, str | NavigationTree]
type VersionTuple = tuple[object, ...]
type GuardValue = bool | VersionTuple

VERSION_COMPARISONS: Mapping[
    type[ast.cmpop], Callable[[VersionTuple, VersionTuple], bool]
] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class Navigation:
    r"""Build a literate navigation file from assigned page paths."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, ...], str] = {}

    def __setitem__(self, parts: tuple[str, ...], path: str) -> None:
        self.entries[parts] = path

    def build_literate_nav(self) -> list[str]:
        tree: NavigationTree = {}
        for parts, path in self.entries.items():
            current = tree
            for part in parts:
                child = current.setdefault(part, {})
                assert isinstance(child, dict)
                current = child
            current["__path__"] = path

        return self.render(tree)

    def render(self, nodes: NavigationTree, level: int = 0) -> list[str]:
        lines: list[str] = []
        for name, node in nodes.items():
            if name == "__path__":
                continue
            assert isinstance(node, dict)
            path = node.get("__path__")
            label = f"[{name}]({path})" if isinstance(path, str) else name
            lines.append(f"{'    ' * level}- {label}\n")
            lines.extend(self.render(node, level + 1))
        return lines


@dataclass(frozen=True)
class Module:
    r"""Source and public API metadata for one Python module."""

    identifier: str
    doc_path: Path
    exports: Sequence[str]
    is_package: bool
    kinds: Mapping[str, str]
    nodes: Sequence[ast.stmt]


def write_page(
    identifier: str,
    doc_path: Path,
    *,
    output_dir: Path,
    nav_parts: tuple[str, ...],
    symbol_type: str,
    members: Sequence[str] = (),
    nav: Navigation,
    documented_identifiers: set[str],
) -> None:
    r"""Create an API page and navigation entry; empty `members` omit the override."""
    # Overload declarations share an identifier and must produce only one page.
    if identifier in documented_identifiers:
        return

    documented_identifiers.add(identifier)
    nav[nav_parts] = doc_path.relative_to(REFERENCE_DIR).as_posix()
    output_path = output_dir / doc_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        title = identifier.rsplit(".", 1)[-1]
        file.write(
            f"---\ntitle: {title}\nsymbol_type: {symbol_type}\n---\n\n"
            f"::: {identifier}\n"
        )
        if members:
            file.write(
                "    options:\n      members:\n"
                + "".join(f"        - {name!r}\n" for name in members)
            )


def get_exports(nodes: Sequence[ast.stmt]) -> list[str]:
    r"""Return the names declared by a literal module `__all__`."""
    for node in nodes:
        match node:
            case ast.Assign(targets=targets, value=value) if any(
                isinstance(target, ast.Name) and target.id == "__all__"
                for target in targets
            ):
                try:
                    names = ast.literal_eval(value)
                except ValueError:
                    return []
                return [name for name in names if isinstance(name, str)]
            case _:
                continue
    return []


def get_kinds(nodes: Sequence[ast.stmt], exports: Collection[str]) -> dict[str, str]:
    r"""Classify directly declared public classes, functions, and constants."""
    kinds: dict[str, str] = {}
    for node in nodes:
        match node:
            case ast.ClassDef(name=name) if not name.startswith("_"):
                kinds[name] = "classes"

            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if (
                not name.startswith("_")
            ):
                kinds[name] = "functions"

            case ast.Assign(targets=targets):
                names = [
                    target.id for target in targets if isinstance(target, ast.Name)
                ]
                for name in names:
                    if name in exports or (not name.startswith("_") and name.isupper()):
                        kinds[name] = "constants"

            case (
                ast.AnnAssign(target=ast.Name(id=name))
                | ast.TypeAlias(name=ast.Name(id=name))
            ):
                if name in exports or (not name.startswith("_") and name.isupper()):
                    kinds[name] = "constants"
            case _:
                continue
    return kinds


def get_class_members(nodes: Sequence[ast.stmt]) -> list[str]:
    r"""Return distinct public methods and attributes in declaration order."""
    members: list[str] = []
    for node in nodes:
        match node:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                if name == "__init__" or not name.startswith("_"):
                    members.append(name)
            case ast.Assign(targets=targets):
                members.extend(
                    target.id
                    for target in targets
                    if isinstance(target, ast.Name) and not target.id.startswith("_")
                )
            case ast.AnnAssign(target=ast.Name(id=name)) | ast.ClassDef(name=name):
                if not name.startswith("_"):
                    members.append(name)
            case _:
                continue
    return list(dict.fromkeys(members))


def evaluate_version_guard(
    test: ast.Compare, bindings: Mapping[str, GuardValue], /
) -> bool | None:
    r"""Evaluate a literal version comparison when its operands are known."""
    operands = [test.left, *test.comparators]
    if all(isinstance(operand, ast.Tuple) for operand in operands):
        return None
    if any(type(op) not in VERSION_COMPARISONS for op in test.ops):
        return None

    values: list[VersionTuple] = []
    try:
        for operand in operands:
            value = (
                ast.literal_eval(operand)
                if isinstance(operand, ast.Tuple)
                else bindings.get(ast.unparse(operand))
            )
            if not isinstance(value, tuple):
                return None
            values.append(value)
        return all(
            VERSION_COMPARISONS[type(op)](left, right)
            for left, op, right in zip(values[:-1], test.ops, values[1:], strict=True)
        )
    except TypeError, ValueError:
        return None


def get_runtime_nodes(
    nodes: Sequence[ast.stmt], /, *, keep_type_checking: bool = False
) -> list[ast.stmt]:
    r"""Resolve module-level guards, optionally preserving typing declarations."""
    constants: dict[str, dict[str, GuardValue]] = {
        "typing": {"TYPE_CHECKING": False},
        "typing_extensions": {"TYPE_CHECKING": False},
        "sys": {"version_info": tuple(sys.version_info)},
    }
    bindings: dict[str, GuardValue] = {}

    def visit(statements: Sequence[ast.stmt], /) -> Iterator[ast.stmt]:
        for node in statements:
            match node:
                case ast.Import(names=names):
                    bindings.update(
                        (f"{alias.asname or alias.name}.{name}", value)
                        for alias in names
                        for name, value in constants.get(alias.name, {}).items()
                    )
                case ast.ImportFrom(module=str(module), names=names, level=0):
                    exports = constants.get(module, {})
                    bindings.update(
                        (alias.asname or alias.name, exports[alias.name])
                        for alias in names
                        if alias.name in exports
                    )
                case ast.If(test=test):
                    negated = False
                    while isinstance(test, ast.UnaryOp) and isinstance(
                        test.op, ast.Not
                    ):
                        test = test.operand
                        negated = not negated
                    is_version_check = isinstance(test, ast.Compare)
                    result = (
                        evaluate_version_guard(test, bindings)
                        if isinstance(test, ast.Compare)
                        else bindings.get(ast.unparse(test))
                    )
                    if isinstance(result, bool):
                        branch = node.body if result != negated else node.orelse
                        if keep_type_checking and not is_version_check:
                            branch[:] = visit(branch)
                        else:
                            yield from visit(branch)
                            continue
                case _:
                    pass
            yield node

    return list(visit(nodes))


class ResolveVersionGuards(griffe.Extension):
    r"""Select the same version-specific definitions in Griffe and page discovery."""

    def on_module_node(self, *, node: object, **_kwargs: object) -> None:
        r"""Resolve version guards before Griffe visits the module declarations."""
        if isinstance(node, ast.Module):
            node.body = get_runtime_nodes(node.body, keep_type_checking=True)


def get_modules(source_dir: Path, /) -> dict[str, Module]:
    r"""Discover public modules, excluding private paths and `__main__` scripts."""
    modules: dict[str, Module] = {}
    for source_path in sorted(source_dir.rglob("*.py")):
        module_parts = source_path.relative_to(source_dir).with_suffix("").parts

        # Package __init__.py files represent their containing package.
        is_package = module_parts[-1] == "__init__"
        if is_package:
            module_parts = module_parts[:-1]

        if not module_parts or any(part.startswith("_") for part in module_parts):
            continue

        # Inspect source without importing modules or running their initialization.
        identifier = ".".join(module_parts)
        source = source_path.read_text(encoding="utf-8")
        nodes = get_runtime_nodes(ast.parse(source, filename=str(source_path)).body)
        exports = get_exports(nodes)
        modules[identifier] = Module(
            identifier=identifier,
            doc_path=REFERENCE_DIR.joinpath(*module_parts, "index.md"),
            exports=exports,
            is_package=is_package,
            kinds=get_kinds(nodes, exports),
            nodes=nodes,
        )
    return modules


def get_page_paths(modules: Mapping[str, Module], /) -> dict[str, Path]:
    r"""Map declared classes and functions to their generated documentation paths."""
    page_paths: dict[str, Path] = {}
    for module in modules.values():
        for name, kind in module.kinds.items():
            match kind:
                case "classes":
                    path = module.doc_path.parent / name / "index.md"
                case "functions":
                    path = module.doc_path.parent / f"{name}.md"
                case _:
                    continue
            page_paths[f"{module.identifier}.{name}"] = path
    return page_paths


def get_imports(module: Module) -> dict[str, str]:
    r"""Return fully-qualified targets for names imported by a module."""
    package_parts = module.identifier.split(".")
    if not module.is_package:
        package_parts = package_parts[:-1]

    imports: dict[str, str] = {}
    for node in module.nodes:
        if not isinstance(node, ast.ImportFrom):
            continue

        target_parts = package_parts[: len(package_parts) - node.level + 1]
        if node.module:
            target_parts.extend(node.module.split("."))

        target_module = ".".join(target_parts)
        for alias in node.names:
            if alias.name != "*":
                imports[alias.asname or alias.name] = f"{target_module}.{alias.name}"
    return imports


def get_target(
    module: Module,
    name: str,
    *,
    modules: Mapping[str, Module],
    page_paths: Mapping[str, Path],
    seen: AbstractSet[str] = frozenset(),
) -> str | None:
    r"""Resolve a canonical identifier without mutating `seen`; return `None` on cycles."""
    identifier = f"{module.identifier}.{name}"
    if identifier in page_paths:
        return identifier

    if identifier in seen:
        return None

    # Follow re-exports until a declaration or an import cycle is reached.
    target = get_imports(module).get(name)
    if target is None:
        return None
    if target in page_paths:
        return target

    target_module, _, target_name = target.rpartition(".")
    if target_module in modules:
        return get_target(
            modules[target_module],
            target_name,
            modules=modules,
            page_paths=page_paths,
            seen=seen | {identifier},
        )
    return None


def get_relative_path(source: Path, target: Path) -> str:
    r"""Return the relative path from one generated document to another."""
    return posixpath.relpath(target.as_posix(), start=source.parent.as_posix())


def write_contents(
    module: Module,
    file: TextIO,
    *,
    modules: Mapping[str, Module],
    page_paths: Mapping[str, Path],
) -> None:
    r"""Write a module's public API overview and constants documentation."""
    categories = {"classes": [], "functions": [], "submodules": [], "constants": []}
    # Prefer explicit exports; otherwise use public declarations in source order.
    names = module.exports or list(module.kinds)
    for name in names:
        target = get_target(module, name, modules=modules, page_paths=page_paths)
        if name in module.kinds:
            kind = module.kinds[name]
        elif target is not None:
            target_module, _, target_name = target.rpartition(".")
            kind = modules[target_module].kinds[target_name]
        else:
            kind = "constants"

        if target is None:
            entry = f"`{name}`"
        else:
            path = get_relative_path(module.doc_path, page_paths[target])
            entry = f"[{name}]({path})"

        categories[kind].append(entry)

    # Include immediate child modules even when they are absent from __all__.
    for identifier, submodule in modules.items():
        parent, _, name = identifier.rpartition(".")
        if parent == module.identifier:
            path = get_relative_path(module.doc_path, submodule.doc_path)
            categories["submodules"].append(f"[{name}]({path})")

    if not any(categories.values()):
        return

    file.write("\n## Contents\n")
    for heading, entries in categories.items():
        if entries:
            file.write(
                f"\n### {heading.title()}\n\n"
                + "".join(f"- {entry}\n" for entry in entries)
            )

    # Constants stay on the module page rather than receiving individual pages.
    constants = [name for name, kind in module.kinds.items() if kind == "constants"]
    if constants:
        file.write(
            "\n## Constants\n\n"
            f"::: {module.identifier}\n"
            "    options:\n"
            "      heading_level: 3\n"
            "      show_docstring_description: false\n"
            "      show_root_heading: false\n"
            "      show_root_toc_entry: false\n"
            "      members:\n" + "".join(f"        - {name!r}\n" for name in constants)
        )


def document_module_definitions(
    module: Module,
    *,
    output_dir: Path,
    page_paths: Mapping[str, Path],
    nav: Navigation,
    documented_identifiers: set[str],
) -> None:
    r"""Create pages for public module-level classes and functions."""
    positions = {name: index for index, name in enumerate(module.exports)}
    defs = [
        node
        for node in module.nodes
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and not node.name.startswith("_")
    ]

    # Stable sorting keeps definitions absent from __all__ in source order.
    for node in sorted(defs, key=lambda n: positions.get(n.name, len(positions))):
        match node:
            case ast.ClassDef(body=body):
                symbol_type = "class"
                members = get_class_members(body)
            case _:
                symbol_type = "function"
                members = ()
        identifier = f"{module.identifier}.{node.name}"
        write_page(
            identifier,
            page_paths[identifier],
            output_dir=output_dir,
            nav_parts=(*module.identifier.split("."), node.name),
            symbol_type=symbol_type,
            members=members,
            nav=nav,
            documented_identifiers=documented_identifiers,
        )


def main() -> None:
    r"""Stage authored Markdown and assets, then generate the public API pages."""
    with (DOCS_DIR / "zensical.toml").open("rb") as file:
        config = tomllib.load(file)
    staging_dir = DOCS_DIR / config["project"]["docs_dir"]

    # Recreate staged sources so deleted pages and assets cannot survive a rebuild.
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    # Follow symlinks so shared documents and assets become ordinary staged files.
    shutil.copytree(DOCS_DIR / "content", staging_dir)

    # Publish static files; HTML templates are loaded directly by Zensical.
    shutil.copytree(DOCS_DIR / "static", staging_dir / "static")

    # Discover all targets before writing pages so forward references can resolve.
    modules = get_modules(SOURCE_DIR)
    page_paths = get_page_paths(modules)
    nav = Navigation()
    documented_identifiers: set[str] = set()

    # Generate each module's overview, then its class and function pages.
    for module in modules.values():
        write_page(
            module.identifier,
            module.doc_path,
            output_dir=staging_dir,
            nav_parts=tuple(module.identifier.split(".")),
            symbol_type="module",
            nav=nav,
            documented_identifiers=documented_identifiers,
        )
        with (staging_dir / module.doc_path).open("a", encoding="utf-8") as file:
            write_contents(module, file, modules=modules, page_paths=page_paths)
        document_module_definitions(
            module,
            output_dir=staging_dir,
            page_paths=page_paths,
            nav=nav,
            documented_identifiers=documented_identifiers,
        )

    # The reference landing page lists only top-level packages.
    (staging_dir / REFERENCE_DIR).mkdir(parents=True, exist_ok=True)
    with (staging_dir / REFERENCE_INDEX).open("w", encoding="utf-8") as file:
        file.write("# API reference\n\n## Packages\n\n")
        for module in modules.values():
            if "." not in module.identifier:
                path = get_relative_path(REFERENCE_INDEX, module.doc_path)
                file.write(f"- [{module.identifier}]({path})\n")

    # Literate navigation mirrors the generated page hierarchy.
    summary_file = staging_dir / REFERENCE_DIR / "SUMMARY.md"
    with summary_file.open("w", encoding="utf-8") as file:
        file.write("- [API reference](index.md)\n" + "".join(nav.build_literate_nav()))


if __name__ == "__main__":
    main()
