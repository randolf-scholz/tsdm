r"""Runtime helpers for type annotations and protocols."""

__all__ = [
    "get_return_typehint",
    "implements",
    "is_classvar",
    "protocol_exclude",
]

import inspect
from collections.abc import Callable
from types import GenericAlias
from typing import (
    Any,
    ClassVar,
    ForwardRef,
    TypeForm,
    _ProtocolMeta as ProtocolMeta,
    get_origin,
    is_protocol,
)


def is_classvar(tp: TypeForm, /) -> bool:
    r"""Check if the type annotation is a ClassVar."""
    if tp is ClassVar:
        return True
    if isinstance(tp, str | ForwardRef):
        # TODO: add support for ForwardRef
        raise NotImplementedError("ForwardRef / string annotation is not supported.")
    if (origin := getattr(tp, "__origin__", None)) is not None:
        return is_classvar(origin)
    return False


def get_return_typehint(func: Callable, /) -> Any:
    r"""Return a function's return annotation for display.

    Return `"Unknown"` when no annotation is present and the type's name when
    the annotation is a type. Other annotations are returned unchanged.
    """
    sig = inspect.signature(func)
    ann = sig.return_annotation

    match ann:
        case sig.empty:
            return "Unknown"
        case type():
            return ann.__name__
        case _:
            return ann


def implements[T](cls: type[T], /, *protos: type | GenericAlias) -> type[T]:
    r"""Check a class against runtime-checkable protocols and return the class.

    Parameterized generic aliases are checked using their origin. Protocols
    without runtime checking enabled are accepted without a subclass check.

    Args:
        cls: Class to check.
        *protos: Protocol types or parameterized generic aliases to check against.

    Returns:
        The input class, unchanged.

    Raises:
        TypeError: If an argument in `protos` is not a protocol, or if a protocol
            does not support `issubclass` checks.
        AssertionError: If `cls` fails a runtime subclass check. These assertions
            are skipped when Python is run with optimization enabled.
    """
    for proto in protos:
        if isinstance(proto, GenericAlias):
            proto = get_origin(proto)  # ruff: ignore[PLW2901]

        if not (isinstance(proto, type) and is_protocol(proto)):
            raise TypeError(f"{proto=} is not a protocol type.")

        if bool(getattr(proto, "_is_runtime_protocol", False)):
            assert issubclass(cls, proto)

    return cls


class protocol_exclude(ProtocolMeta):
    r"""Exclude types from runtime protocol checks via the `excluded` class keyword.

    Subclasses inherit the exclusions of their bases.
    """

    _abc_excluded_types: tuple[type, ...]

    # Mypy disallows Self in metaclasses.
    def __new__[MetaT: protocol_exclude](  # ruff: ignore[PYI019]
        cls: type[MetaT],
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        /,
        *,
        excluded: tuple[type, ...] = (),
        **kwargs: Any,
    ) -> MetaT:
        inherited = (
            excluded_type
            for base in bases
            if isinstance(base, protocol_exclude)
            for excluded_type in base._abc_excluded_types  # ruff: ignore[SLF001]
        )
        # typing skips names prefixed with _abc_ when it collects protocol members.
        namespace["_abc_excluded_types"] = (*inherited, *excluded)
        return super().__new__(cls, name, bases, namespace, **kwargs)

    def __instancecheck__(self, instance: object, /) -> bool:
        if isinstance(instance, self._abc_excluded_types):
            return False
        return super().__instancecheck__(instance)

    def __subclasscheck__(self, subclass: type, /) -> bool:
        if issubclass(subclass, self._abc_excluded_types):
            return False
        return super().__subclasscheck__(subclass)
