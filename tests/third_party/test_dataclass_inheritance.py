r"""Check initializer and slot behavior across regular and dataclass inheritance."""

from dataclasses import dataclass, field, is_dataclass
from inspect import signature
from typing import NamedTuple

import pytest


class ClassOptions(NamedTuple):
    is_dataclass: bool
    slots: bool = False
    custom_init: bool = False


CLASS_OPTIONS = {
    "regular": ClassOptions(is_dataclass=False),
    "dataclass": ClassOptions(is_dataclass=True),
    "dataclass-custom-init": ClassOptions(is_dataclass=True, custom_init=True),
    "slotted-dataclass": ClassOptions(is_dataclass=True, slots=True),
    "slotted-dataclass-custom-init": ClassOptions(
        is_dataclass=True, slots=True, custom_init=True
    ),
}


def make_base(options: ClassOptions, /) -> type:
    if not options.is_dataclass:

        class RegularBase:
            def __init__(self) -> None:
                self.base_state = ["base initializer"]

        return RegularBase

    @dataclass(slots=options.slots)
    class DataclassBase:
        base_state: list[str] = field(
            default_factory=lambda: ["base factory"], kw_only=True
        )

        if options.custom_init:

            def __init__(self) -> None:
                self.base_state = ["base initializer"]

    return DataclassBase


def make_subclass(base: type, options: ClassOptions, /) -> type:
    if not options.is_dataclass:
        # A regular subclass with no initializer inherits its base's initializer.
        return type("RegularSubclass", (base,), {})

    @dataclass(slots=options.slots)
    class DataclassSubclass(base):
        child_value: str = "child default"
        child_state: list[str] = field(init=False, default_factory=list)

        if options.custom_init:

            def __init__(self, *, call_super: bool = False) -> None:
                if call_super:
                    super().__init__()
                self.child_value = "child initializer"

        def __post_init__(self) -> None:
            self.child_state.append("child post-init")

    return DataclassSubclass


@pytest.mark.parametrize("base_kind", CLASS_OPTIONS)
@pytest.mark.parametrize("subclass_kind", CLASS_OPTIONS)
def test_dataclass_inheritance(base_kind: str, subclass_kind: str) -> None:
    r"""Check who initializes inherited and local fields for each pairing."""
    base_options = CLASS_OPTIONS[base_kind]
    subclass_options = CLASS_OPTIONS[subclass_kind]
    cls = make_subclass(make_base(base_options), subclass_options)
    instance = cls()

    expected_dict = not (base_options.slots and subclass_options.slots)
    assert hasattr(instance, "__dict__") == expected_dict
    expected_dataclass = base_options.is_dataclass or subclass_options.is_dataclass
    assert is_dataclass(cls) == expected_dataclass

    base_runs_factory = base_options.is_dataclass and not base_options.custom_init
    base_state = ["base factory" if base_runs_factory else "base initializer"]
    match (subclass_options.is_dataclass, subclass_options.custom_init):
        case (False, _):
            assert instance.base_state == base_state
        case (True, True):
            assert instance.child_value == "child initializer"
            assert not hasattr(instance, "base_state")
            assert not hasattr(instance, "child_state")

            cooperative = cls(call_super=True)
            assert cooperative.base_state == base_state
            assert cooperative.child_value == "child initializer"
            assert not hasattr(cooperative, "child_state")
        case (True, False):
            assert instance.child_value == "child default"
            assert instance.child_state == ["child post-init"]
            assert instance.child_state is not cls().child_state

            parameters = signature(cls).parameters
            assert "child_state" not in parameters
            assert ("base_state" in parameters) == base_options.is_dataclass
            expected_state = ["base factory"] if base_options.is_dataclass else None
            assert getattr(instance, "base_state", None) == expected_state
