r"""Tests for method hook registration."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from inspect import unwrap
from typing import TYPE_CHECKING

import pytest

from tsdm.utils.hooks import install_default_method_hooks, register_method_hooks


@pytest.mark.parametrize("combined", [True, False], ids=["combined", "successive"])
def test_register_hooks_composes_post_hooks(combined: bool) -> None:
    r"""Successive registrations run the same callbacks as one combined call."""
    events: list[str] = []

    class Operation:
        def run(self, /) -> None:
            events.append("run")

        def first(self, /) -> None:
            events.append("first")

        def second(self, /) -> None:
            events.append("second")

    if combined:
        wrapped = register_method_hooks(
            Operation.run, post_hooks=(Operation.first, Operation.second)
        )
    else:
        wrapped = register_method_hooks(Operation.run, post_hooks=(Operation.first,))
        wrapped = register_method_hooks(wrapped, post_hooks=(Operation.second,))
    Operation.run = wrapped

    Operation().run()
    assert events == ["run", "first", "second"]


def test_register_method_hooks_uses_updated_callback_list() -> None:
    r"""Editing a callback list in place updates the hooks that run."""
    events: list[str] = []

    class Operation:
        def run(self, /) -> None:
            events.append("run")

        def original(self, /) -> None:
            events.append("original")

        def replacement(self, /) -> None:
            events.append("replacement")

        def appended(self, /) -> None:
            events.append("appended")

    wrapped = register_method_hooks(Operation.run, post_hooks=(Operation.original,))

    if TYPE_CHECKING:
        # reassignment illegal, since it wouldn't update the references held by wrapper
        wrapped.__hooks__["post_hooks"] = []  # type: ignore

    post_hooks = wrapped.__hooks__["post_hooks"]
    post_hooks.clear()
    post_hooks.append(Operation.replacement)
    Operation.run = register_method_hooks(wrapped, post_hooks=(Operation.appended,))

    Operation().run()
    assert events == ["run", "replacement", "appended"]


def test_register_hooks_extends_a_shared_wrapper() -> None:
    r"""Only explicit registration extends a wrapper shared by subclasses."""

    class Parent:
        def __init__(self) -> None:
            self.events: list[str] = []

        def run(self, /) -> list[str]:
            self.events.append("run")
            return self.events

    def parent_hook(instance: Parent, /) -> None:
        instance.events.append("parent")

    def child_hook(instance: Parent, /) -> None:
        instance.events.append("child")

    install_default_method_hooks(Parent, "run", pre_hooks=(parent_hook,))

    class Child(Parent):
        pass

    install_default_method_hooks(Child, "run", pre_hooks=(child_hook,))
    extended = register_method_hooks(Child.run, pre_hooks=(parent_hook, child_hook))

    assert extended is Parent.run
    assert Parent().run() == ["parent", "parent", "child", "run"]
    assert Child().run() == ["parent", "parent", "child", "run"]


def test_slotted_dataclass_runs_registered_hook_once_per_call() -> None:
    r"""Slotted dataclass recreation retains one wrapper and one hook."""
    hook_calls = 0

    def count_call(_instance: object, /) -> None:
        nonlocal hook_calls
        hook_calls += 1

    class Operation:
        def __init_subclass__(cls) -> None:
            super().__init_subclass__()
            install_default_method_hooks(cls, "run", post_hooks=(count_call,))

    @dataclass(slots=True)
    class SlottedOperation(Operation):
        offset: int = 1

        def run(self, value: int, /) -> int:
            return value + self.offset

    wrapped = SlottedOperation.run
    assert vars(wrapped)["__wrapped__"] is unwrap(wrapped)

    operation = SlottedOperation(offset=2)
    assert hook_calls == 0
    assert operation.run(1) == 3
    assert hook_calls == 1
    assert operation.run(2) == 4
    assert hook_calls == 2


def test_constructor_hook_runs_after_cooperative_initialization() -> None:
    r"""Constructor validation runs after the subclass finishes initializing."""

    class Parent:
        def validate_params(self) -> None:
            self.events.append("validate")

        @partial(register_method_hooks, post_hooks=(validate_params,))
        def __init__(self) -> None:
            self.events = ["parent"]

    class Child(Parent):
        @partial(register_method_hooks, post_hooks=(Parent.validate_params,))
        def __init__(self) -> None:
            super().__init__()
            self.events.append("child")

    instance = Child()
    assert instance.events == ["parent", "child", "validate"]


class TestHookConstructor:
    r"""Constructor hooks can be registered explicitly after class decoration."""

    # Values specify a custom initializer, a post-init method, and an explicit
    # call to that method from the custom initializer.
    CASES = {
        "generated": (False, False, False),
        "generated-with-post-init": (False, True, False),
        "custom": (True, False, False),
        "custom-with-unused-post-init": (True, True, False),
        "custom-calls-post-init": (True, True, True),
    }

    @pytest.mark.parametrize("name", ["__new__", "__init__", "__post_init__"])
    def test_installer_rejects_constructor_methods(self, name: str) -> None:
        class Example:
            pass

        with pytest.raises(
            ValueError, match=f"{name} is a constructor lifecycle method"
        ):
            install_default_method_hooks(Example, name)

    @pytest.mark.parametrize("slots", [False, True], ids=["regular", "slotted"])
    @pytest.mark.parametrize("case", CASES)
    def test_register_hooks_after_dataclass(self, case: str, slots: bool) -> None:
        r"""Explicit registration sees completed fields for any initializer."""
        custom_init, has_post_init, call_post_init = self.CASES[case]
        snapshots: list[tuple[int, int | None]] = []

        class Parent:
            value: int

            def validate(self) -> None:
                snapshots.append((self.value, getattr(self, "derived", None)))

        @dataclass(slots=slots)
        class Child(Parent):
            value: int
            derived: int = field(init=False)

            if custom_init:

                def __init__(self, value: int) -> None:
                    self.value = value
                    if call_post_init:
                        self.__post_init__()

            if has_post_init:

                def __post_init__(self) -> None:
                    self.derived = 2 * self.value

        initializer = vars(Child)["__init__"]
        wrapped = register_method_hooks(initializer, post_hooks=(Parent.validate,))
        setattr(Child, wrapped.__name__, wrapped)

        instance = Child(3)
        expected_derived = (
            6 if has_post_init and (not custom_init or call_post_init) else None
        )
        assert instance.value == 3
        assert getattr(instance, "derived", None) == expected_derived
        assert snapshots == [(3, expected_derived)]


class TestSubclassing:
    r"""Validation runs once, after cooperative and slotted overrides finish."""

    class Operation(ABC):
        validation_count: int = 0

        def __init_subclass__(cls) -> None:
            super().__init_subclass__()
            install_default_method_hooks(cls, "run", post_hooks=(cls._validate_run,))

        @abstractmethod
        def run(self, value: int, /) -> None: ...

        def _validate_run(self, /) -> None:
            self.validate()

        def validate(self) -> None:
            self.validation_count += 1

    class Parent(Operation):
        def run(self, value: int, /) -> None:
            pass

    class Child(Parent):
        pass

    class RunMixin:
        def run(self, value: int, /) -> None:
            pass

    class MixinChild(RunMixin, Parent):
        pass

    class AbstractChild(Operation):
        pass

    class ConcreteChild(AbstractChild, Parent):
        pass

    class CooperativeChild(Parent):
        extra: int | None = None

        def run(self, value: int, /) -> None:
            super().run(value)
            self.extra = value

        def validate(self) -> None:
            assert self.extra is not None
            super().validate()

    @dataclass(slots=True)
    class SlottedChild(Parent):
        validation_count: int = 0

        def run(self, value: int, /) -> None:
            pass

    def test_child_does_not_override_method(self) -> None:
        assert "run" not in vars(TestSubclassing.Child)

    @pytest.mark.parametrize(
        "cls",
        [Parent, Child, MixinChild, ConcreteChild, CooperativeChild, SlottedChild],
    )
    def test_subclass(self, cls: type) -> None:
        instance = cls()
        instance.run(0)
        count = instance.validation_count
        assert count == 1, cls.__name__


def test_exception_hook_runs_once_on_failure() -> None:
    r"""An exception hook runs once when a cooperative call fails."""

    class Parent:
        failure_count: int = 0

        def record_failure(self, exc: Exception, /) -> None:
            self.failure_count += 1
            exc.add_note("Operation failed.")

        def run(self, value: int, /) -> int:
            if value < 0:
                raise ValueError("negative input")
            return value

    install_default_method_hooks(Parent, "run", exc_hooks=(Parent.record_failure,))

    class Child(Parent):
        def run(self, value: int, /) -> int:
            return 2 * super().run(value)

    install_default_method_hooks(Child, "run", exc_hooks=(Child.record_failure,))
    instance = Child()
    assert instance.run(2) == 4
    assert instance.failure_count == 0

    with pytest.raises(ValueError, match="negative input") as error:
        instance.run(-1)

    assert error.value.__notes__ == ["Operation failed."]
    assert instance.failure_count == 1
