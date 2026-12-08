from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from functools import wraps
from types import TracebackType
from typing import Self
from warnings import warn

import pytest


def _xfail_enabled() -> bool:
    # Under --runxfail, pytest.xfail() returns normally.
    try:
        pytest.xfail("Checking whether xfail is enabled")
    except pytest.xfail.Exception:
        return True
    return False


class pytest_xfail(AbstractContextManager["pytest_xfail"]):
    r"""Mark a test function or a block of code as expected to fail.

    `raises` accepts an exception class or a sequence of exception classes and
    defaults to `(Exception, pytest.fail.Exception)`.
    With `strict=True` (the default), an unexpected pass raises `AssertionError`.
    With `strict=False`, an unexpected pass emits a `pytest.PytestWarning` with
    an `[XPASS]` prefix and execution continues.

    Examples:
        Decorate a test function that is expected to fail.

        >>> @pytest_xfail("Known bug")
        ... def test_result():
        ...     raise AssertionError("wrong result")
        >>> test_result()
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: Known bug
         Due to: AssertionError: wrong result

        Use a boolean condition to enable the expected failure for a block.

        >>> denominator = 0
        >>> with pytest_xfail("Zero denominator", condition=denominator == 0):
        ...     result = 1 / denominator
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: Zero denominator
         Due to: ZeroDivisionError: division by zero

        Defer reporting until after the block has exited.

        >>> with pytest_xfail("Known bug", defer=True) as check:
        ...     raise AssertionError("wrong result")
        >>> pytest_xfail.any_failed(check)
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: 0: Known bug
    """

    def __init__(
        self,
        reason: str = "",
        *,
        condition: Callable[..., bool] | bool | None = None,
        strict: bool = True,
        raises: Sequence[type[BaseException]] | type[BaseException] = (
            Exception,
            pytest.fail.Exception,
        ),
        defer: bool = False,
    ) -> None:
        self.strict: bool = strict
        self.reason: str = reason
        self.raises: tuple[type[BaseException], ...] = (
            (raises,) if isinstance(raises, type) else tuple(raises)
        )
        self.defer: bool = defer
        self.condition: Callable[..., bool] | bool | None = condition
        self._reset()

    def _reset(self) -> None:
        self.exc_type: type[BaseException] | None = None
        self.exc_value: BaseException | None = None
        self.traceback: TracebackType | None = None
        self.triggered: bool = False

    def __call__[**P](self, func: Callable[P, None], /) -> Callable[P, None]:
        r"""Decorator version of the context manager."""

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
            # A callable condition can enable xfail for individual test cases.
            if (
                self.condition is None
                or self.condition is True
                or (callable(self.condition) and self.condition(*args, **kwargs))
            ):
                with self:
                    func(*args, **kwargs)
            else:
                # This path bypasses __enter__, which normally clears the previous result.
                self._reset()
                func(*args, **kwargs)

        return wrapper

    def __enter__(self) -> Self:
        self._reset()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool:
        if self.condition is False or not _xfail_enabled():
            return False

        self.exc_type = exc_type
        self.exc_value = exc_value
        self.traceback = traceback

        if exc_type is None:
            if self.strict:
                self.triggered = True
                raise AssertionError(f"[XPASS(strict)] {self.reason}")

            warn(f"[XPASS] {self.reason}", pytest.PytestWarning, stacklevel=2)
            return False

        # Preserve pytest's own control flow before applying the raises filter.
        if issubclass(
            exc_type,
            (pytest.exit.Exception, pytest.skip.Exception, pytest.xfail.Exception),
        ):
            return False

        if issubclass(exc_type, self.raises):
            self.triggered = True
            if self.defer:
                # Suppress the exception so any_failed() can report it later.
                return True

            pytest.xfail(f"{self.reason}\n Due to: {exc_type.__name__}: {exc_value}")

        assert exc_value is not None
        return False

    @staticmethod
    def any_failed(*cms: pytest_xfail) -> None:
        if r := "\n".join(
            f"{i}: {cm.reason}" for i, cm in enumerate(cms) if cm.triggered
        ):
            pytest.xfail(r)
