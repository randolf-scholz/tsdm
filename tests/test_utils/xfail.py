from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from functools import wraps
from types import TracebackType

import pytest


class pytest_xfail(AbstractContextManager):
    r"""Mark a test function or a block of code as expected to fail.

    Use `raises` to limit which exceptions count as expected failures.
    With `strict=True` (the default), an unexpected pass raises `AssertionError`.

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

        >>> with pytest_xfail("Known bug", defer_xfail=True) as check:
        ...     raise AssertionError("wrong result")
        >>> pytest_xfail.any_failed(check)
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: 0: Known bug
    """

    def __bool__(self) -> bool:
        # True if error, or no error and strict mode is enabled.
        return self.triggered

    def __init__(
        self,
        reason: str = "",
        *,
        strict: bool = True,
        raises: Sequence[type[BaseException]] | type[BaseException] | None = None,
        defer_xfail: bool = False,
        condition: Callable[..., bool] | bool | None = None,
    ) -> None:
        self.strict: bool = strict
        self.reason: str = reason
        self.raises: tuple[type[BaseException], ...] | None = (
            None
            if raises is None
            else (
                (raises,)
                if (isinstance(raises, type) and issubclass(raises, BaseException))
                else tuple(raises)
            )
        )
        self.defer_xfail: bool = defer_xfail
        self.exc_type: type[BaseException] | None = None
        self.exc_value: BaseException | None = None
        self.traceback: TracebackType | None = None
        self.condition: Callable[..., bool] | bool | None = condition
        self.triggered: bool = False

    def __call__[**P](self, func: Callable[P, None], /) -> Callable[P, None]:
        r"""Decorator version of the context manager."""

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
            if (
                self.condition is None
                or self.condition is True
                or (callable(self.condition) and self.condition(*args, **kwargs))
            ):
                with self:
                    func(*args, **kwargs)
            else:
                func(*args, **kwargs)

        return wrapper

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> bool:
        if self.condition is False:
            return False  # do nothing

        self.exc_type = exc_type
        self.exc_value = exc_value
        self.traceback = traceback

        # no exception raised
        if exc_type is None:
            if self.strict:
                self.triggered = True
                raise AssertionError("Expected test to fail, but it passed.")
            return True

        # caught expected exception
        if self.raises is None or any(issubclass(exc_type, r) for r in self.raises):
            self.triggered = True
            if not self.defer_xfail:
                pytest.xfail(
                    f"{self.reason}\n Due to: {exc_type.__name__}: {exc_value}"
                )
            return True

        # caught unexpected exception, re-raise
        assert exc_value is not None
        raise exc_value

    @staticmethod
    def any_failed(*cms: pytest_xfail) -> None:
        r"""Check if any of the context managers in `it` are active."""
        if not any(cms):
            return

        # at least one context manager xfailed
        reason = "\n".join(f"{i}: {cm.reason}" for i, cm in enumerate(cms))
        pytest.xfail(reason)
