r"""Decorator and context manager for expected pytest failures."""

__all__ = ["pytest_xfail", "pytest_skipif"]

import re
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from enum import IntEnum, StrEnum
from functools import wraps
from types import TracebackType
from typing import Literal, Protocol, Self
from warnings import warn

import pytest

_PYTEST_CONTROL_FLOW = (
    pytest.exit.Exception,
    pytest.skip.Exception,
    pytest.xfail.Exception,
)


def _xfail_enabled() -> bool:
    # Under --runxfail, pytest.xfail() returns normally.
    try:
        pytest.xfail("Checking whether xfail is enabled")
    except pytest.xfail.Exception:
        return True
    return False


def _stringify_error(exc: BaseException, /) -> str:
    notes = getattr(exc, "__notes__", ())
    message = exc.message if isinstance(exc, BaseExceptionGroup) else str(exc)
    return "\n".join([message, *notes])


# Note; in principle this should be generic [**CondP=...], but type system lacks features
class pytest_xfail(AbstractContextManager["pytest_xfail"]):
    r"""Mark a test function or a block of code as expected to fail.

    Instances support repeated sequential use, but not nested, recursive,
    or concurrent use of the same instance.

    Attributes:
        num_entries: Number of calls to `__enter__`, including disabled rules.
        outcomes: Counts by rule outcome.

    The rule records these outcomes when XFAIL handling is enabled.

    | Outcome    | When it is counted                                                 |
    |------------|--------------------------------------------------------------------|
    | `passed`   | The body completes successfully in `strict="pass"` mode.           |
    | `xpassed`  | The body completes successfully in warn or fail mode.              |
    | `xfailed`  | An exception satisfies the `raises`, `match`, and `check` filters. |
    | `failed`   | An exception fails an expected-failure filter and propagates.      |
    | `bypassed` | The body was skipped or a pytest control-flow exception raised.    |

    Args:
        condition: `True` (the default) enables xfail handling.
            `False` disables it. In decorator mode, a callable can determine
            whether to enable it using the wrapped function's arguments.
        reason: Explanation included in XFAIL and XPASS messages. Defaults to
            an empty string.
        strict: What happens when the test succeeds while xfail handling is
            enabled. `True` (the default) and `"fail"` raise `AssertionError`.
            `False` and `"warn"` emit a `pytest.PytestWarning` with `[XPASS]`.
            `"pass"` allows an ordinary pass.
        raises: Exception class or sequence of exception classes that count as
            expected failures. Defaults to `(Exception, pytest.fail.Exception)`.
        match: String or compiled regular expression tested with `re.search()`
            against the string representation of the exception and its PEP 678
            `__notes__`, joined by newlines. For exception groups, use the
            group's `message` followed by its notes.
        check: Optional predicate called with the exception after its type and
            any regex match succeed. The exception counts as an expected failure
            only if the predicate returns `True`.
        run: Whether to execute the function or block when xfail handling is
            enabled. Defaults to `True`. If `False`, report XFAIL immediately,
            even with `defer=True`. The `--runxfail` option forces execution.
            Decorated tests check this option after pytest fixture setup.
        defer: Whether to record expected failures for later reporting via
            `any_failed()`. Defaults to `False`. Deferred reporting requires
            context-manager mode.

    Examples:
        Decorate a test function that is expected to fail.

        >>> @pytest_xfail(reason="Known bug")
        ... def test_result():
        ...     raise AssertionError("wrong result")
        >>> test_result()
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: Known bug
         Due to: AssertionError: wrong result

        Use a boolean condition to enable the expected failure for a block.

        >>> denominator = 0
        >>> with pytest_xfail(denominator == 0, reason="Zero denominator"):
        ...     result = 1 / denominator
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: Zero denominator
         Due to: ZeroDivisionError: division by zero

        Defer reporting until after the block has exited.

        >>> checker = pytest_xfail(reason="Known bug", defer=True)
        >>> with checker:
        ...     raise AssertionError("wrong result")
        >>> with checker:
        ...     raise AssertionError("another wrong result")
        >>> checker.any_failed()
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: 0: Known bug (×2)

        Combine with parametrization to mark selected cases as expected failures.

        >>> @pytest.mark.parametrize("value", [-1, 1])
        ... @pytest_xfail(lambda v: v < 0, reason="Negative value")
        ... def test_nonnegative(value):
        ...     assert value > 0, "value must be positive"
        >>> # Call the cases directly in a doctest.
        >>> test_nonnegative(1)
        >>> test_nonnegative(-1)
        Traceback (most recent call last):
        ...
        _pytest.outcomes.XFailed: Negative value
         Due to: AssertionError: value must be positive

    References:
        [Pytest `pytest.mark.xfail`](https://docs.pytest.org/en/stable/reference/reference.html#pytest-mark-xfail)
    """

    class on_pass(IntEnum):
        WARN = 0
        FAIL = 1
        PASS = 2

        @classmethod
        def _missing_(cls, value: object) -> Self | None:
            if not isinstance(value, str):
                return None
            return cls.__members__.get(value.upper())

    class outcome(StrEnum):
        PASSED = "passed"
        XPASSED = "xpassed"
        XFAILED = "xfailed"
        FAILED = "failed"
        BYPASSED = "bypassed"

    def __init__(
        self,
        condition: Callable[..., bool] | bool = True,  # ruff: ignore[FBT002]
        *,
        reason: str = "",
        strict: bool | on_pass | Literal["pass", "warn", "fail"] = True,
        raises: Sequence[type[BaseException]] | type[BaseException] = (
            Exception,
            pytest.fail.Exception,
        ),
        match: str | re.Pattern[str] | None = None,
        check: Callable[[BaseException], bool] | None = None,
        run: bool = True,
        defer: bool = False,
    ) -> None:
        self.strict: pytest_xfail.on_pass = self.on_pass(strict)
        self.reason: str = reason
        self.raises: tuple[type[BaseException], ...] = (
            (raises,)
            if isinstance(raises, type) and issubclass(raises, BaseException)
            else tuple(raises)
        )
        self.match: re.Pattern[str] | None = (
            None if match is None else re.compile(match)
        )
        self.check: Callable[[BaseException], bool] | None = check
        self.run: bool = run
        self.defer: bool = defer
        self.condition: Callable[..., bool] | bool = condition
        self.num_entries: int = 0
        self.outcomes: Counter[
            Literal["passed", "bypassed", "failed", "xpassed", "xfailed"]
        ] = Counter()
        self._reset()

    @property
    def num_matches(self) -> int:
        r"""Count the exceptions matched by this rule."""
        return self.outcomes["xfailed"]

    def _reset(self) -> None:
        self.exc_type: type[BaseException] | None = None
        self.exc_value: BaseException | None = None
        self.traceback: TracebackType | None = None
        self.triggered: bool = False

    # TODO: We can't really do better than this right now
    def __call__[**P](self, func: Callable[P, None], /) -> Callable[P, None]:
        r"""Decorator version of the context manager."""
        if self.defer:
            raise ValueError("Deferred xfail only supported in context-manager mode.")

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
            condition = self.condition
            try:
                if callable(condition):
                    self.condition = condition(*args, **kwargs)
                with self:
                    func(*args, **kwargs)
            finally:
                self.condition = condition

        wrapper.__dict__["pytest_xfail"] = self
        return wrapper

    def __enter__(self) -> Self:
        if callable(self.condition):
            raise TypeError("Callable conditions are only supported in decorator mode.")

        self.num_entries += 1

        if not self.run and self.condition:
            try:
                pytest.xfail(f"[NOTRUN] {self.reason}")
            except pytest.xfail.Exception:
                self.outcomes["bypassed"] += 1
                raise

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
            if self.strict is self.on_pass.PASS:
                self.outcomes["passed"] += 1
                return False

            if self.strict is self.on_pass.FAIL:
                self.outcomes["xpassed"] += 1
                self.triggered = True
                raise AssertionError(f"[XPASS(strict)] {self.reason}")

            self.outcomes["xpassed"] += 1
            warn(f"[XPASS] {self.reason}", pytest.PytestWarning, stacklevel=2)
            return False

        assert exc_value is not None  # for type checker

        # Let pytest's own control-flow exceptions propagate.
        if issubclass(exc_type, _PYTEST_CONTROL_FLOW):
            self.outcomes["bypassed"] += 1
            return False

        if (
            issubclass(exc_type, self.raises)
            and (self.match is None or self.match.search(_stringify_error(exc_value)))
            and (self.check is None or self.check(exc_value))
        ):
            self.triggered = True
            self.outcomes["xfailed"] += 1

            if self.defer:
                # Suppress the exception so any_failed() can report it later.
                return True

            pytest.xfail(f"{self.reason}\n Due to: {exc_type.__name__}: {exc_value}")

        self.outcomes["failed"] += 1
        return False

    def any_failed(self, /, *cms: pytest_xfail) -> None:
        if r := "\n".join(
            f"{i}: {cm.reason}"
            + (f" (×{cm.num_matches})" if cm.num_matches > 1 else "")
            for i, cm in enumerate((self, *cms))
            if cm.num_matches
        ):
            pytest.xfail(r)


class _IdentityOnTestFn(Protocol):
    def __call__[F: Callable[..., None]](self, arg: F, /) -> F: ...


def pytest_skipif(
    condition: Callable[..., bool],
    *,
    reason: str = "",
) -> _IdentityOnTestFn:
    def decorator[**P](func: Callable[P, None]) -> Callable[P, None]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
            if condition(*args, **kwargs):
                pytest.skip(reason)
            func(*args, **kwargs)

        return wrapper

    return decorator
