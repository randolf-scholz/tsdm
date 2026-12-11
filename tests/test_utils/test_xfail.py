r"""Tests for tsdm.

NOTE: We use ``/tests/tsdm/...`` layout to ensure that the tests are not imported.
"""

import re
from typing import Literal

import pytest

from . import pytest_xfail


def raises_assertionerror() -> None:
    raise AssertionError("known bug: lib/#1234")


def raises_valueerror() -> None:
    raise ValueError("known bug: lib/#4567")


def raises_runtimeerror() -> None:
    raise RuntimeError("unknown bug")


def test_xfail_raises_success() -> None:
    with (
        pytest.raises(pytest.xfail.Exception),
        pytest_xfail(reason="lib/#1234", raises=AssertionError, strict=True),
    ):
        raises_assertionerror()


def test_xfail_raises_failed() -> None:
    with (
        pytest.raises(AssertionError),
        pytest_xfail(reason="lib/#1234", raises=ValueError, strict=True) as rule,
    ):
        raises_assertionerror()

    assert rule.num_entries == 1
    assert rule.outcomes == {"failed": 1}


def test_xfail_match_deferred() -> None:
    check = pytest_xfail(raises=ValueError, match=r"#\d+$", defer=True)
    error = ValueError("unexpected message")

    with pytest.raises(ValueError, match="unexpected message") as caught, check:
        raise error

    assert caught.value is error
    check.any_failed()

    with check:
        raises_valueerror()

    with pytest.raises(pytest.xfail.Exception):
        check.any_failed()


@pytest.mark.parametrize("grouped", [False, True])
def test_xfail_match_exception_notes(grouped: bool) -> None:
    error: Exception = ValueError("known bug")
    if grouped:
        error = ExceptionGroup("known bug", [error])
    error.add_note("backend: pandas")
    error.add_note("issue: #4567")

    with (
        pytest.raises(pytest.xfail.Exception),
        pytest_xfail(match=r"^known bug\nbackend: pandas\nissue: #\d+$"),
    ):
        raise error


def test_xfail_late_capture() -> None:
    with pytest_xfail(reason="lib/#1234", raises=AssertionError, defer=True) as check1:
        raises_assertionerror()

    with pytest_xfail(reason="lib/#4567", raises=ValueError, defer=True) as check2:
        raises_valueerror()

    with pytest.raises(pytest.xfail.Exception):
        pytest_xfail.any_failed(check1, check2)


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("strict", [False, "warn"])
def test_context_manager_xpass_warning(
    defer: bool, strict: bool | Literal["warn"]
) -> None:
    with (
        pytest.warns(pytest.PytestWarning, match=r"^\[XPASS\] block passed$"),
        pytest_xfail(reason="block passed", strict=strict, defer=defer) as check,
    ):
        pass

    pytest_xfail.any_failed(check)


@pytest.mark.parametrize("strict", [True, "fail"])
def test_context_manager_xpass_failure(strict: bool | Literal["fail"]) -> None:
    with (
        pytest.raises(AssertionError, match=r"^\[XPASS\(strict\)\] block passed$"),
        pytest_xfail(reason="block passed", strict=strict) as rule,
    ):
        pass

    assert rule.num_entries == 1
    assert rule.outcomes == {"xpassed": 1}


def test_decorator_strict_pass(recwarn: pytest.WarningsRecorder) -> None:
    rule = pytest_xfail(raises=ValueError, match="known bug", strict="pass")

    @rule
    def run(*, fail: bool) -> None:
        if fail:
            raises_valueerror()

    run(fail=False)
    assert not recwarn

    with pytest.raises(pytest.xfail.Exception, match="known bug"):
        run(fail=True)

    assert rule.num_entries == 2
    assert rule.num_matches == 1
    assert rule.outcomes == {"passed": 1, "xfailed": 1}


def test_decorator_xpass_warning() -> None:
    @pytest_xfail(reason="decorated test passed", strict=False)
    def test_function() -> None:
        pass

    with pytest.warns(pytest.PytestWarning, match=r"^\[XPASS\] decorated test passed$"):
        test_function()


def test_disabled_xfail_does_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    with pytest_xfail(False, strict=False) as rule:  # noqa: FBT003
        pass

    assert not recwarn
    assert rule.num_entries == 1
    assert not rule.outcomes


@pytest.mark.parametrize(
    "exception_type",
    [pytest.exit.Exception, pytest.skip.Exception, pytest.xfail.Exception],
)
def test_control_flow_is_counted_as_bypassed(
    exception_type: type[BaseException],
) -> None:
    with pytest.raises(exception_type, match="control flow"), pytest_xfail() as rule:
        raise exception_type("control flow")

    assert rule.outcomes == {"bypassed": 1}


@pytest.mark.parametrize("defer", [False, True])
def test_context_manager_run_false(defer: bool, pytestconfig: pytest.Config) -> None:
    rule = pytest_xfail(reason="known crash", raises=ValueError, run=False, defer=defer)
    if pytestconfig.getoption("runxfail"):
        with rule:
            pass
        assert not rule.outcomes
    else:
        with (
            pytest.raises(pytest.xfail.Exception, match=r"^\[NOTRUN\] known crash$"),
            rule,
        ):
            pytest.fail("The block should not run")
        assert rule.outcomes == {"bypassed": 1}

    assert rule.num_entries == 1


def test_context_manager_run_false_with_disabled_condition() -> None:
    with (
        pytest.raises(ValueError, match="The block ran"),
        pytest_xfail(False, run=False),  # noqa: FBT003
    ):
        raise ValueError("The block ran")


def test_context_manager_rejects_callable_condition() -> None:
    with (
        pytest.raises(TypeError, match="Callable conditions"),
        pytest_xfail(lambda: False),
    ):
        pass


def test_decorator_rejects_deferred_xfail() -> None:
    with pytest.raises(ValueError, match="Deferred xfail"):
        pytest_xfail(defer=True)(raises_assertionerror)


def test_xpass_warning_before_later_failure() -> None:
    def run() -> None:
        with pytest_xfail(reason="block passed", strict=False):
            pass

        raise AssertionError("unrelated failure")

    with (
        pytest.warns(pytest.PytestWarning, match=r"^\[XPASS\] block passed$"),
        pytest.raises(AssertionError, match="unrelated failure"),
    ):
        run()


def test_decorator_usage() -> None:
    @pytest_xfail(reason="lib/#1234", raises=AssertionError)
    def test_func1() -> None:
        raises_assertionerror()

    @pytest_xfail(reason="lib/#4567", raises=ValueError)
    def test_func2() -> None:
        raises_runtimeerror()

    with pytest.raises(pytest.xfail.Exception):
        test_func1()

    with pytest.raises(RuntimeError):
        test_func2()


def test_decorator_match_compiled_pattern() -> None:
    @pytest_xfail(
        raises=ValueError, match=re.compile(r"known bug: LIB/", re.IGNORECASE)
    )
    def check(error: BaseException) -> None:
        raise error

    with pytest.raises(pytest.xfail.Exception, match=r"known bug: lib/#4567"):
        check(ValueError("prefix: known bug: lib/#4567"))

    with pytest.raises(ValueError, match="unexpected message"):
        check(ValueError("unexpected message"))

    with pytest.raises(TypeError, match=r"known bug: lib/#4567"):
        check(TypeError("known bug: lib/#4567"))


def test_decorator_check_runs_after_type_and_regex_match() -> None:
    expected_error = ValueError("known bug")
    rejected_error = ValueError("known bug")
    checked_errors: list[BaseException] = []

    def is_expected_error(error: BaseException, /) -> bool:
        checked_errors.append(error)
        return error is expected_error

    @pytest_xfail(raises=ValueError, match=r"^known bug$", check=is_expected_error)
    def run(error: BaseException, /) -> None:
        raise error

    with pytest.raises(TypeError, match="known bug"):
        run(TypeError("known bug"))

    with pytest.raises(ValueError, match="unexpected message"):
        run(ValueError("unexpected message"))

    with pytest.raises(ValueError, match="known bug") as caught:
        run(rejected_error)

    assert caught.value is rejected_error

    with pytest.raises(pytest.xfail.Exception, match="known bug"):
        run(expected_error)

    assert checked_errors == [rejected_error, expected_error]


def test_decorator_with_callable_condition() -> None:
    @pytest_xfail(lambda value: value < 0, reason="known negative input bug")
    def check(*, value: int) -> None:
        if value <= 0:
            raise ValueError(f"invalid value {value}")

    with pytest.raises(pytest.xfail.Exception, match=r"invalid value -1$"):
        check(value=-1)

    with pytest.raises(ValueError, match=r"^invalid value 0$"):
        check(value=0)

    check(value=1)


def test_decorator_run_false_with_callable_condition() -> None:
    calls: list[int] = []

    @pytest_xfail(lambda value: value < 0, reason="known crash", run=False)
    def check(value: int) -> None:
        calls.append(value)

    with pytest.raises(pytest.xfail.Exception, match=r"^\[NOTRUN\] known crash$"):
        check(-1)

    check(1)
    assert calls == [1]
