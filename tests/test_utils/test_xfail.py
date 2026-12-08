r"""Tests for tsdm.

NOTE: We use ``/tests/tsdm/...`` layout to ensure that the tests are not imported.
"""

import pytest

from . import pytest_xfail

pytest_plugins = ("pytester",)

# pytest does not publicly expose the XFailed exception type, so we capture it here.
try:
    pytest.xfail()
except BaseException as exc:
    XFailed = type(exc)
    if XFailed.__name__ != "XFailed":
        raise
else:
    raise RuntimeError("Could not determine pytest XFailed exception type.")


def raises_assertionerror() -> None:
    raise AssertionError("known bug: lib/#1234")


def raises_valueerror() -> None:
    raise ValueError("known bug: lib/#4567")


def raises_runtimeerror() -> None:
    raise RuntimeError("unknown bug")


def test_xfail_raises_success() -> None:
    with (
        pytest.raises(XFailed),
        pytest_xfail("lib/#1234", raises=AssertionError, strict=True),
    ):
        raises_assertionerror()


def test_xfail_raises_failed() -> None:
    with (
        pytest.raises(AssertionError),
        pytest_xfail("lib/#1234", raises=ValueError, strict=True),
    ):
        raises_assertionerror()


def test_xfail_late_capture() -> None:
    with pytest_xfail("lib/#1234", raises=AssertionError, defer_xfail=True) as check1:
        raises_assertionerror()

    with pytest_xfail("lib/#4567", raises=ValueError, defer_xfail=True) as check2:
        raises_valueerror()

    with pytest.raises(XFailed):
        pytest_xfail.any_failed(check1, check2)


def test_xpass_reporting(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        r"""
        from tests.test_utils import pytest_xfail

        @pytest_xfail("decorated test passed", strict=False)
        def test_decorator():
            pass

        def test_context_manager():
            with pytest_xfail("block passed", strict=False):
                pass

        def test_deferred():
            with pytest_xfail(
                "deferred block passed", strict=False, defer_xfail=True
            ) as check:
                pass
            pytest_xfail.any_failed(check)

        def test_disabled():
            with pytest_xfail(condition=False, strict=False):
                pass

        def test_later_failure():
            with pytest_xfail(strict=False):
                pass
            raise AssertionError("unrelated failure")
        """
    )
    result = pytester.runpytest_inprocess("-p", "tests.test_utils.xfail", "-rX")
    result.assert_outcomes(passed=1, failed=1, xpassed=3)
    result.stdout.fnmatch_lines(
        [
            "XPASS *::test_decorator - decorated test passed",
            "XPASS *::test_context_manager - block passed",
            "XPASS *::test_deferred - deferred block passed",
        ]
    )


def test_decorator_usage() -> None:
    @pytest_xfail("lib/#1234", raises=AssertionError)
    def test_func1() -> None:
        raises_assertionerror()

    @pytest_xfail("lib/#4567", raises=ValueError)
    def test_func2() -> None:
        raises_runtimeerror()

    with pytest.raises(XFailed):
        test_func1()

    with pytest.raises(RuntimeError):
        test_func2()
