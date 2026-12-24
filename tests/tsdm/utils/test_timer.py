r"""Regression tests for the timer context manager."""

import gc
import signal
from collections.abc import Iterator
from time import sleep
from types import FrameType

import pytest

from tsdm.utils.timer import timer

FORMATTED_TIMES = {
    "seconds": (1_250_000_000, "1.25s"),
    "milliseconds": (127_050_000, "127.05ms"),
    "microseconds": (123_050, "123.05µs"),
    "nanoseconds": (400, "400ns"),
}


@pytest.mark.parametrize("case", FORMATTED_TIMES)
def test_formatted_elapsed_time(case: str) -> None:
    elapsed_nanos, expected = FORMATTED_TIMES[case]
    clock = timer()
    clock.start_time = 0
    clock.end_time = elapsed_nanos
    assert clock.value == expected


def test_timeout_propagates_with_fresh_exception() -> None:
    clock = timer(timeout=0.05, msg="Deadline expired.")
    with pytest.raises(TimeoutError, match="Deadline expired") as first, clock:
        sleep(0.5)
    with pytest.raises(TimeoutError, match="Deadline expired") as second, clock:
        sleep(0.5)

    assert first.value is not second.value
    assert clock.exception is second.value


def test_reuse_reports_live_fractional_time() -> None:
    budget = 5.0
    clock = timer(timeout=budget)
    with clock:
        pass

    with clock:
        first = clock.elapsed_time
        sleep(0.005)
        second = clock.elapsed_time
        remaining = clock.remaining_time

    assert second > first >= 0
    assert remaining is not None
    assert 0 < remaining < budget


@pytest.fixture
def ignored_alarm() -> Iterator[None]:
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)
    previous_handler = signal.signal(signal.SIGALRM, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        assert previous_handler is not None
        signal.signal(signal.SIGALRM, previous_handler)
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def test_nested_stopwatch_and_overlapping_timeout() -> None:
    with timer(timeout=5), timer() as stopwatch:
        delay, _ = signal.getitimer(signal.ITIMER_REAL)
        assert delay > 0
        with pytest.raises(RuntimeError, match="alarm is already in use"), timer(1):
            pytest.fail("An overlapping timeout should fail during setup.")

    assert stopwatch.elapsed_nanos > 0


def test_timeout_scope_owns_alarm_until_exit() -> None:
    with timer(timeout=0.05):
        with pytest.raises(TimeoutError):
            sleep(0.5)
        with pytest.raises(RuntimeError, match="SIG_DFL or SIG_IGN"), timer(1):
            pytest.fail("The expired timeout scope still owns the alarm.")


@pytest.mark.usefixtures("ignored_alarm")
def test_existing_alarm_is_left_armed() -> None:
    gc_was_enabled = gc.isenabled()
    signal.setitimer(signal.ITIMER_REAL, 10.25, 0.5)
    with (
        pytest.raises(RuntimeError, match="alarm is already in use"),
        timer(1, disable_gc=True),
    ):
        pytest.fail("An existing alarm should prevent entry.")

    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    assert 0 < delay <= 10.25
    assert interval == 0.5
    assert signal.getsignal(signal.SIGALRM) is signal.SIG_IGN
    assert gc.isenabled() == gc_was_enabled


@pytest.mark.usefixtures("ignored_alarm")
def test_idle_custom_handler_prevents_entry() -> None:
    def handle_alarm(_signum: int, _frame: FrameType | None) -> None:
        pytest.fail("Unexpected SIGALRM.")

    signal.signal(signal.SIGALRM, handle_alarm)
    with pytest.raises(RuntimeError, match="SIG_DFL or SIG_IGN"), timer(1):
        pytest.fail("An installed custom handler should prevent entry.")

    assert signal.getsignal(signal.SIGALRM) is handle_alarm
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


@pytest.mark.usefixtures("ignored_alarm")
def test_failed_alarm_setup_restores_signal_and_gc() -> None:
    gc_was_enabled = gc.isenabled()
    with pytest.raises(OverflowError), timer(timeout=1e300, disable_gc=True):
        pytest.fail("The overflowing alarm should fail during setup.")

    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert signal.getsignal(signal.SIGALRM) is signal.SIG_IGN
    assert gc.isenabled() == gc_was_enabled
    with timer(1):
        pass
