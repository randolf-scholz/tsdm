r"""Time synchronous code with an optional timeout."""

__all__ = ["timer"]

import gc
import logging
import signal
import sys
from contextlib import ContextDecorator
from math import isfinite
from time import perf_counter_ns
from types import FrameType, TracebackType
from typing import ClassVar, Final, Never, Self


class timer(ContextDecorator):
    r"""Context manager for timing a block of code.

    A timeout requires the main thread, an idle real-time alarm, and an existing
    `SIGALRM` disposition of `SIG_DFL` or `SIG_IGN`. Contexts without a timeout
    can nest. An instance can be reused after it exits.

    Args:
        timeout: Finite, positive timeout in seconds, or `None` to time the
            block without an alarm. Fractional seconds are supported.
        msg: Message for the exception raised when the timeout expires.
        disable_gc: Temporarily disable automatic garbage collection and
            restore its previous state on exit.

    Raises:
        ValueError: If the timeout is invalid or used outside the main thread.
        RuntimeError: If the instance is already active, the real-time alarm is
            armed, or `SIGALRM` is set to an unsupported handler.
        TimeoutError: If the timeout expires. This exception propagates.
    """

    LOGGER: ClassVar[logging.Logger] = logging.getLogger(f"{__name__}.{__qualname__}")

    start_time: int | None
    r"""Start time of the timer."""
    end_time: int | None
    r"""End time of the timer."""
    exception: TimeoutError | None
    r"""The timeout exception from the current or most recent run, if any."""
    disable_gc: bool = False
    r"""Whether to disable garbage collection."""
    timeout: Final[float | None]
    r"""Timeout in seconds."""

    def __init__(
        self,
        timeout: float | None = None,
        *,
        msg: str = "Execution timed out.",
        disable_gc: bool = False,
    ) -> None:
        super().__init__()
        if timeout is not None and (not isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be finite and positive or None.")
        self.disable_gc = disable_gc
        self.timeout = timeout
        self.exception = None
        self.start_time = None
        self.end_time = None

        self._message = msg
        self._active = False
        self._previous_handler: signal.Handlers | None = None
        self._gc_was_enabled: bool | None = None

    def _timeout_handler(self, signum: int, frame: FrameType | None, /) -> Never:  # ruff: ignore[ARG002]
        exc = TimeoutError(self._message)
        exc.add_note(f"Timed out after {self.timeout} seconds.")
        self.exception = exc
        raise exc

    def __enter__(self) -> Self:
        r"""Start the timer, optionally disabling garbage collection and setting an alarm."""
        if self._active:
            raise RuntimeError("Timer is already active.")

        self.start_time = None
        self.end_time = None
        self.exception = None

        # Flush buffered output and collect garbage before measuring the block.
        sys.stdout.flush()
        sys.stderr.flush()
        gc.collect()

        try:
            self._active = True

            if self.disable_gc:
                self._gc_was_enabled = gc.isenabled()
                gc.disable()

            if self.timeout is not None:
                self._claim_alarm()
                signal.setitimer(signal.ITIMER_REAL, self.timeout)

            # Take the benchmark timestamp after all setup, including arming the alarm.
            self.start_time = perf_counter_ns()
        except BaseException:
            # Python skips __exit__ if __enter__ raises.
            if self._active:
                self.start_time = None
            self._cleanup()
            raise

        return self

    def _claim_alarm(self) -> None:
        if any(signal.getitimer(signal.ITIMER_REAL)):
            raise RuntimeError("The real-time alarm is already in use.")

        match old_handler := signal.getsignal(signal.SIGALRM):
            case signal.SIG_DFL | signal.SIG_IGN:
                old_handler = signal.Handlers(old_handler)
                # Installing the handler checks the calling thread before arming.
                signal.signal(signal.SIGALRM, self._timeout_handler)
                self._previous_handler = old_handler
            case _:
                raise RuntimeError("SIGALRM must be set to SIG_DFL or SIG_IGN.")

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        r"""Stop timing, release the alarm, and restore the handler and GC state."""
        try:
            # Stop measuring before restoring process state.
            self.end_time = perf_counter_ns()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        try:
            if self._previous_handler is not None:
                try:
                    # Disarm the alarm before restoring the original handler.
                    signal.setitimer(signal.ITIMER_REAL, 0)
                finally:
                    signal.signal(signal.SIGALRM, self._previous_handler)
        finally:
            match self._gc_was_enabled:
                case True:
                    gc.enable()
                case False:
                    gc.disable()
                case None:
                    pass

            self._gc_was_enabled = None
            self._previous_handler = None
            self._active = False

    @property
    def elapsed_time(self) -> float:
        r"""Elapsed time in seconds (float)."""
        return self.elapsed_nanos / 1_000_000_000

    @property
    def remaining_time(self) -> float | None:
        r"""Seconds left until the timeout, or `None` without a timeout."""
        if self.timeout is None:
            return None
        return max(0.0, self.timeout - self.elapsed_time)

    @property
    def elapsed_nanos(self) -> int:
        r"""Elapsed time in nanoseconds.

        Raises:
            RuntimeError: If run before the timer starts (at the end of `__enter__`)
        """
        if self.start_time is None:
            raise RuntimeError("Timer has not been started!")
        if self.end_time is None:
            return perf_counter_ns() - self.start_time
        return self.end_time - self.start_time

    @property
    def elapsed_seconds(self) -> int:
        r"""Elapsed time in seconds (rounded)."""
        return self.elapsed_nanos // 1_000_000_000

    @property
    def elapsed_milliseconds(self) -> int:
        r"""Elapsed time in milliseconds (rounded)."""
        return self.elapsed_nanos // 1_000_000

    @property
    def elapsed_microseconds(self) -> int:
        r"""Elapsed time in microseconds (rounded)."""
        return self.elapsed_nanos // 1_000

    @property
    def value(self) -> str:
        r"""Formatted elapsed time."""
        ns = self.elapsed_nanos

        # Format nanoseconds into a human-readable string.
        days, remainder = divmod(ns, 24 * 60 * 60 * 1_000_000_000)
        hours, remainder = divmod(remainder, 60 * 60 * 1_000_000_000)
        minutes, remainder = divmod(remainder, 60 * 1_000_000_000)
        seconds, remainder = divmod(remainder, 1_000_000_000)
        milliseconds, remainder = divmod(remainder, 1_000_000)
        microseconds, nanoseconds = divmod(remainder, 1_000)

        if days:
            return f"{days}d {hours}h"
        if hours:
            return f"{hours}h {minutes}m"
        if minutes:
            return f"{minutes}m {seconds}s"
        if seconds:  # two decimal places.
            return f"{seconds}.{milliseconds // 10:02d}s"
        if milliseconds:  # two decimal places.
            return f"{milliseconds}.{microseconds // 10:02d}ms"
        if microseconds:  # two decimal places.
            return f"{microseconds}.{nanoseconds // 10:02d}µs"
        return f"{nanoseconds}ns"
