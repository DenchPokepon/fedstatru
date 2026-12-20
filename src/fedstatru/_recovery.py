"""Shared synchronous retry and export subdivision decisions."""

import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass

from . import _http
from ._checkpoint import Events
from ._export import (
    AmbiguousResponse,
    ExportFailure,
    NonemptyRedirect,
    RefreshRequired,
    SmallerExport,
)
from .errors import ServiceError

DEFAULT_RECOVERY_PAUSES = (60, 120, 240)
_MAX_FAILURES = 6


def checked_pauses(pauses: Sequence[float]) -> tuple[float, ...]:
    """Freeze this invocation's schedule before any access to the job directory."""
    if not isinstance(pauses, Sequence) or isinstance(
        pauses, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(
            "recovery_pauses must be a sequence of seconds. Use () for no recovery waits."
        )
    schedule = tuple(pauses)
    minimum = 60.0
    for delay in schedule:
        if (
            type(delay) not in (int, float)
            or not minimum <= delay <= sys.float_info.max
        ):
            raise ValueError(
                "recovery_pauses must be finite, nondecreasing numbers of at least 60 seconds."
            )
        minimum = delay
    return schedule


@dataclass
class _Recovery:
    """Shared by parent and child attempts until an export succeeds."""

    schedule: tuple[float, ...] = ()
    failures: int = 0
    pauses: int = 0

    def reset(self) -> None:
        self.failures = self.pauses = 0

    def pause(self, exc, deadline, progress) -> bool:
        if self.pauses >= len(self.schedule):
            return False
        wait = self.schedule[self.pauses]
        self.pauses += 1
        if progress:
            progress(
                "recovery", seconds=wait, error=type(exc).__name__, reason=exc.reason
            )
        _http.pause(wait, deadline, progress)
        return True


def _retry(
    operation,
    max_attempts: int,
    deadline: float,
    progress: Events | None,
    *,
    recovery: _Recovery | None = None,
    can_split: bool = True,
):
    recovery = recovery or _Recovery()
    repaired = False
    export_failures = attempt = total = 0
    while True:
        attempt += 1
        total += 1
        if progress:
            progress.attempt = total
        _http.remaining(deadline)
        try:
            result = operation()
            if progress:
                progress.failure.clear()
            return result
        except (_http.TemporaryFailure, RefreshRequired) as exc:
            if progress and isinstance(exc, NonemptyRedirect):
                # The confirming preview succeeded. The redirected export failed.
                progress.failure.update(
                    operation="export", attempt=total, http_status=302
                )
            if exc.retry_after and exc.retry_after >= deadline - time.monotonic():
                # A new worker cannot see this process's pacing deadline.
                raise exc._with_message(str(exc), ServiceError) from exc
            if isinstance(exc, (ExportFailure, AmbiguousResponse)):
                recovery.failures += 1
            # A successful page refresh or a split is not exported data.
            # Once stalled, retry the same leaf until progress or exhaustion.
            stalled = recovery.failures >= _MAX_FAILURES
            if isinstance(exc, ExportFailure):
                export_failures += 1
                if can_split and not stalled and export_failures >= 2:
                    raise exc._with_message(
                        f"Repeated export failures. {exc}", SmallerExport
                    ) from exc
            if (
                can_split
                and not stalled
                and repaired
                and isinstance(exc, AmbiguousResponse)
            ):
                raise exc._with_message(
                    f"Rejected after session refresh. {exc}", SmallerExport
                ) from exc
            rejected = isinstance(exc, RefreshRequired)
            if stalled or attempt >= max_attempts or (rejected and repaired):
                if not rejected and recovery.pause(exc, deadline, progress):
                    attempt = 0
                    continue
                # Exhausting a mixed retry budget does not establish a size issue.
                if (
                    max_attempts == 1
                    and can_split
                    and not stalled
                    and isinstance(exc, ExportFailure)
                ):
                    raise exc._with_message(
                        f"Export failed after {total} attempt(s). {exc}",
                        SmallerExport,
                    ) from exc
                raise exc._with_message(
                    f"{exc} Stopped after {total} attempt(s).", ServiceError
                ) from exc
            if rejected:
                repaired = True
            if progress:
                progress(
                    "retry",
                    attempt=attempt,
                    error=type(exc).__name__,
                    reason=exc.reason,
                )
            _http.pause(
                random.uniform(1, 2) * 2 ** min(attempt - 1, 6), deadline, progress
            )
