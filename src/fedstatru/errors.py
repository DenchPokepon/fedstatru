"""Errors shared by discovery, selection, downloads and SDMX parsing."""

from typing import Literal

_ServiceReason = Literal[
    "temporary", "rate_limited", "access_refused", "unexpected_response"
]
_CheckpointReason = Literal["busy", "mismatch", "damaged", "io", "cleaned"]


class FedstatError(Exception):
    """Base error for all fedstatru operations.

    Retry automatically only when ``retryable`` is True. If ``retry_after``
    is set, wait at least that many seconds even before a manual retry.
    ``reason`` is a category for service and checkpoint errors, otherwise None.
    """

    reason: str | None = None
    retryable: bool = False
    retry_after: float | None = None

    def _with_message(self, message: str):
        return type(self)(message)


class ServiceError(FedstatError):
    """Fedstat HTTP or transport failure.

    Inspect ``reason`` (``temporary``, ``rate_limited``, ``access_refused``,
    ``unexpected_response``), ``http_status``, ``retryable`` and
    ``retry_after``. Only ``temporary`` and ``rate_limited`` qualify for
    automatic retries. ``http_status`` is ``None`` when no response arrived.
    """

    reason: _ServiceReason
    _default_reason: _ServiceReason = "unexpected_response"

    def __init__(
        self,
        message: str,
        *,
        reason: _ServiceReason | None = None,
        retry_after: float | None = None,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason or self._default_reason
        self.retryable = self.reason in ("temporary", "rate_limited")
        self.retry_after = retry_after
        self.http_status = http_status

    def _with_message(self, message: str, error_type=None):
        return (error_type or type(self))(
            message,
            reason=self.reason,
            retry_after=self.retry_after,
            http_status=self.http_status,
        )


class TimeLimitExceeded(FedstatError, TimeoutError):
    """Invocation ``time_limit`` reached (always retryable).

    ``retry_after`` gives a known pending wait in seconds when available.
    """

    retryable = True

    def __init__(self, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after

    def _with_message(self, message: str):
        return type(self)(message, retry_after=self.retry_after)


class MetadataError(FedstatError):
    """Indicator or catalog page could not be parsed reliably."""


class MetadataChanged(MetadataError):
    """Indicator metadata changed or conflicts with the frozen selection.

    Review the selection and revision before retrying. A stale download
    directory requires a new job.
    """


class InvalidSelection(FedstatError, ValueError):
    """Invalid filter choices, ambiguous label, part limit or budget refusal.

    Correct the filters, narrow the scope, raise ``max_parts`` after reviewing
    :meth:`Indicator.plan`, or increase ``time_limit`` before trying again.
    """

    def __init__(self, message: str = "", *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after

    def _with_message(self, message: str):
        return type(self)(message, retry_after=self.retry_after)


class CheckpointError(FedstatError):
    """Download directory error.

    Inspect ``reason`` (``busy``, ``mismatch``, ``damaged``, ``io``,
    ``cleaned``). Only ``busy`` is retryable.
    """

    reason: _CheckpointReason

    def __init__(
        self,
        message: str,
        *,
        reason: _CheckpointReason = "io",
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.retryable = reason == "busy"

    def _with_message(self, message: str):
        return type(self)(message, reason=self.reason)
