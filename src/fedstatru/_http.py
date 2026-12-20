"""One synchronous, process-wide gate for all Fedstat requests."""

import math
import random
import re
import ssl
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from functools import cached_property
from html import unescape
from importlib.metadata import version
from threading import Lock
from types import MappingProxyType

import httpx

from .errors import ServiceError, TimeLimitExceeded

REFUSAL_COOLDOWN = 300


def _validate_options(
    *,
    timeout: float | httpx.Timeout,
    proxy: str | httpx.Proxy | None,
    headers: Mapping[str, str] | None,
    user_agent: str | None,
    verify: bool | str | ssl.SSLContext,
    cert: str | tuple[str, str] | tuple[str, str, str] | None,
    trust_env: bool,
) -> tuple[httpx.Headers, httpx.Timeout, httpx.Proxy | None]:
    if not isinstance(trust_env, bool):
        raise TypeError("HttpOptions.trust_env must be a bool")
    if not isinstance(verify, (bool, str, ssl.SSLContext)):
        raise TypeError(
            "HttpOptions.verify must be a bool, CA bundle path or ssl.SSLContext"
        )
    if user_agent is not None and not isinstance(user_agent, str):
        raise TypeError("HttpOptions.user_agent must be a string or None")
    if headers is not None and not isinstance(headers, Mapping):
        raise TypeError("HttpOptions.headers must be a mapping or None")
    if cert is not None and not (
        isinstance(cert, str)
        or (
            isinstance(cert, tuple)
            and len(cert) in (2, 3)
            and all(isinstance(part, str) for part in cert)
        )
    ):
        raise TypeError(
            "HttpOptions.cert must be a path, 2- or 3-tuple of paths, or None"
        )
    # HTTPX configuration errors may quote a proxy URL or header value.
    field = "headers or user_agent"
    try:
        merged = httpx.Headers(
            {
                "User-Agent": f"fedstatru/{version('fedstatru')}",
                "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.7",
            }
        )
        if headers is not None:
            merged.update(headers)
        if user_agent is not None:
            merged["User-Agent"] = user_agent
        for key, value in merged.raw:
            if (
                not re.fullmatch(rb"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key)
                or re.search(rb"[\x00\r\n]", value)
                or value != value.strip(b" \t")
            ):
                raise ValueError
        field = "timeout"
        checked_timeout = httpx.Timeout(timeout)
        for limit in checked_timeout.as_dict().values():
            if limit is not None and (
                type(limit) not in (float, int) or not math.isfinite(limit) or limit < 0
            ):
                raise ValueError
        field = "proxy"
        checked_proxy: httpx.Proxy | None = None
        if proxy is not None:
            checked_proxy = (
                proxy if isinstance(proxy, httpx.Proxy) else httpx.Proxy(proxy)
            )
            if not checked_proxy.url.host:
                raise ValueError
        return merged, checked_timeout, checked_proxy
    except (
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OSError,
        ImportError,
        httpx.InvalidURL,
    ):
        raise ValueError(f"Invalid HttpOptions. Check {field}.") from None


@dataclass(frozen=True, slots=True)
class HttpOptions:
    """HTTP client settings shared by all network functions in ``fedstatru``.

    Credentials in ``proxy`` and custom ``headers`` are redacted in ``repr()``
    and validation error messages. Invalid values raise ``ValueError`` or
    ``TypeError`` immediately on construction.

    Attributes
    ----------
    timeout
        Per-request HTTPX timeout in seconds or an ``httpx.Timeout``. Defaults to 180 s.
    proxy
        Optional proxy URL string or ``httpx.Proxy``.
    headers
        Optional extra HTTP headers merged with the default ``User-Agent`` and
        ``Accept-Language``.
    user_agent
        Optional custom ``User-Agent`` string.
    verify
        TLS verification setting: bool, CA bundle path, or ``ssl.SSLContext``.
    cert
        Optional client certificate path or tuple.
    trust_env
        Whether to read system proxy/certificate environment variables. Defaults to True.
    """

    timeout: float | httpx.Timeout = 180.0
    proxy: str | httpx.Proxy | None = None
    headers: Mapping[str, str] | None = None
    user_agent: str | None = None
    verify: bool | str | ssl.SSLContext = True
    cert: str | tuple[str, str] | tuple[str, str, str] | None = None
    trust_env: bool = True

    def __post_init__(self) -> None:
        if self.headers is not None and not isinstance(self.headers, Mapping):
            raise TypeError("HttpOptions.headers must be a mapping or None")
        frozen_headers = (
            MappingProxyType(dict(self.headers)) if self.headers is not None else None
        )
        _, checked_timeout, _ = _validate_options(
            timeout=self.timeout,
            proxy=self.proxy,
            headers=frozen_headers,
            user_agent=self.user_agent,
            verify=self.verify,
            cert=self.cert,
            trust_env=self.trust_env,
        )
        if isinstance(self.timeout, httpx.Timeout):
            # Keep the validated copy, independent of the caller's mutable timeout.
            object.__setattr__(self, "timeout", checked_timeout)
        object.__setattr__(self, "headers", frozen_headers)

    def __hash__(self) -> int:
        # Even on a frozen dataclass, HTTPX timeout fields can still be edited.
        headers_key = (
            tuple(sorted(self.headers.items())) if self.headers is not None else None
        )
        return hash(
            (
                self.proxy,
                headers_key,
                self.user_agent,
                self.verify,
                self.cert,
                self.trust_env,
            )
        )

    def __repr__(self) -> str:
        parts = [f"timeout={self.timeout!r}"]
        if self.proxy is not None:
            parts.append("proxy='<redacted>'")
        if self.headers:
            parts.append(f"headers=<redacted ({len(self.headers)})>")
        if self.user_agent is not None:
            parts.append(f"user_agent={self.user_agent!r}")
        if self.verify is not True:
            parts.append(f"verify={self.verify!r}")
        if self.cert is not None:
            parts.append("cert='<configured>'")
        if not self.trust_env:
            parts.append("trust_env=False")
        return f"HttpOptions({', '.join(parts)})"


_CODE = re.compile(
    r"<(script|style|noscript|template)\b[^>]*>.*?</\1\s*>|<!--.*?-->",
    re.IGNORECASE | re.DOTALL,
)
_CHALLENGE_TEXT = re.compile(
    r"access denied|captcha|turnstile"
    r"|\bverify\b.{0,40}\b(?:human|robot)\b"
    r"|\bподтвердите\b.{0,40}\b(?:не робот|человек)\b"
    r"|\bдоступ запрещ[её]н\b",
    re.IGNORECASE,
)
# A rendered widget, not an element ID: every Fedstat page has an empty
# <div id="questionCaptcha"> for its help-desk form.
_CHALLENGE_CONTROL = re.compile(
    r"<(?:div|iframe|input)\b[^>]*?"
    r"(?:\bdata-sitekey\s*="
    r"|\bsrc\s*=\s*[\"']?[^\"'\s>]*(?:recaptcha|hcaptcha|turnstile)"
    r"|\bname\s*=\s*[\"']?[^\"'\s>]*(?:captcha|turnstile))",
    re.IGNORECASE,
)


def _challenge(prefix: bytes) -> bool:
    """Look for an access check in visible text and widgets, never in scripts or IDs."""
    markup = _CODE.sub(" ", prefix.decode("utf-8", errors="replace"))
    # Tags can split a visible prompt, e.g. "Verify <b>you are</b> human".
    text = " ".join(unescape(re.sub(r"<[^<>]*>", " ", markup)).split())
    return bool(_CHALLENGE_TEXT.search(text) or _CHALLENGE_CONTROL.search(markup))


_TOKEN_REJECTION = re.compile(
    rb"\b(?:invalid|expired|rejected)[ ._-]*(?:csrf[ ._-]*)?token\b"
    rb"|\b(?:csrf|token)\b[\s:._-]+(?:(?:has|is|already|been|was|verification|validation)[\s:._-]+)*"
    rb"(?:expired|invalid|used|failed|rejected|mismatch)\b",
    re.IGNORECASE,
)


class TemporaryFailure(ServiceError):
    """A transport failure, rate limit or server outage."""

    _default_reason = "temporary"


class ReadTimeout(TemporaryFailure):
    """A sent request stalled while waiting for the response."""


class InterruptedTransfer(TemporaryFailure):
    """A successful response started transferring data but did not finish."""


def refuse(message: str, status: int, retry_after: float | None) -> None:
    cooldown = max(REFUSAL_COOLDOWN, retry_after or 0)
    _pacer.next_request = max(_pacer.next_request, time.monotonic() + cooldown)
    raise ServiceError(
        message, reason="access_refused", retry_after=cooldown, http_status=status
    ) from None


def reject(status: int, retry_after: float | None = None) -> None:
    if status in (408, 429) or 500 <= status < 600:
        raise TemporaryFailure(
            f"Fedstat returned HTTP {status}. Try later.",
            reason="rate_limited" if status == 429 else "temporary",
            http_status=status,
            retry_after=retry_after,
        ) from None
    if status in (401, 403):
        refuse(f"Fedstat refused access (HTTP {status}).", status, retry_after)
    raise ServiceError(
        f"Unexpected HTTP {status} from Fedstat.",
        http_status=status,
        retry_after=retry_after,
    ) from None


def client(http: HttpOptions | None = None) -> httpx.Client:
    if http is not None and not isinstance(http, HttpOptions):
        raise TypeError(
            "http must be a fedstatru.HttpOptions instance, "
            "e.g. fedstatru.HttpOptions(timeout=90)."
        )
    options = http or HttpOptions()
    headers, timeout, proxy = _validate_options(
        timeout=options.timeout,
        proxy=options.proxy,
        headers=options.headers,
        user_agent=options.user_agent,
        verify=options.verify,
        cert=options.cert,
        trust_env=options.trust_env,
    )
    kwargs: dict[str, object] = {
        "headers": headers,
        "timeout": timeout,
        "follow_redirects": False,
        "verify": options.verify,
        "trust_env": options.trust_env,
    }
    if proxy is not None:
        kwargs["proxy"] = proxy
    if options.cert is not None:
        kwargs["cert"] = options.cert
    # HTTPX configuration errors may quote a proxy URL, certificate path or header.
    try:
        return httpx.Client(**kwargs)  # type: ignore[arg-type]
    except (
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OSError,
        ImportError,
        httpx.InvalidURL,
    ):
        raise ValueError(
            "Invalid HttpOptions. Check TLS, certificate or proxy settings."
        ) from None


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    if value.isascii() and value.isdecimal():
        return int(value)
    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (OverflowError, TypeError, ValueError):
        return 0


class _Pacer:
    def __init__(self):
        self.next_request = self.next_heavy = 0.0

    def delay(self, now: float, heavy: bool) -> float:
        deadline = (
            max(self.next_request, self.next_heavy) if heavy else self.next_request
        )
        return max(0, deadline - now)

    def finished(self, now: float, heavy: bool, cooldown: float = 0) -> None:
        self.next_request = max(
            self.next_request, now + max(random.uniform(2, 5), cooldown)
        )
        if heavy:
            self.next_heavy = now + random.uniform(30, 60)


_lock = Lock()
_pacer = _Pacer()


def remaining(deadline: float | None, *, retry_after: float | None = None) -> float:
    seconds = deadline - time.monotonic() if deadline is not None else float("inf")
    if seconds <= 0:
        raise TimeLimitExceeded(
            "Invocation time limit reached. Increase time_limit.",
            retry_after=retry_after,
        ) from None
    return seconds


def pause(
    seconds: float, deadline: float | None, progress: Callable | None, operation=None
) -> None:
    slept = False
    try:
        if seconds >= remaining(deadline):
            raise TimeLimitExceeded("Required wait exceeds time_limit. Try later.")
        if seconds:
            if progress:
                progress("wait", seconds=round(seconds, 2), operation=operation)
                start = time.monotonic()
            try:
                time.sleep(seconds)
                slept = True
            finally:
                if progress:
                    progress(
                        "slept", seconds=time.monotonic() - start, operation=operation
                    )
        remaining(deadline)
    except TimeLimitExceeded as exc:
        if seconds and not slept:
            exc.retry_after = seconds
        if progress and seconds:
            progress("wait_exceeded", wait_seconds=round(seconds, 2), blocked=not slept)
        raise


def _timeout(timeout: httpx.Timeout, seconds: float) -> httpx.Timeout:
    return httpx.Timeout(
        **{
            name: seconds if limit is None else min(limit, seconds)
            for name, limit in timeout.as_dict().items()
        }
    )


@dataclass(repr=False)
class Payload:
    status_code: int
    content_type: str
    content: bytes
    retry_after: float | None = None

    @cached_property
    def html(self) -> bool:
        return self.content_type == "text/html" or bool(
            re.search(rb"<!doctype\s+html|<html", self.content[:65536], re.IGNORECASE)
        )

    def check_access(self, *, metadata: bool = False) -> bool:
        """Stop on refusal. Return True only for a renewable token error."""
        if self.status_code == 200 and not self.html:
            return False
        # Normal indicator pages may include a hidden verification dialog.
        if metadata and self.status_code == 200 and b"left_columns" in self.content:
            return False
        prefix = self.content[:65536]
        if _challenge(prefix):
            refuse(
                "Fedstat returned an access check or refusal. Stop and try later.",
                self.status_code,
                self.retry_after,
            )
        if (
            not metadata
            and self.status_code in (200, 302, 400, 401, 403, 413, 500, 502, 503, 504)
            and (
                _TOKEN_REJECTION.search(prefix)
                # Access refusals and server errors can contain ordinary CSRF fields.
                or (
                    self.status_code in (200, 302, 400, 413)
                    and b"csrf" in prefix.lower()
                )
            )
        ):
            return True
        if re.search(rb"\bforbidden\b", prefix, re.IGNORECASE):
            refuse(
                "Fedstat returned an access check or refusal. Stop and try later.",
                self.status_code,
                self.retry_after,
            )
        if self.status_code in (401, 403):
            reject(self.status_code, self.retry_after)
        return False


def _content_category(mime: str) -> str:
    if mime in ("text/xml", "application/xml"):
        return "xml"
    return {
        "application/json": "json",
        "text/html": "html",
        "text/plain": "text",
        "application/octet-stream": "binary",
        "application/vnd.ms-excel": "excel",
    }.get(mime, "other")


def request(
    session: httpx.Client,
    method: str,
    url: str,
    *,
    deadline=None,
    progress=None,
    **kwargs,
) -> Payload:
    """Serialize the wait and the complete response, including failed attempts."""
    heavy = method != "GET"
    stage = (
        "metadata" if not heavy else ("preview" if "dataGrid.do" in url else "export")
    )
    if progress:
        progress("request_pending", operation=stage)
    try:
        if not _lock.acquire(
            timeout=remaining(deadline) if deadline is not None else -1
        ):
            raise TimeLimitExceeded("Time limit reached waiting for another request.")
    except TimeLimitExceeded:
        if progress:
            progress("blocked", reason="gate")
        raise
    try:
        pause(_pacer.delay(time.monotonic(), heavy), deadline, progress, stage)
        if deadline is not None:
            kwargs["timeout"] = _timeout(session.timeout, remaining(deadline))
        if progress:
            progress("request", method=method, stage=stage)
            started = time.monotonic()
        cooldown = 0.0
        chunks = []
        status = None
        received = 0
        finished = False
        try:
            with session.stream(method, url, **kwargs) as response:
                status = response.status_code
                cooldown = _retry_after(response.headers.get("Retry-After"))
                mime = (
                    response.headers.get("Content-Type", "")
                    .split(";")[0]
                    .strip()
                    .lower()
                )
                if progress:
                    progress(
                        "response",
                        http_status=status,
                        content_category=_content_category(mime),
                        retry_after=cooldown or None,
                    )
                for chunk in response.iter_bytes():
                    received += len(chunk)
                    remaining(deadline)
                    chunks.append(chunk)
                finished = True
                payload = Payload(status, mime, b"".join(chunks), cooldown or None)
                # Publish a refusal deadline before releasing the request gate.
                payload.check_access(metadata=not heavy)
                remaining(deadline)
                return payload
        except (TimeLimitExceeded, httpx.RequestError) as exc:
            if progress and isinstance(exc, httpx.RequestError):
                progress(
                    "transport_error", operation=stage, transport=type(exc).__name__
                )
            # A partial body cannot establish a renewable token rejection.
            # Honor refusal and rate-limit headers even if our budget ran out.
            if status == 429 or (status in (401, 403) and not finished):
                reject(status, cooldown or None)
            if isinstance(exc, TimeLimitExceeded):
                exc.retry_after = cooldown or None
                raise
            if not isinstance(
                exc,
                (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError),
            ):
                raise ServiceError(
                    f"Fedstat request failed ({type(exc).__name__}).",
                    http_status=status,
                    retry_after=cooldown or None,
                ) from None
            remaining(deadline, retry_after=cooldown or None)
            if status is not None and status != 200:
                reject(status, cooldown or None)
            failure = TemporaryFailure
            if isinstance(exc, httpx.ReadTimeout):
                failure = ReadTimeout
            elif chunks:
                failure = InterruptedTransfer
            raise failure(
                f"Fedstat request failed ({type(exc).__name__}). Try later.",
                http_status=status,
                retry_after=cooldown or None,
            ) from None
        finally:
            end = time.monotonic()
            _pacer.finished(end, heavy, cooldown)
            if progress:
                progress(
                    "transfer",
                    duration_seconds=end - started,
                    bytes_read=received,
                    finished=finished,
                )
    finally:
        _lock.release()
