"""Offline checks of export decisions and retry state."""

from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from time import monotonic

import pytest

import fedstatru
from fedstatru import _export, _http
from fedstatru._recovery import DEFAULT_RECOVERY_PAUSES, _Recovery, _retry
from fedstatru.fetch import _read_parts
from fedstatru.indicator import _page_data

FIXTURES = Path(__file__).parent / "fixtures"
HTML = (FIXTURES / "indicator.html").read_text(encoding="utf-8")
PAGE, TOKEN = _page_data("31074", HTML)
ROOT = PAGE.select({"Year": "*", "Area": "First"})
DATA = fedstatru.read_sdmx(FIXTURES / "generic.xml", values="raw")
REDIRECT = _http.Payload(302, "text/html", b"")


@pytest.mark.parametrize("status", [500, 502, 503])
@pytest.mark.parametrize(
    "body", [b"Unavailable", b'<input type="hidden" name="csrf-token">']
)
def test_repeated_export_error_splits_only_the_failed_part(monkeypatch, status, body):
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    response = _http.Payload(status, "text/html", body)
    attempts = []

    def read(part):
        years = list(dict(part.fields[1].values))
        attempts.append(years)
        if len(years) > 1:
            _export._check_response(response, is_export=True)
        return DATA.filter(DATA["Time"] == years[0])

    _read_parts(
        ROOT, 2, lambda part: _retry(lambda: read(part), 2, monotonic() + 10, False)
    )
    assert attempts == [["2024", "2025"], ["2024", "2025"], ["2024"], ["2025"]]


def test_gateway_timeout_with_csrf_field_still_counts_as_timeout():
    response = _http.Payload(504, "text/html", b'<meta name="csrf-token">')
    with pytest.raises(_export.ExportTimeout):
        _export._check_response(response, is_export=True)


def test_server_error_with_explicit_token_rejection_still_renews():
    response = _http.Payload(503, "text/html", b"CSRF token expired")
    with pytest.raises(_export.RefreshRequired):
        _export._check_response(response, is_export=True)


@pytest.mark.parametrize(
    "status, export", [(500, False), (502, False), (503, False), (429, True)]
)
def test_preview_and_rate_limit_never_split_or_use_long_fetch_waits(
    monkeypatch, status, export
):
    waits = []
    monkeypatch.setattr(_http, "pause", lambda delay, *_: waits.append(delay))

    def fail():
        _export._check_response(
            _http.Payload(status, "text/plain", b""), is_export=export
        )

    with pytest.raises(fedstatru.ServiceError) as error:
        _retry(fail, 2, monotonic() + 10, False)
    assert type(error.value) is fedstatru.ServiceError
    assert len(waits) == 1 and 1 <= waits[0] <= 2


@pytest.mark.parametrize("schedule", [(), (60, 120, 240), (90, 90, 120, 180)])
@pytest.mark.parametrize("status", [503, 200])
def test_outage_guard_spans_children_and_bounds_splits(monkeypatch, schedule, status):
    waits, sizes = [], []
    monkeypatch.setattr(_http, "pause", lambda delay, *_: waits.append(delay))
    recovery = _Recovery(schedule)
    html = HTML.replace(
        "2024: {", "2022: {title:'2022'}, 2023: {title:'2023'}, 2024: {"
    )
    page, _ = _page_data("31074", html)
    root = page.select({"Year": "*", "Area": "*"})

    def read(part):
        def fail():
            sizes.append(len(part.fields[1].values) * len(part.fields[2].values))
            _export._check_response(
                _http.Payload(status, "text/html", b"<html>"), is_export=True
            )

        return _retry(fail, 2, monotonic() + 600, False, recovery=recovery)

    with pytest.raises(fedstatru.ServiceError) as error:
        _read_parts(root, 8, read, persistent=True)
    assert type(error.value) is fedstatru.ServiceError
    pauses = schedule if status == 503 else ()
    assert sizes == [8, 8, 4, 4, 2, 2] + [2] * len(pauses)
    assert [w for w in waits if w >= 60] == list(pauses)


def test_download_recovery_respects_deadline():
    def fail():
        _http.reject(503)

    with pytest.raises(fedstatru.TimeLimitExceeded, match="wait"):
        _retry(
            fail,
            1,
            monotonic() + 10,
            False,
            recovery=_Recovery(DEFAULT_RECOVERY_PAUSES),
        )


def unexpected_preview():
    pytest.fail("Unexpected additional preview")


@pytest.mark.parametrize("status", [302, 413, 504])
@pytest.mark.parametrize("empty", [None, True])
def test_refusal_wins_over_redirect_and_size_handling(status, empty):
    denied = _http.Payload(status, "text/html", b"<html>Access denied</html>")
    with pytest.raises(fedstatru.ServiceError, match="refusal") as error:
        _export._export_empty(denied, empty, unexpected_preview)
    assert type(error.value) is fedstatru.ServiceError


def test_plain_redirect_accepts_explicit_zero_and_reuses_preview():
    def preview():
        return _export.preview_empty(b'{"results":[],"__count":0}')

    assert _export._export_empty(REDIRECT, None, preview)
    assert _export._export_empty(REDIRECT, preview(), unexpected_preview)


def test_explicit_token_rejection_cannot_confirm_empty_or_trigger_split():
    response = _http.Payload(302, "text/html", b"<html>Invalid token</html>")
    with pytest.raises(_export.RefreshRequired) as error:
        _export._export_empty(response, True, unexpected_preview)
    assert type(error.value) is _export.RefreshRequired


def test_explicit_size_rejection_still_allows_immediate_subdivision():
    with pytest.raises(_export.SmallerExport):
        _export._export_empty(
            _http.Payload(413, "text/plain", b""), None, unexpected_preview
        )


def test_repeated_nonempty_redirect_splits_into_exact_singletons(monkeypatch):
    monkeypatch.setattr(_http, "pause", lambda *args: None)
    attempts = []

    def read(part):
        years = list(dict(part.fields[1].values))
        attempts.append(years)
        if len(years) > 1:
            _export._export_empty(REDIRECT, False, unexpected_preview)
        return DATA.filter(DATA["Time"] == years[0])

    frames = _read_parts(
        ROOT, 2, lambda part: _retry(lambda: read(part), 2, monotonic() + 10, False)
    )
    assert attempts == [["2024", "2025"], ["2024", "2025"], ["2024"], ["2025"]]
    assert [frame["Time"].to_list() for frame in frames] == [["2024"], ["2025"]]


def test_repeated_nonempty_redirect_on_singleton_raises(monkeypatch):
    monkeypatch.setattr(_http, "pause", lambda *args: None)

    def redirect():
        _export._export_empty(REDIRECT, None, lambda: False)

    with pytest.raises(fedstatru.ServiceError, match="cannot split"):
        _read_parts(
            PAGE.select(PAGE.defaults),
            1,
            lambda part: _retry(redirect, 2, monotonic() + 10, False),
        )


@pytest.mark.parametrize("redirect_first", [True, False])
def test_only_ambiguous_rejection_after_refresh_can_split(monkeypatch, redirect_first):
    monkeypatch.setattr(_http, "pause", lambda *args: None)
    errors = [_export.NonemptyRedirect("redirect"), _export.RefreshRequired("token")]
    if not redirect_first:
        errors.reverse()

    def reject():
        raise errors.pop(0)

    with pytest.raises(fedstatru.ServiceError) as error:
        _retry(reject, 2, monotonic() + 10, False)
    expected = fedstatru.ServiceError if redirect_first else _export.SmallerExport
    assert type(error.value) is expected
    assert not errors


@pytest.mark.parametrize("renamed", [False, True])
def test_failed_export_renews_token_within_two_attempts(monkeypatch, renamed):
    # Exercise fetch's retry state using only local metadata and parsed fixture rows.
    fetch = import_module("fedstatru.fetch")
    html = HTML.replace("fixture-token", "renewed")
    fresh = _page_data("31074", html.replace("First", "Renamed") if renamed else html)
    pages = iter([(PAGE, TOKEN), fresh, fresh])  # discovery, refresh, final check
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(_http, "pause", lambda *args: None)
    monkeypatch.setattr(fetch, "_get_page", lambda *args, **kwargs: next(pages))
    tokens = []

    def read(session, part, page, token, **kwargs):
        tokens.append(token)
        if len(tokens) == 1:
            raise _http.TemporaryFailure("Connection dropped before the first byte")
        return DATA.filter(DATA["Time"] == part.fields[1].values[0][1])

    monkeypatch.setattr(fetch, "export", read)
    if renamed:
        with pytest.raises(fedstatru.MetadataChanged, match="Labels"):
            fedstatru.fetch(ROOT, values="raw", part_size=1)
        assert tokens == [TOKEN]
    else:
        assert fedstatru.fetch(ROOT, values="raw", part_size=1).equals(DATA)
        assert tokens == [TOKEN, fresh[1], fresh[1]]


@pytest.mark.parametrize("first", [_export.RefreshRequired, _http.TemporaryFailure])
def test_mixed_failures_do_not_split_after_a_single_503(monkeypatch, tmp_path, first):
    engine = import_module("fedstatru.fetch")
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    monkeypatch.setattr(_http, "client", lambda _: nullcontext())
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: (PAGE, TOKEN))
    calls = []

    def read(session, part, *args, **kwargs):
        calls.append(part)
        if len(calls) == 1:
            raise first("token or connection failure")
        if len(calls) == 2:
            raise _export.ExportFailure("unavailable", http_status=503)
        return DATA

    monkeypatch.setattr(engine, "export", read)
    with pytest.raises(fedstatru.ServiceError) as error:
        fedstatru.download(ROOT, directory=tmp_path, recovery_pauses=())
    assert error.value.retryable and error.value.http_status == 503
    assert calls == [ROOT, ROOT]
    job = fedstatru.download(ROOT, directory=tmp_path, recovery_pauses=())
    assert calls == [ROOT, ROOT, ROOT]
    assert job.parts == 1 and job.collect(values="raw").equals(DATA)


def test_single_attempt_splits_on_exhausted_export_failure(monkeypatch):
    monkeypatch.setattr(_http, "pause", lambda *_: None)

    def timeout():
        raise _export.ExportTimeout("gateway", http_status=504)

    # With no recovery pauses left, exhausting max_attempts=1 splits a splittable part
    # instead of returning retryable forever in a scheduler loop.
    with pytest.raises(_export.SmallerExport, match="1 attempt"):
        _retry(timeout, 1, monotonic() + 10, False, recovery=_Recovery(()))
    # Indivisible parts remain retryable ServiceError.
    with pytest.raises(fedstatru.ServiceError) as error:
        _retry(
            timeout,
            1,
            monotonic() + 10,
            False,
            recovery=_Recovery(()),
            can_split=False,
        )
    assert type(error.value) is fedstatru.ServiceError and error.value.retryable

    # With recovery pauses configured, wait before splitting on the next failure.
    waits = []
    monkeypatch.setattr(_http, "pause", lambda seconds, *_: waits.append(seconds))
    with pytest.raises(_export.SmallerExport, match="Repeated export failures"):
        _retry(timeout, 1, monotonic() + 120, False, recovery=_Recovery((60,)))
    assert waits == [60]
