from email.utils import formatdate
from time import time
from types import SimpleNamespace

import httpx
import pytest

import fedstatru
from fedstatru import _http
from fedstatru._export import RefreshRequired, _check_response


@pytest.mark.parametrize(
    "status, body",
    [
        (401, b""),
        (403, b"Forbidden"),
        (401, b'<input type="hidden" name="csrf-token">'),
        (403, b'<meta name="csrf-token"><h1>Forbidden</h1>'),
        (200, b"<html>CAPTCHA</html>"),
        (503, b"Access denied"),
        (302, b"<html>Access denied</html>"),
    ],
)
def test_refusal_delays_every_request_and_preserves_retry_after(
    monkeypatch, status, body
):
    pacer = _http._Pacer()
    monkeypatch.setattr(_http, "_pacer", pacer)
    monkeypatch.setattr(_http, "time", SimpleNamespace(monotonic=lambda: 10))
    with pytest.raises(fedstatru.ServiceError) as error:
        _check_response(_http.Payload(status, "text/html", body), is_export=True)
    assert type(error.value) is fedstatru.ServiceError
    pacer.finished(10, heavy=True)
    assert pacer.delay(10, False) == pacer.delay(10, True) == 300
    pacer.finished(10, heavy=False, cooldown=600)
    with pytest.raises(fedstatru.ServiceError):
        _http.reject(403)
    assert pacer.delay(10, False) == pacer.delay(10, True) == 600


@pytest.mark.parametrize(
    "status, body",
    [
        (403, b"<html>Forbidden: invalid token</html>"),
        (401, b"CSRF token has expired"),
        (403, b"Invalid CSRF token"),
    ],
)
def test_expired_token_does_not_start_access_cooldown(monkeypatch, status, body):
    pacer = _http._Pacer()
    monkeypatch.setattr(_http, "_pacer", pacer)
    response = _http.Payload(status, "text/html", body)
    with pytest.raises(RefreshRequired):
        _check_response(response, is_export=True)
    assert pacer.next_request == 0


def test_intervening_get_preserves_heavy_deadline():
    pacer = _http._Pacer()
    assert pacer.delay(0, heavy=True) == 0
    pacer.finished(10, heavy=True)
    assert 2 <= pacer.delay(10, heavy=False) <= 5
    heavy_at = 10 + pacer.delay(10, heavy=True)
    assert 40 <= heavy_at <= 70
    assert pacer.delay(16, heavy=False) == 0
    pacer.finished(17, heavy=False)
    assert pacer.delay(17, heavy=True) == pytest.approx(heavy_at - 17)
    assert pacer.delay(heavy_at, heavy=True) == 0


def test_late_get_and_server_cooldown_can_extend_both_waits():
    pacer = _http._Pacer()
    pacer.finished(0, heavy=True)
    pacer.finished(pacer.next_heavy - 1, heavy=False)
    assert 1 <= pacer.delay(pacer.next_heavy, heavy=True) <= 4
    pacer.finished(70, heavy=True, cooldown=_http._retry_after("90"))
    assert pacer.delay(71, heavy=False) == pacer.delay(71, heavy=True) == 89
    assert pacer.delay(160, heavy=True) == 0
    assert _http._retry_after("invalid") == 0
    assert _http._retry_after(formatdate(time() + 120, usegmt=True)) == pytest.approx(
        120, abs=2
    )


def test_client_settings_without_sending_requests():
    with _http.client(fedstatru.HttpOptions(trust_env=False)) as session:
        assert session.headers["User-Agent"] == f"fedstatru/{fedstatru.__version__}"
    raw_headers = {"X-Example": "custom"}
    options = fedstatru.HttpOptions(
        headers=raw_headers,
        user_agent="my-client",
        timeout=httpx.Timeout(30, connect=5),
        trust_env=False,
        proxy="http://secret-user:secret-pass@localhost:8080",
    )
    raw_headers["X-Example"] = "mutated"
    assert "secret-user" not in repr(options)
    assert "secret-pass" not in repr(options)
    assert "custom" not in repr(options)
    assert "proxy='<redacted>'" in repr(options)
    assert "headers=<redacted (1)>" in repr(options)
    with _http.client(options) as session:
        assert not session.follow_redirects
        assert session.headers["User-Agent"] == "my-client"
        assert session.headers["X-Example"] == "custom"
        assert session.headers["Accept-Language"].startswith("ru-RU")
        assert session.timeout.connect == 5 and session.timeout.read == 30
    assert options.user_agent == "my-client"
    assert options.headers == {"X-Example": "custom"}


def test_http_options_rejects_dicts_and_redacts_validation_errors():
    with pytest.raises(TypeError, match="HttpOptions"):
        _http.client({"timeout": 30})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="headers") as err:
        fedstatru.HttpOptions(headers={"Authorization": "Bearer secret\nvalue"})
    assert "secret" not in str(err.value)
    with pytest.raises(ValueError, match="proxy") as err:
        fedstatru.HttpOptions(proxy="http://secret-user:secret-pass@:8080")
    assert "secret" not in str(err.value)
    with pytest.raises(ValueError, match="timeout"):
        fedstatru.HttpOptions(timeout=-1)
    with pytest.raises(TypeError, match="trust_env"):
        fedstatru.HttpOptions(trust_env="no")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="verify"):
        fedstatru.HttpOptions(verify=123)  # type: ignore[arg-type]


def test_http_options_is_hashable_with_headers_and_timeout():
    a = fedstatru.HttpOptions(
        timeout=httpx.Timeout(30, connect=5),
        headers={"B": "2", "A": "1"},
        proxy="http://localhost:8080",
    )
    b = fedstatru.HttpOptions(
        timeout=httpx.Timeout(30.0, connect=5.0),
        headers={"A": "1", "B": "2"},
        proxy="http://localhost:8080",
    )
    assert a == b and hash(a) == hash(b)
    assert len({a, b}) == 1
    c = fedstatru.HttpOptions(headers={"A": "1"})
    d = fedstatru.HttpOptions(headers=None)
    assert c != d and len({c, d}) == 2


def test_http_options_timeout_mutation_keeps_dictionary_lookup_stable():
    timeout = httpx.Timeout(30.0, connect=5.0)
    options = fedstatru.HttpOptions(timeout=timeout, headers={"A": "1"})
    saved_hash = hash(options)
    cache = {options: "saved"}
    timeout.read = 1.0
    assert isinstance(options.timeout, httpx.Timeout)
    assert options.timeout.read == 30.0
    assert hash(options) == saved_hash and cache[options] == "saved"
    options.timeout.read = 2.0
    assert hash(options) == saved_hash and cache[options] == "saved"


def test_discovery_preserves_transport_category_without_a_response(monkeypatch):
    monkeypatch.setattr(_http, "pause", lambda *_: None)

    def fail(*args, **kwargs):
        raise httpx.ConnectError("private-proxy")

    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(httpx.Client, "send", fail)
    with pytest.raises(fedstatru.ServiceError) as caught:
        fedstatru.indicator(31074)
    assert caught.value.reason == "temporary" and caught.value.retryable
    assert caught.value.http_status is None and caught.value.retry_after is None
    assert "private-proxy" not in str(caught.value)


def test_invocation_expires_without_clearing_shared_cooldown(monkeypatch):
    pacer = _http._Pacer()
    pacer.finished(10, heavy=True, cooldown=75)
    monkeypatch.setattr(_http, "_pacer", pacer)
    monkeypatch.setattr(_http, "time", SimpleNamespace(monotonic=lambda: 20))
    with pytest.raises(fedstatru.TimeLimitExceeded, match="wait"):
        _http.request(None, "GET", "", deadline=84)
    assert pacer.delay(20, heavy=False) == pacer.delay(20, heavy=True) == 65
    assert not _http._lock.locked()


def test_budget_checked_again_after_sleep(monkeypatch):
    pacer = _http._Pacer()
    pacer.next_heavy = 10
    monkeypatch.setattr(_http, "_pacer", pacer)
    times = iter([8, 8, 8, 12])
    waits = []
    monkeypatch.setattr(
        _http,
        "time",
        SimpleNamespace(monotonic=lambda: next(times), sleep=waits.append),
    )
    with pytest.raises(fedstatru.TimeLimitExceeded, match="limit"):
        _http.request(None, "POST", "", deadline=11)
    assert waits == [2]
    assert pacer.next_heavy == 10
    assert not _http._lock.locked()


def test_remaining_time_caps_httpx_timeouts_without_extending_shorter_limits():
    timeout = httpx.Timeout(None, connect=2, read=30)
    assert _http._timeout(timeout, 10).as_dict() == {
        "pool": 10,
        "connect": 2,
        "read": 10,
        "write": 10,
    }


@pytest.mark.parametrize(
    "option", ["follow_redirects", "retries", "transport", "event_hooks"]
)
def test_forbid_bypassing_pacing_or_redirect_policy(option):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        fedstatru.HttpOptions(**{option: True})  # type: ignore[call-arg]


@pytest.mark.parametrize("code", ["", " ", "..", True, None])
def test_invalid_indicator_rejected_before_request(code):
    with pytest.raises((TypeError, ValueError), match="indicator ID"):
        fedstatru.indicator(code)
