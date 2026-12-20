"""Exercise real checkpoint files with local HTML and XML fixtures only."""

import json
import logging
import os
import runpy
import sys
import tempfile
import traceback
from contextlib import nullcontext
from dataclasses import replace
from datetime import date
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import fedstatru
from fedstatru import _export, _http, _recovery, _single, _validation
from fedstatru._checkpoint import Checkpoint, Events, locked
from fedstatru._export import SmallerExport
from fedstatru.indicator import _page_data

engine = import_module("fedstatru.fetch")
FIXTURES = Path(__file__).parent / "fixtures"
HTML = (FIXTURES / "indicator.html").read_text(encoding="utf-8")
HTML = HTML.replace("<body>", "<body>Последнее обновление данных: 18.12.2026")
PAGE = _page_data("31074", HTML)
FILTERS = {"Year": "*", "Area": "First"}
DATA = fedstatru.read_sdmx(FIXTURES / "generic.xml", values="raw")


def manifest(directory):
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def events(directory):
    return [
        json.loads(line)
        for line in (directory / "events.jsonl").read_text().splitlines()
    ]


def forbid(*args, **kwargs):
    pytest.fail("Unexpected network operation")


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", lambda *args, **kwargs: PAGE)
    calls = []

    def read(session, part, page, token, **kwargs):
        years = list(dict(part.fields[1].values))
        calls.append(years)
        return DATA.filter(pl.col("Time").is_in(years))

    monkeypatch.setattr(engine, "export", read)
    return calls


def run(directory, **options):
    return fedstatru.download(31074, FILTERS, directory=directory, **options)


def log_events(caplog):
    return [r.fedstatru for r in caplog.records if r.name == "fedstatru"]


def test_info_uses_only_sanitized_indicator_id(caplog):
    caplog.set_level(logging.INFO, logger="fedstatru")
    report = Events(False, "private-id")
    report("verify")
    assert caplog.messages == ["==> Indicator ? · checking saved parts"]
    assert "indicator_id" not in log_events(caplog)[0]


def test_quiet_fetch_emits_info_and_removes_its_files(
    local, tmp_path, monkeypatch, caplog, capsys
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    caplog.set_level(logging.INFO, logger="fedstatru")
    assert fedstatru.fetch(31074, FILTERS).height == 2
    assert not list(tmp_path.iterdir()) and not capsys.readouterr().err
    history = log_events(caplog)
    assert len({e["run_id"] for e in history}) == 1
    assert len({e["job_id"] for e in history if "job_id" in e}) == 1
    assert [e["event"] for e in history] == [
        "plan",
        "part",
        "saved",
        "validate",
        "complete",
    ]
    assert [r.getMessage() for r in caplog.records if r.name == "fedstatru"] == [
        "==> Indicator 31074 · 1 part planned",
        "==> [1/1] Requesting 2 combinations",
        "    Saved 2 rows · 100% covered",
        "==> Validating saved parts",
        "==> Complete · 2 rows",
    ]


@pytest.mark.parametrize("interrupt", [False, True])
def test_fetch_keeps_only_failed_log_then_starts_fresh(
    local, tmp_path, monkeypatch, capsys, interrupt, caplog
):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    error = KeyboardInterrupt() if interrupt else fedstatru.SDMXError("private-data")
    with monkeypatch.context() as patch:
        patch.setattr(engine, "export", Mock(side_effect=[DATA.head(1), error]))
        with pytest.raises(type(error)) as caught:
            fedstatru.fetch(31074, FILTERS, part_size=1)
    (folder,) = tmp_path.iterdir()
    (path,) = folder.iterdir()
    assert path.name == "events.jsonl"
    assert str(path) in "".join(traceback.format_exception(caught.value))
    log = events(folder)
    assert log_events(caplog) == log
    assert caplog.records[-1].levelno == logging.INFO
    assert "private-data" not in caplog.text
    assert [
        r.levelno
        for r in caplog.records
        if r.name == "fedstatru" and r.fedstatru["event"] == "split"
    ] == [logging.DEBUG]
    assert not any(r.exc_info for r in caplog.records if r.name == "fedstatru")
    assert all(s not in str(log) for s in (str(tmp_path), "First", "fixture-token"))
    assert log[-1]["event"] == ("interrupted" if interrupt else "failed")
    assert log[-1]["part"] == "1.2" and log[-1]["saved_rows"] == 1
    assert "private-" not in path.read_text()
    assert [e["cause"] for e in log if e["event"] == "split"] == ["part_size"]
    assert fedstatru.fetch(31074, FILTERS, part_size=1).height == 2
    assert local == [["2024"], ["2025"]]
    assert list(tmp_path.iterdir()) == [folder] and events(folder) == log
    assert not capsys.readouterr().err


@pytest.mark.parametrize("failures", [1, 2])
def test_windows_fetch_cleanup_retries_only_final_rmdir(
    tmp_path, monkeypatch, local, failures
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    original = os.rmdir
    attempts = []

    def busy(path, **kwargs):
        attempts.append(Path(path))
        if len(attempts) <= failures:
            error = OSError("directory not empty")
            error.filename = str(path)
            error.winerror = 145
            raise error
        original(path, **kwargs)

    monkeypatch.setattr(os, "rmdir", busy)
    if failures == 1:
        assert fedstatru.fetch(31074, FILTERS).height == 2
        assert not list(tmp_path.iterdir())
    else:
        with pytest.warns(RuntimeWarning, match="Could not remove") as caught:
            assert_frame_equal(fedstatru.fetch(31074, FILTERS, values="raw"), DATA)
        assert str(attempts[0]) in str(caught[0].message)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert local == [["2024", "2025"]]


@pytest.mark.filterwarnings("error")
def test_cleanup_warning_cannot_discard_results(local, monkeypatch, caplog, tmp_path):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "rmdir", Mock(side_effect=OSError("busy")))
    assert fedstatru.fetch(31074, FILTERS).height == 2
    assert log_events(caplog)[-1]["event"] == "complete"
    assert str(tmp_path) not in str(log_events(caplog))


def test_cleanup_failure_keeps_original_error_and_log(tmp_path, monkeypatch, local):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    # Simulate a failed removal. PermissionError triggers tempfile's chmod retry.
    monkeypatch.setattr(os, "rmdir", Mock(side_effect=OSError("directory busy")))
    monkeypatch.setattr(
        engine, "export", Mock(side_effect=fedstatru.SDMXError("bad XML"))
    )
    with pytest.raises(fedstatru.SDMXError, match="bad XML") as caught:
        fedstatru.fetch(31074, FILTERS)
    (log,) = tmp_path.glob("fedstat-log-*/events.jsonl")
    assert str(log) in caught.value.__notes__[0]
    assert "Could not remove" in caught.value.__notes__[1]


def test_fetch_failed_log_preservation_keeps_original_error(
    tmp_path, monkeypatch, local
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(engine, "mkdtemp", Mock(side_effect=PermissionError("denied")))
    error = fedstatru.ServiceError("stop", reason="access_refused", retry_after=700)
    monkeypatch.setattr(engine, "_get_page", Mock(side_effect=error))
    with pytest.raises(fedstatru.ServiceError) as caught:
        fedstatru.fetch(31074, FILTERS)
    assert caught.value.retry_after == 700 and not caught.value.retryable
    assert caught.value.__cause__ is error
    assert not getattr(caught.value, "__notes__", ())
    assert not list(tmp_path.iterdir())


def test_fetch_redacts_failure_before_first_export(
    tmp_path, monkeypatch, capsys, caplog
):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    headers = {"Content-Type": "private-mime", "Set-Cookie": "private-cookie"}
    response = httpx.Response(200, headers=headers, content=b"private-body")
    monkeypatch.setattr(httpx.Client, "send", Mock(return_value=response))
    options = fedstatru.HttpOptions(
        proxy="http://private-user:private-password@private-host:8080",
        headers={"Authorization": "private-auth"},
    )
    with pytest.raises(fedstatru.MetadataError) as caught:
        fedstatru.fetch(31074, {"Area": "private-filter"}, http=options)
    (folder,) = tmp_path.iterdir()
    (path,) = folder.iterdir()
    assert str(path) in caught.value.__notes__[0]
    assert all(
        value not in path.read_text()
        for value in ("private-", "fedstat.ru", str(tmp_path))
    )
    log = events(folder)
    assert log_events(caplog) == log
    assert "private-" not in caplog.text
    assert log[-1]["retryable"] is False
    assert caplog.records[-1].levelno == logging.INFO
    assert log[-1]["parser"] == "indicator"
    assert [e["content_category"] for e in log if e["event"] == "response"] == ["other"]
    assert not capsys.readouterr().err


def test_partial_transfer_counts_decoded_bytes_and_preserves_transport(
    tmp_path, monkeypatch
):
    class Partial(httpx.SyncByteStream):
        def __iter__(self):
            yield b"private-chunk"
            raise httpx.ReadError("private-error")

    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(
        httpx.Client, "send", Mock(return_value=httpx.Response(200, stream=Partial()))
    )
    with pytest.raises(fedstatru.TimeLimitExceeded) as caught:
        run(tmp_path, time_limit=10, max_attempts=1)
    assert caught.value.retry_after == 60
    log = events(tmp_path)
    (transfer,) = [e for e in log if e["event"] == "transfer"]
    assert transfer["bytes_read"] == len(b"private-chunk") and not transfer["finished"]
    assert transfer["duration_seconds"] >= 0 and transfer["request_id"] == 1
    assert log[-1]["transport"] == "ReadError" and log[-1]["retry_after"] == 60
    assert "private-" not in (tmp_path / "events.jsonl").read_text()


SCHEDULE = Path(__file__).resolve().parents[1] / "examples" / "scheduled_cpi.py"


@pytest.mark.parametrize(
    "status, delay, expected",
    [(401, None, 300), (403, None, 300), (403, 900, 900), (429, 900, 900)],
)
@pytest.mark.parametrize("transport_timeout", [False, True])
def test_deadline_during_response_preserves_cooldown(
    status, delay, expected, transport_timeout, tmp_path, monkeypatch, delays, capsys
):
    class LateBody(httpx.SyncByteStream):
        def __iter__(self):
            delays.append(11)
            if transport_timeout:
                raise httpx.ReadTimeout("private-details")
            yield b"private-body"

    headers = {"Retry-After": str(delay)} if delay else {}
    send = Mock(return_value=httpx.Response(status, headers=headers, stream=LateBody()))
    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(fedstatru.ServiceError) as caught:
        run(tmp_path, time_limit=10)
    send.assert_called_once()
    error = caught.value
    assert error.reason == ("rate_limited" if status == 429 else "access_refused")
    assert error.retryable == (status == 429)
    assert (error.http_status, error.retry_after) == (status, expected)
    assert f"retry_after={expected}" in str(error)
    assert _http._pacer.delay(sum(delays), False) == expected
    log = events(tmp_path)
    assert log[-1]["retry_after"] == expected and log[-1]["http_status"] == status
    assert not next(e for e in log if e["event"] == "transfer")["finished"]
    monkeypatch.setattr(fedstatru, "download", Mock(side_effect=error))
    monkeypatch.setattr(sys, "argv", [SCHEDULE.name, "nightly"])
    assert runpy.run_path(str(SCHEDULE))["main"]() == (75 if status == 429 else 1)
    assert str(expected) in capsys.readouterr().err


def test_expired_successful_response_preserves_known_delay(
    tmp_path, monkeypatch, delays
):
    def late(*args, **kwargs):
        delays.append(11)
        return httpx.Response(200, headers={"Retry-After": "900"}, content=b"late")

    monkeypatch.setattr(httpx.Client, "send", late)
    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(tmp_path, time_limit=10)
    assert error.value.retry_after == 900
    assert _http._pacer.delay(sum(delays), False) == 900


def test_complete_token_rejection_still_renews(tmp_path, monkeypatch, delays):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    send = Mock(
        side_effect=[
            httpx.Response(403, text="Invalid CSRF token"),
            httpx.Response(
                200,
                headers={"Content-Type": "text/xml"},
                content=(FIXTURES / "generic.xml").read_bytes(),
            ),
        ]
    )
    monkeypatch.setattr(httpx.Client, "send", send)
    assert run(tmp_path).collect().height == 2
    assert send.call_count == 2 and sum(delays) < 300


@pytest.mark.parametrize("problem", ["unrelated", "log_only", "mismatch"])
def test_rejected_explicit_folder_keeps_its_log(local, tmp_path, monkeypatch, problem):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folder = tmp_path / "existing"
    folder.mkdir()
    path = folder / "events.jsonl"
    if problem == "mismatch":
        run(folder)
    else:
        path.write_bytes(b"other application log\n")
        if problem == "unrelated":
            (folder / "unrelated.txt").touch()
            (folder / ".fedstat.lock").touch()
    before = path.read_bytes()
    with pytest.raises(fedstatru.CheckpointError) as caught:
        fedstatru.download(37089, FILTERS, directory=folder)
    assert caught.value.reason == ("mismatch" if problem == "mismatch" else "damaged")
    assert path.read_bytes() == before
    (log,) = tmp_path.glob("fedstat-log-*/events.jsonl")
    assert str(log) in caught.value.__notes__[0]
    assert events(log.parent)[-1]["reason"] == caught.value.reason


@pytest.mark.parametrize("empty", [False, True])
def test_scheduled_republication(local, tmp_path, monkeypatch, empty):
    monkeypatch.chdir(tmp_path)
    script = tmp_path / SCHEDULE.name
    script.write_bytes(SCHEDULE.read_bytes())
    script.with_name("cpi.json").write_text(json.dumps(FILTERS))
    if empty:
        # A redirect confirmed empty by preview has no dimension columns.
        monkeypatch.setattr(
            engine,
            "export",
            lambda *a, **k: pl.DataFrame(schema={"ObsValue": pl.String}),
        )
    directory = Path("data/cpi/first")
    job = run(directory, part_size=1)
    expected = job.collect()
    assert expected.schema["ObsValue"] == pl.Float64
    if empty:
        assert expected.columns == ["Time", "ObsValue"]
    saved = {p: p.stat().st_mtime_ns for p in directory.glob("part-*.parquet")}
    target = directory.with_suffix(".parquet")
    target.write_bytes(b"previous")
    other = target.with_suffix(".partial")
    other.write_bytes(b"unrelated")
    monkeypatch.setattr(_http, "client", forbid)
    publish = runpy.run_path(str(script))["publish"]
    if empty:
        for mode in ("numeric", "raw"):
            query = job.scan(values=mode)
            output = tmp_path / f"{mode}.parquet"
            query.sink_parquet(output)
            assert_frame_equal(pl.read_parquet(output), job.collect(values=mode))
        with pytest.raises(RuntimeError, match="empty CPI"):
            publish("first")
        assert target.read_bytes() == b"previous"
        assert list(directory.parent.glob("*.partial")) == [other]
        return

    def fail(query, staging):
        staging.write_bytes(b"partial")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pl.LazyFrame, "sink_parquet", fail)
        with pytest.raises(OSError, match="disk full"):
            publish("first")
    assert target.read_bytes() == b"previous"
    assert list(directory.parent.glob("*.partial")) == [other]
    for _ in range(2):
        publish("first")
        assert_frame_equal(pl.read_parquet(target), expected)
        assert events(directory)[-1]["event"] == "reused"
    assert list(directory.parent.glob("*.partial")) == [other]
    assert other.read_bytes() == b"unrelated"
    assert saved == {p: p.stat().st_mtime_ns for p in saved}
    with pytest.raises(pytest.fail.Exception, match="network"):
        publish("second")


@pytest.mark.parametrize(
    "error, expected",
    [
        (fedstatru.ServiceError("503", reason="temporary"), 75),
        (fedstatru.ServiceError("429", reason="rate_limited", retry_after=901.1), 75),
        (fedstatru.TimeLimitExceeded(), 75),
        (fedstatru.TimeLimitExceeded(retry_after=901.1), 75),
        (fedstatru.CheckpointError("locked", reason="busy"), 75),
        (fedstatru.ServiceError("403", reason="access_refused", retry_after=901.1), 1),
        (fedstatru.CheckpointError("bad", reason="damaged"), 1),
        (fedstatru.InvalidSelection(), 1),
        (fedstatru.InvalidSelection("413", retry_after=901.1), 1),
        (fedstatru.MetadataChanged(), 1),
        (fedstatru.SDMXError(), 1),
    ],
)
def test_scheduled_retry_policy(error, expected, monkeypatch, capsys):
    monkeypatch.setattr(fedstatru, "download", Mock(side_effect=error))
    main = runpy.run_path(str(SCHEDULE))["main"]
    monkeypatch.setattr(sys, "argv", [SCHEDULE.name, "nightly"])
    assert main() == expected
    assert error.retryable is (expected == 75)
    if error.retry_after is not None and not error.retryable:
        assert "Wait at least 902s before manual retry." in capsys.readouterr().err
    elif error.retry_after is not None:
        assert "902" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", [SCHEDULE.name, "nightly", "--attempt", "3"])
    assert main() == 1


@pytest.mark.parametrize(
    "error",
    [
        fedstatru.FedstatError(),
        fedstatru.InvalidSelection(),
        fedstatru.MetadataError(),
        fedstatru.MetadataChanged(),
        fedstatru.SDMXError(),
        fedstatru.TruncatedExport(),
        fedstatru.CheckpointError("io"),
        fedstatru.CheckpointError("done", reason="cleaned"),
        fedstatru.CheckpointError("wrong", reason="mismatch"),
        fedstatru.ServiceError("unknown"),
    ],
)
def test_permanent_errors_have_safe_retry_defaults(error):
    for exc in (error, error._with_message("context")):
        assert exc.retryable is False and exc.retry_after is None


@pytest.mark.parametrize(
    "error, reason",
    [
        (fedstatru.FedstatError(), None),
        (fedstatru.TimeLimitExceeded(), None),
        (fedstatru.InvalidSelection(), None),
        (fedstatru.MetadataChanged(), None),
        (fedstatru.SDMXError(), None),
        (fedstatru.ServiceError("403", reason="access_refused"), "access_refused"),
        (fedstatru.CheckpointError("locked", reason="busy"), "busy"),
    ],
)
def test_scheduler_can_read_reason_on_any_fedstat_error(error, reason):
    assert error.reason == reason
    assert error._with_message("context").reason == reason


def test_busy_checkpoint_and_broken_logger_keep_failure(local, tmp_path, monkeypatch):
    monkeypatch.setattr(
        logging.getLogger("fedstatru"), "log", Mock(side_effect=RuntimeError("handler"))
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    folder = tmp_path / "job"
    with locked(folder), pytest.raises(fedstatru.CheckpointError) as error:
        run(folder, progress=False)
    assert error.value.reason == "busy"
    assert error.value.retryable and error.value.retry_after is None
    (failure,) = tmp_path.glob("fedstat-log-*/events.jsonl")
    assert events(failure.parent)[-1]["retryable"] is True
    assert not local


def interrupt(directory, monkeypatch, filters=FILTERS, **options):
    original = Checkpoint.save_part

    def stop(job, key, frame):
        original(job, key, frame)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "save_part", stop)
        with pytest.raises(KeyboardInterrupt):
            fedstatru.download(31074, filters, directory=directory, **options)


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.0, float("inf"), None, "200"])
def test_max_parts_requires_a_positive_integer(limit, tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "client", forbid)
    directory = tmp_path / "job"
    with pytest.raises(ValueError, match="max_parts"):
        run(directory, max_parts=limit)
    assert not directory.exists()


def test_max_parts_does_not_override_export_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "client", forbid)
    with pytest.raises(fedstatru.InvalidSelection, match="100,000"):
        run(tmp_path, part_size=100_001, max_parts=500)


@pytest.fixture
def four_years(local, monkeypatch):
    html = HTML.replace(
        "2025: {title: '2025'}",
        "2025: {title: '2025'}, 2026: {title: '2026'}, 2027: {title: '2027'}",
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: _page_data("31074", html))
    return local


@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize("progress", [True, False])
def test_advice_once_after_second_adaptive_split(
    four_years, tmp_path, monkeypatch, caplog, capsys, persistent, progress
):
    original = engine.export
    sizes = []

    def read(session, part, *args, **kwargs):
        sizes.append(engine.combinations(part))
        if sizes[-1] > 1:
            raise SmallerExport("HTTP 413")
        return original(session, part, *args, **kwargs)

    caplog.set_level(logging.INFO, logger="fedstatru")
    monkeypatch.setattr(engine, "export", read)
    if persistent:
        run(tmp_path, progress=progress)
    else:
        fedstatru.fetch(31074, FILTERS, progress=progress)
    assert sizes == [4, 2, 1, 1, 2, 1, 1]
    (advice,) = [
        r
        for r in caplog.records
        if r.name == "fedstatru" and r.fedstatru["event"] == "part_size_advice"
    ]
    assert advice.levelno == logging.INFO
    assert advice.fedstatru["failed_sizes"] == [4, 2]
    assert advice.fedstatru["suggested_part_size"] == 1
    message = advice.getMessage()
    assert "part_size=1" in message and "download()" in message
    assert ("same request and directory" if persistent else "starts fresh") in message
    assert capsys.readouterr().err.count(message) == int(progress)
    if persistent:
        assert [e for e in events(tmp_path) if e["event"] == "part_size_advice"] == [
            advice.fedstatru
        ]


def test_success_between_splits_keeps_advice_count_and_resume_keeps_work(
    four_years, tmp_path, monkeypatch
):
    original = engine.export

    def read(session, part, *args, **kwargs):
        if engine.combinations(part) > 1:
            raise SmallerExport("HTTP 413")
        if len(four_years) == 2:
            raise KeyboardInterrupt
        return original(session, part, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(engine, "export", read)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, part_size=2)
    history = events(tmp_path)
    assert [
        e["event"]
        for e in history
        if e["event"] in ("split", "saved", "part_size_advice")
    ] == ["split", "split", "saved", "saved", "split", "part_size_advice"]
    assert_frame_equal(run(tmp_path, part_size=1).collect(values="raw"), DATA)
    assert four_years == [["2024"], ["2025"], ["2026"], ["2027"]]
    assert sum(e["event"] == "part_size_advice" for e in events(tmp_path)) == 1


def test_advice_does_not_count_replayed_splits(four_years, tmp_path, monkeypatch):
    original = engine.export

    def read(session, part, *args, **kwargs):
        if engine.combinations(part) > 1:
            raise SmallerExport("HTTP 413")
        return original(session, part, *args, **kwargs)

    monkeypatch.setattr(engine, "export", read)
    interrupt(tmp_path, monkeypatch, part_size=2)
    run(tmp_path)
    assert not any(e["event"] == "part_size_advice" for e in events(tmp_path))


def test_resume_counts_saved_once_and_replans_only_pending(
    four_years, tmp_path, monkeypatch
):
    interrupt(tmp_path, monkeypatch, part_size=2)
    before = manifest(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(_http, "client", forbid)
        with pytest.raises(
            fedstatru.InvalidSelection,
            match=r"(?s)3 projected parts .*1 saved.*resume.*max_parts=3",
        ):
            run(tmp_path, part_size=1, max_parts=2)
        # Asking for larger parts cannot rejoin the saved split.
        with pytest.raises(fedstatru.InvalidSelection, match="2 projected parts"):
            run(tmp_path, max_parts=1)
    assert manifest(tmp_path) == before
    job = run(tmp_path, part_size=1, max_parts=3, preview_first=True)
    assert four_years == [["2024", "2025"], ["2026"], ["2027"]]
    assert_frame_equal(job.collect(values="raw"), DATA)
    monkeypatch.setattr(_http, "client", forbid)
    assert_frame_equal(run(tmp_path, max_parts=1).collect(values="raw"), DATA)


def test_adaptive_limit_preserves_parent_and_saved_sibling(
    four_years, tmp_path, monkeypatch
):
    original = engine.export

    def read(session, part, *args, **kwargs):
        if list(dict(part.fields[1].values)) == ["2026", "2027"]:
            raise SmallerExport("HTTP 413")
        return original(session, part, *args, **kwargs)

    monkeypatch.setattr(engine, "export", read)
    with pytest.raises(
        fedstatru.InvalidSelection,
        match=r"(?s)Splitting part 1\.2.*max_parts=2.*resume.*max_parts=3",
    ):
        run(tmp_path, part_size=2, max_parts=2)
    parts = manifest(tmp_path)["parts"]
    assert parts["1.1"]["status"] == "complete"
    assert parts["1.2"] == {"status": "pending"}
    assert len(parts) == 3
    assert four_years == [["2024", "2025"]]
    job = run(tmp_path, max_parts=3)
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert four_years == [["2024", "2025"], ["2026"], ["2027"]]


def test_resume_retains_wildcard_and_saved_part_then_reopens_offline(
    local, tmp_path, monkeypatch, capsys
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    before = manifest(tmp_path)
    assert before["status"] == "running" and before["updated"] == "2026-12-18"
    assert before["parts"]["1.2"]["status"] == "pending"
    first = tmp_path / before["parts"]["1.1"]["file"]
    stamp = first.stat().st_mtime_ns
    with pytest.raises(fedstatru.CheckpointError, match="incomplete"):
        fedstatru.Download.open(tmp_path)
    more = HTML.replace(
        "2025: {title: '2025'}", "2025: {title: '2025'}, 2026: {title: '2026'}"
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: _page_data("31074", more))
    job = run(tmp_path, preview_first=True, progress=True)
    assert not job.reused and job.updated == date(2026, 12, 18)
    assert local == [["2024"], ["2025"]]
    assert first.stat().st_mtime_ns == stamp
    assert "1 saved · 1 row · 50% covered" in capsys.readouterr().err
    assert any(e["event"] == "skip" and e["part"] == "1.1" for e in events(tmp_path))
    assert_frame_equal(job.collect(values="raw"), DATA)
    (tmp_path / "unlisted.parquet").write_bytes(b"ignore this")
    monkeypatch.setattr(_http, "client", forbid)
    reopened = run(tmp_path, progress=True)
    assert job.update_date_changed is reopened.update_date_changed is False
    assert reopened.reused and reopened.updated == job.updated
    assert (
        "==> Indicator 31074 · complete (reused offline) · 2 rows"
        in capsys.readouterr().err
    )
    log = events(tmp_path)
    starts = [e for e in log if e["event"] == "start"]
    assert len(starts) == len({e["run_id"] for e in log}) == 3
    assert [
        e["event"] for e in log if e["event"] in ("interrupted", "complete", "reused")
    ] == ["interrupted", "complete", "reused"]
    for start in starts:
        records = [e for e in log if e["run_id"] == start["run_id"]]
        assert [e for e in records if "versions" in e] == [start]
        assert set(start["versions"]) == {
            "fedstatru",
            "python",
            "httpx",
            "polars",
        }
        assert all(
            e["indicator_id"] == "31074" and e["time"].endswith("+00:00")
            for e in records
        )
        elapsed = [e["elapsed_seconds"] for e in records]
        assert elapsed == sorted(elapsed)
        assert records[-1]["job_id"] == before["job_id"]
    assert all("request_id" not in e for e in records)
    assert_frame_equal(
        reopened.collect(), fedstatru.read_sdmx(FIXTURES / "generic.xml")
    )
    with pytest.raises(fedstatru.CheckpointError, match="Different request") as error:
        fedstatru.download(31074, {**FILTERS, "Year": "2024"}, directory=tmp_path)
    assert error.value.reason == "mismatch"


def test_progress_counts_uneven_and_empty_parts_after_resume_and_split(
    local, tmp_path, monkeypatch, capsys, caplog
):
    html = HTML.replace(
        "2025: {title: '2025'}",
        ", ".join(f"{y}: {{title: '{y}'}}" for y in range(2025, 2029)),
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: _page_data("31074", html))
    interrupt(tmp_path, monkeypatch, part_size=3, progress=True)
    stopped = capsys.readouterr().err
    assert "Interrupted · 1 part saved (2 rows)" in stopped
    assert "same request and directory to resume" in stopped
    read = engine.export

    def smaller(session, part, *args, **kwargs):
        if len(part.fields[1].values) > 1:
            raise SmallerExport("HTTP 413")
        return read(session, part, *args, **kwargs)

    monkeypatch.setattr(engine, "export", smaller)
    caplog.set_level(logging.INFO, logger="fedstatru")
    job = run(tmp_path, progress=True)
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert "complete · 3 parts · 2 rows" in repr(job)
    output = capsys.readouterr()
    assert not output.out
    assert [
        r.getMessage() for r in caplog.records if r.name == "fedstatru"
    ] == output.err.splitlines()
    assert output.err.splitlines() == [
        "==> Indicator 31074 · checking saved parts",
        "==> Indicator 31074 · 2 parts planned (1 saved · 2 rows · 60% covered)",
        "==> [2/2] Requesting 2 combinations",
        "    Export failed — splitting into smaller parts (3 parts now planned)",
        "==> [2/3] Requesting 1 combination",
        "    Saved 0 rows · 80% covered",
        "==> [3/3] Requesting 1 combination",
        "    Saved 0 rows · 100% covered",
        "==> Checking metadata for changes",
        "==> Validating saved parts",
        "==> Complete · 2 rows",
    ]


def test_progress_waits_and_retries_keep_detailed_events(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    delays = iter([0, 0, 43])
    monkeypatch.setattr(_http._pacer, "delay", lambda *_: next(delays))
    monkeypatch.setattr(_http.time, "sleep", lambda seconds: None)
    responses = iter(
        [
            httpx.Response(429),
            httpx.Response(503),
            httpx.Response(
                200,
                headers={"Content-Type": "text/xml"},
                content=(FIXTURES / "generic.xml").read_bytes(),
            ),
        ]
    )
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **k: next(responses))
    run(tmp_path, progress=True)
    output = capsys.readouterr().err
    assert "Fedstat rate limit reached" in output
    assert "Temporary request failure" in output
    assert output.count("Waiting 60 s before retrying") == 1
    assert output.count("Waiting 43 s before next export") == 1
    assert "http_status" not in output
    log = events(tmp_path)
    assert [e["request_id"] for e in log if e["event"] == "request"] == [1, 2, 3]
    assert [
        e["request_id"] for e in log if e["event"] == "transfer" and e["finished"]
    ] == [1, 2, 3]
    assert sum(e["event"] == "wait" for e in log) == sum(
        e["event"] == "slept" for e in log
    )
    assert all(
        "part" not in e for e in log if e["stage"] in ("final metadata", "collection")
    )
    assert [e["http_status"] for e in events(tmp_path) if e["event"] == "response"] == [
        429,
        503,
        200,
    ]


def test_fetch_progress_never_promises_resume(local, monkeypatch, capsys):
    fedstatru.fetch(31074, FILTERS)
    assert not capsys.readouterr().err
    fedstatru.fetch(31074, FILTERS, progress=True)
    assert "Complete · 2 rows" in capsys.readouterr().err
    monkeypatch.setattr(engine, "export", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        fedstatru.fetch(31074, FILTERS, progress=True)
    message = capsys.readouterr().err
    assert "start over" in message and "resume" not in message


def test_integer_and_string_years_reopen_the_same_checkpoint(
    local, tmp_path, monkeypatch
):
    page = _page_data("31074", HTML.replace("Year", "Год"))
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: page)
    job = fedstatru.download(
        31074, {"Год": [2024, 2025], "Area": "First"}, directory=tmp_path
    )
    assert_frame_equal(job.collect(values="raw"), DATA)
    monkeypatch.setattr(_http, "client", forbid)
    assert fedstatru.download(
        31074, {"Год": ["2024", "2025"], "Area": "First"}, directory=tmp_path
    ).reused


def test_equivalent_label_requests_replay_frozen_splits(local, tmp_path, monkeypatch):
    page, token = _page_data(
        "31074", HTML.replace("Year", "Год").replace("First", "Приморский край")
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: (page, token))
    original = {" ГОД ": ["2025", "2024", "2025"], "AREA": "Приморский  край"}
    equivalent = {" area ": [" ПРИМОРСКИЙ&nbsp;край "], "Г&#1086;д": [2024, "2025"]}
    assert page.select(original) == page.select(equivalent)
    assert page.plan(equivalent, part_size=1).initial_parts == 2
    interrupt(tmp_path, monkeypatch, filters=original, part_size=1)
    before = manifest(tmp_path)
    assert before["request"]["filters"] == original
    job = fedstatru.download(31074, equivalent, directory=tmp_path)
    assert local == [["2024"], ["2025"]]
    assert_frame_equal(job.collect(values="raw"), DATA)
    after = manifest(tmp_path)
    assert after["request"] == before["request"]
    assert after["selection"] == before["selection"]
    assert after["parts"]["1.1"] == before["parts"]["1.1"]
    monkeypatch.setattr(_http, "client", forbid)
    assert fedstatru.download(31074, equivalent, directory=tmp_path).reused
    for code, years in [(37089, [2024, 2025]), (31074, 2024), (31074, "*")]:
        with pytest.raises(fedstatru.CheckpointError) as caught:
            fedstatru.download(code, {**original, " ГОД ": years}, directory=tmp_path)
        assert caught.value.reason == "mismatch"
    assert manifest(tmp_path) == after


def test_legacy_literal_star_cannot_reopen_as_wildcard(local, tmp_path, monkeypatch):
    page, token = _page_data("31074", HTML.replace("First", " * "))
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: (page, token))
    choices = {"Year": "2024", "Area": " * "}
    fresh = tmp_path / "fresh"
    fedstatru.download(31074, choices, directory=fresh)
    assert manifest(fresh)["request"]["filters"]["Area"] == "*"
    assert len(Checkpoint.open(fresh).root.fields[2].values) == 2
    monkeypatch.setattr(_http, "client", forbid)
    assert fedstatru.download(
        31074, {**choices, "Area": ["&#42;"]}, directory=fresh
    ).reused

    # A v1 job with the same original spelling could have selected only ID 1.
    area = page._fields[2]
    root = page.select(choices)
    legacy = replace(
        root, fields=(*root.fields[:2], replace(area, values=area.values[:1]))
    )
    request = {"indicator_id": "31074", "filters": choices}
    job = Checkpoint.start(tmp_path, request, legacy, page.updated, 50000)
    job.save_part("1", DATA.head(1))
    job.data["status"] = "complete"
    job.commit()
    before = manifest(tmp_path)
    for star in ("*", " * ", "&#42;"):
        with pytest.raises(
            fedstatru.CheckpointError, match="Ambiguous legacy"
        ) as caught:
            fedstatru.download(31074, {**choices, "Area": star}, directory=tmp_path)
        assert caught.value.reason == "mismatch"
    assert manifest(tmp_path) == before


def test_selection_reuse_compares_ids_only(local, tmp_path, monkeypatch):
    selection = PAGE[0].select(FILTERS)
    fedstatru.download(selection, directory=tmp_path)
    monkeypatch.setattr(_http, "client", forbid)
    indicator, year, area = selection.fields
    reordered = replace(year, title="Год", values=year.values[::-1])
    same = replace(selection, fields=(area, reordered, indicator))
    assert fedstatru.download(same, directory=tmp_path).reused
    for other in [replace(area, id="42"), replace(area, values=(("42", "First"),))]:
        with pytest.raises(fedstatru.CheckpointError, match="Different request"):
            fedstatru.download(
                replace(selection, fields=(indicator, year, other)), directory=tmp_path
            )


@pytest.mark.parametrize("year", [True, [" * ", "2024"], ["2024", False], []])
def test_invalid_choices_do_not_reuse_checkpoint(local, tmp_path, monkeypatch, year):
    run(tmp_path)
    monkeypatch.setattr(_http, "client", forbid)
    with pytest.raises(fedstatru.InvalidSelection):
        fedstatru.download(31074, {**FILTERS, "Year": year}, directory=tmp_path)


@pytest.mark.parametrize(
    "bad",
    [
        ["Area"],
        {"": "*"},
        {"Area": []},
        {"Area": ["First", "&nbsp;"]},
        {"Area": {}},
        {"Area": {"1": " "}},
        {"Area": {"bad": "First"}},
        {"Area": {"1": ["First"]}},
        {"Area": 1},
        {"Год": [2024, False]},
        {"Area": ["&#42;", "First"]},
        {"Area": "*", " AREA&nbsp;": "First"},
    ],
)
def test_invalid_filter_shapes_stop_before_io(bad, tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "client", forbid)
    for call in (
        lambda: PAGE[0].select(bad),
        lambda: PAGE[0].plan(bad),
        lambda: fedstatru.fetch(31074, bad),
        lambda: fedstatru.download(31074, bad, directory=tmp_path / "job"),
        lambda: fedstatru.codes(31074, bad),
        lambda: fedstatru.export_excel(31074, bad, path=tmp_path / "bad.xls"),
    ):
        with pytest.raises(fedstatru.InvalidSelection):
            call()
    assert not list(tmp_path.iterdir())


def test_id_label_pairs_preserve_request_identity(local, tmp_path, monkeypatch):
    def download(area):
        return fedstatru.download(31074, {**FILTERS, "Area": area}, directory=tmp_path)

    download({"1": "First", "2": "Second"})
    monkeypatch.setattr(_http, "client", forbid)
    assert download({"2": " second ", "1": "FIRST"}).reused
    for different in (
        {"1": "First"},
        {"1": "Second", "2": "First"},
        ["First", "Second"],
    ):
        with pytest.raises(fedstatru.CheckpointError, match="Different request"):
            download(different)


def test_tuple_and_list_requests_are_equivalent(local, tmp_path, monkeypatch):
    filters = {**FILTERS, "Area": ("First", "Second")}
    fedstatru.download(31074, filters, directory=tmp_path)
    monkeypatch.setattr(_http, "client", forbid)
    assert fedstatru.download(
        31074, {**FILTERS, "Area": ["First", "Second"]}, directory=tmp_path
    ).reused


def test_unknown_choice_among_valid_labels_stops_before_post(
    local, tmp_path, monkeypatch
):
    monkeypatch.setattr(_single, "_get_page", lambda *a, **kw: PAGE)
    monkeypatch.setattr(_single, "request_file", forbid)
    monkeypatch.setattr(engine, "export", forbid)
    bad = {**FILTERS, "Area": ["First", "Secon"]}
    for call in (
        lambda: fedstatru.fetch(31074, bad, preview_first=True),
        lambda: fedstatru.download(31074, bad, directory=tmp_path, preview_first=True),
        lambda: fedstatru.codes(31074, bad),
        lambda: fedstatru.export_excel(31074, bad, path=tmp_path / "bad.xls"),
    ):
        with pytest.raises(
            fedstatru.InvalidSelection, match=r"(?s)Secon.*Area.*Second.*ind\.values"
        ):
            call()
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize(
    "years, wrong", [(2024, "2025"), (2024, "2099"), ("*", "2025")]
)
def test_wrong_year_stops_before_saving_a_leaf(years, wrong, tmp_path, monkeypatch):
    page = _page_data("31074", HTML.replace("Year", " ГОД "))
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", lambda *a, **kw: page)
    xml = (FIXTURES / "generic.xml").read_bytes().replace(b"2025", wrong.encode())
    request = Mock(return_value=_http.Payload(200, "text/xml", xml))
    monkeypatch.setattr(_export, "request_file", request)
    with pytest.raises(fedstatru.MetadataChanged, match=rf"Part 1.*{wrong}.*2024"):
        fedstatru.download(
            31074, {"Год": years, "Area": "First"}, directory=tmp_path, part_size=1
        )
    request.assert_called_once()
    assert not list(tmp_path.glob("*.parquet"))
    assert manifest(tmp_path)["status"] == "stale"


@pytest.mark.parametrize("requested, other", [("2023/24", "2025"), ("2025", "2023/24")])
def test_known_unselected_mixed_years_fail_before_save(
    requested, other, tmp_path, monkeypatch
):
    page = _page_data(
        "31074", HTML.replace("Year", "Год").replace("'2024'", "'2023/24'")
    )
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", lambda *a, **kw: page)
    xml = (FIXTURES / "generic.xml").read_bytes().replace(b"2024", b"2023/24")
    request = Mock(return_value=_http.Payload(200, "text/xml", xml))
    monkeypatch.setattr(_export, "request_file", request)
    with pytest.raises(fedstatru.MetadataChanged, match=f"Part 1.*{other}"):
        fedstatru.download(
            31074, {"Год": requested, "Area": "First"}, directory=tmp_path
        )
    request.assert_called_once()
    assert not list(tmp_path.glob("*.parquet"))
    assert manifest(tmp_path)["status"] == "stale"


@pytest.mark.parametrize("status", ["running", "complete"])
def test_legacy_sibling_year_preserves_evidence_before_http(
    tmp_path, monkeypatch, status
):
    monkeypatch.setattr(_http, "client", forbid)
    page = _page_data(
        "37089",
        HTML.replace("31074", "37089")
        .replace("Year", "Год")
        .replace("2024", "2010")
        .replace("2025", "2011"),
    )[0]
    selection = page.select({"Год": "*", "Area": "First"})
    saved = Checkpoint.start(
        tmp_path, {"selection": selection._to_dict()}, selection, None, 1
    )
    saved.record_split("1", 1, 2)
    frame = fedstatru.read_sdmx(FIXTURES / "fedstat-37089.xml", values="raw").sort(
        "Time"
    )
    # Swap both years. The root, row count, checksums and global keys still agree.
    saved.save_part("1.1", frame.tail(1))
    if status == "complete":
        saved.save_part("1.2", frame.head(1))
        saved.data["status"] = status
        saved.commit()
    files = [tmp_path / "manifest.json", *tmp_path.glob("*.parquet")]
    before = [p.read_bytes() for p in files]
    with pytest.raises(
        fedstatru.CheckpointError, match=r"Part 1\.1.*2011.*2010"
    ) as error:
        fedstatru.download(selection, directory=tmp_path)
    assert error.value.reason == "damaged"
    if status == "complete":
        job = fedstatru.Download(
            tmp_path, "37089", saved.data["job_id"], True, None, 1, 1, selection
        )
        for read in (job.scan, job.collect, lambda: fedstatru.cleanup(job)):
            with pytest.raises(fedstatru.CheckpointError, match="2011"):
                read()
    assert [p.read_bytes() for p in files] == before


def test_scheduled_runs_reuse_only_the_same_directory(
    local, tmp_path, monkeypatch, capsys
):
    no_date = _page_data("31074", HTML.replace("18.12.2026", "unknown"))
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: no_date)
    first = run(tmp_path / "run-1", progress=False)
    assert not first.reused and first.updated is None
    with monkeypatch.context() as patch:
        patch.setattr(_http, "client", forbid)
        reopened = run(first.directory, progress=False)
    assert reopened.reused and reopened.updated is None
    assert events(first.directory)[-1]["event"] == "reused"
    assert not run(tmp_path / "run-2", progress=False).reused
    assert len(local) == 2
    assert not capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        {"retries": 3},
        {"proxy": "invalid://private-name:private-password@localhost"},
        {"headers": {"Authorization": "private-header\ninvalid"}},
        {"timeout": "private-option"},
        {"timeout": -1},
        {"trust_env": "false"},
        {"verify": 1},
    ],
)
def test_invalid_http_options_leave_no_job(options, tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "request", forbid)
    directory = tmp_path / "new"
    with pytest.raises((TypeError, ValueError), match="http_options") as error:
        run(directory, http_options=options)
    assert "private-" not in "".join(traceback.format_exception(error.value))
    assert not directory.exists()


def test_pacing_deadline_before_any_request(tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http._pacer, "delay", lambda *_: 120)
    monkeypatch.setattr(httpx.Client, "stream", forbid)
    with pytest.raises(fedstatru.TimeLimitExceeded, match="wait_seconds=120") as caught:
        run(tmp_path, time_limit=10)
    assert caught.value.retry_after == 120
    assert all("request_id" not in e for e in events(tmp_path))
    record = events(tmp_path)[-1]
    assert record["operation"] == "metadata" and record["attempt"] == 1
    assert "transport" not in record and "proxy_configured" not in record


@pytest.mark.parametrize(
    "preview", [True, False], ids=["preview-before-export", "metadata-retry"]
)
def test_unsent_request_does_not_inherit_http_status(tmp_path, monkeypatch, preview):
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    delays = iter([0, 50])
    monkeypatch.setattr(_http._pacer, "delay", lambda *_: next(delays))
    monkeypatch.setattr(_http.time, "sleep", lambda seconds: None)
    if preview:
        monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    status = 200 if preview else 503
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda *a, **k: httpx.Response(status, json={"results": [{}], "__count": 1}),
    )

    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(tmp_path, preview_first=preview, time_limit=10)
    log = events(tmp_path)
    assert [e["stage"] for e in log if e["event"] == "request"] == [
        "preview" if preview else "metadata"
    ]
    assert [e["http_status"] for e in log if e["event"] == "response"] == [status]
    wait, failed = log[-2:]
    assert wait["event"] == "wait_exceeded" and failed["event"] == "failed"
    assert failed["operation"] == ("export" if preview else "metadata")
    assert failed["attempt"] == (1 if preview else 2)
    assert failed["wait_seconds"] == 50
    assert "http_status" not in failed and "http_status" not in str(error.value)


@pytest.mark.parametrize("expired", [True, False], ids=["before-lock", "during-lock"])
def test_preview_then_lock_timeout_leaves_unsent_export_pending(
    tmp_path, monkeypatch, expired
):
    gate = Mock()
    gate.acquire.side_effect = [True, False]
    clock = SimpleNamespace(monotonic=lambda: 0)
    if expired:
        gate.release.side_effect = lambda: setattr(
            clock, "monotonic", lambda: float("inf")
        )
    monkeypatch.setattr(_http, "_lock", gate)
    monkeypatch.setattr(_http, "time", clock)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(
        httpx.Client,
        "send",
        lambda *a, **k: httpx.Response(200, json={"results": [{}], "__count": 1}),
    )
    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(tmp_path, preview_first=True)
    assert gate.acquire.call_count == (1 if expired else 2)
    assert error.value.retry_after is None
    gate.release.assert_called_once()
    log = events(tmp_path)
    assert [e["stage"] for e in log if e["event"] == "request"] == ["preview"]
    assert [e["http_status"] for e in log if e["event"] == "response"] == [200]
    assert log[-1]["event"] == "failed"
    assert (log[-1]["operation"], log[-1]["attempt"]) == ("export", 1)
    assert "operation=export attempt=1" in str(error.value)
    assert "http_status" not in log[-1] and "http_status" not in str(error.value)
    assert Checkpoint.open(tmp_path).parts == {"1": {"status": "pending"}}
    clock.monotonic = lambda: 0
    monkeypatch.setattr(engine, "export", lambda *a, **k: DATA)
    assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)


@pytest.mark.parametrize(
    "status, delay, reason, retryable, expected_delay",
    [
        (403, None, "access_refused", False, 300),
        (403, 700, "access_refused", False, 700),
        (429, 123, "rate_limited", True, 123),
        (503, 90, "temporary", True, 90),
        (404, None, "unexpected_response", False, None),
        (200, None, "unexpected_response", False, None),
    ],
)
def test_scheduler_can_classify_service_failures(
    tmp_path, monkeypatch, status, delay, reason, retryable, expected_delay
):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    headers = {"Retry-After": str(delay)} if delay else {}
    send = Mock(
        side_effect=lambda *a, **k: httpx.Response(
            status, headers=headers, content=b"private-body"
        )
    )
    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(fedstatru.ServiceError) as caught:
        run(tmp_path, part_size=1, preview_first=status == 429, max_attempts=1)
    error = caught.value
    assert (error.reason, error.retryable) == (reason, retryable)
    assert (error.http_status, error.retry_after) == (status, expected_delay)
    assert send.call_count == (4 if retryable else 1)
    failed = events(tmp_path)[-1]
    assert failed["event"] == "failed" and failed["reason"] == reason
    assert (
        failed["retryable"] == retryable and failed.get("retry_after") == expected_delay
    )
    assert "private-" not in "".join(traceback.format_exception(error))
    assert "private-" not in (tmp_path / "events.jsonl").read_text()


@pytest.mark.parametrize("attempts", [1, 2])
def test_server_cooldown_exceeds_budget_before_retry_or_recovery(
    tmp_path, monkeypatch, attempts
):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http.time, "sleep", forbid)
    send = Mock(return_value=httpx.Response(429, headers={"Retry-After": "120"}))
    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(fedstatru.ServiceError) as caught:
        run(tmp_path, time_limit=10, max_attempts=attempts)
    send.assert_called_once()
    error = caught.value
    assert (error.reason, error.retryable, error.http_status, error.retry_after) == (
        "rate_limited",
        True,
        429,
        120,
    )
    final = events(tmp_path)[-1]
    assert final["http_status"] == 429 and final["retry_after"] == 120
    assert not any(e["event"] in ("retry", "recovery") for e in events(tmp_path))


def test_terminal_redirect_attributes_failure_to_export(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    responses = [httpx.Response(302), httpx.Response(200, json={"results": [{}]})]
    monkeypatch.setattr(httpx.Client, "send", Mock(side_effect=responses * 2))
    with pytest.raises(fedstatru.ServiceError) as caught:
        run(tmp_path, part_size=1)
    assert caught.value.http_status == 302
    assert "operation=export attempt=2 http_status=302" in str(caught.value)
    log = events(tmp_path)
    assert [e["http_status"] for e in log if e["event"] == "response"] == [
        302,
        200,
        302,
        200,
    ]
    assert [
        (e["operation"], e["request_id"]) for e in log if e["event"] == "response"
    ] == [("export", 1), ("preview", 2), ("export", 3), ("preview", 4)]
    assert (log[-1]["operation"], log[-1]["attempt"], log[-1]["http_status"]) == (
        "export",
        2,
        302,
    )


@pytest.mark.parametrize("operation", ["metadata", "preview", "export"])
def test_timeout_preserves_last_transport_details_without_secrets(
    operation, tmp_path, monkeypatch, capsys, delays
):
    if operation != "metadata":
        monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(_http._pacer, "delay", lambda *_: 0)
    failures = iter([httpx.ConnectTimeout, httpx.ConnectError])
    secret = "http://private-user:private-password@private-host:8080"
    headers = {"Authorization": "private-key"}

    def fail(*args, **kwargs):
        raise next(failures)(secret)

    monkeypatch.setattr(httpx.Client, "stream", fail)
    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(
            tmp_path,
            time_limit=10,
            preview_first=operation == "preview",
            http=fedstatru.HttpOptions(proxy=secret, headers=headers),
        )
    wait, record = events(tmp_path)[-2:]
    assert len(delays) == 1 and 1 <= delays[0] <= 2
    assert wait["event"] == "wait_exceeded" and wait["operation"] == operation
    assert record["event"] == "failed"
    for key, value in {
        "operation": operation,
        "transport": "ConnectError",
        "attempt": 2,
        "wait_seconds": 60,
        "proxy_configured": True,
    }.items():
        assert record[key] == value
        assert f"{key}={value}" in str(error.value)
    output = "".join(traceback.format_exception(error.value)) + capsys.readouterr().err
    output += str(error.value) + (tmp_path / "events.jsonl").read_text()
    assert "private-" not in output and "fixture-token" not in output


def test_metadata_recovery_wait_after_export_connection_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http._pacer, "delay", lambda *_: 0)
    monkeypatch.setattr(_http.time, "sleep", lambda seconds: None)
    outcomes = iter(
        [
            httpx.Response(200, text=HTML),
            httpx.ConnectError("private-details"),
            httpx.Response(503),
        ]
    )

    def send(*args, **kwargs):
        result = next(outcomes)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(tmp_path, time_limit=10, progress=False)
    wait, failed = events(tmp_path)[-2:]
    assert wait["event"] == "wait_exceeded" and failed["event"] == "failed"
    assert (wait["operation"], wait["attempt"]) == ("metadata", 2)
    for key, value in {
        "operation": "metadata",
        "attempt": 2,
        "wait_seconds": 60,
        "http_status": 503,
        "transport": "ConnectError",
        "transport_operation": "export",
        "transport_attempt": 1,
    }.items():
        assert failed[key] == value
        assert f"{key}={value}" in str(error.value)
    assert "private-details" not in str(error.value)


@pytest.mark.parametrize("damage", ["bytes", "missing", "rows", "file", "dtype"])
def test_damaged_part_fails_closed_before_network(local, tmp_path, monkeypatch, damage):
    job = run(tmp_path)
    saved = Checkpoint.open(tmp_path)
    file = tmp_path / "part-1.parquet"
    if damage == "bytes":
        file.write_bytes(file.read_bytes()[:-2])
    elif damage == "missing":
        file.unlink()
    elif damage == "dtype":
        saved.save_part("1", DATA.with_columns(pl.col("Time").cast(pl.Int64)))
    else:
        saved.parts["1"][damage] = 1 if damage == "rows" else "part-2.parquet"
        saved.commit()
    monkeypatch.setattr(_http, "client", forbid)
    for check in (job.collect, job.scan, lambda: run(tmp_path)):
        with pytest.raises(fedstatru.CheckpointError) as error:
            check()
        assert error.value.reason == "damaged"


@pytest.mark.parametrize(
    "changed",
    [
        HTML.replace("First", "Renamed"),
        HTML.replace("2024: {title: '2024'}, ", ""),
    ],
)
def test_changed_metadata_on_resume_requires_new_directory(
    local, tmp_path, monkeypatch, changed
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    monkeypatch.setattr(
        engine, "_get_page", lambda *a, **k: _page_data("31074", changed)
    )
    with pytest.raises(fedstatru.MetadataChanged, match="new directory") as error:
        run(tmp_path)
    assert str(error.value).count("new directory") == 1
    assert "fresh run" not in str(error.value)
    assert not error.value.retryable
    if "2024: " not in changed:
        assert "new selection" in str(error.value)
    assert local == [["2024"]]
    assert manifest(tmp_path)["status"] == "stale"
    monkeypatch.setattr(_http, "client", forbid)
    with pytest.raises(fedstatru.MetadataChanged):
        run(tmp_path)


@pytest.mark.parametrize(
    "changed, expected",
    [
        (HTML.replace("18.12.2026", "19.12.2026"), "2026-12-19"),
        (HTML.replace("18.12.2026", ""), None),
    ],
)
def test_changed_date_on_resume_warns_and_completes(
    local, tmp_path, monkeypatch, capsys, caplog, changed, expected
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    monkeypatch.setattr(
        engine, "_get_page", lambda *a, **k: _page_data("31074", changed)
    )
    caplog.set_level(logging.INFO, logger="fedstatru")
    with pytest.warns(UserWarning, match="update date") as caught:
        job = run(tmp_path, progress=True)
    assert job.updated == date(2026, 12, 18)
    assert job.update_date_changed is True
    assert manifest(tmp_path)["status"] == "complete"
    assert manifest(tmp_path)["updated"] == "2026-12-18"
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert local == [["2024"], ["2025"]]
    notices = [e for e in events(tmp_path) if e["event"] == "update_date_changed"]
    assert len(notices) == 1
    assert notices[0]["old_updated"] == "2026-12-18"
    assert notices[0].get("new_updated") == expected
    assert len(caught) == 1
    message = str(caught[0].message)
    assert "different revisions" in message
    assert "update date" not in capsys.readouterr().err
    assert caplog.messages.count(message) == 1
    assert (
        "disappeared (was 2026-12-18)"
        if expected is None
        else "changed (2026-12-18 -> 2026-12-19)"
    ) in message


def test_failed_temp_cleanup_emits_only_one_warning(tmp_path, monkeypatch, local):
    import gc
    import warnings

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(engine, "_cleanup_fetch", Mock(side_effect=OSError("locked")))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert fedstatru.fetch(31074, FILTERS).height == 2
        gc.collect()
    assert len(caught) == 1
    assert caught[0].category is RuntimeWarning
    assert "Could not remove" in str(caught[0].message)


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("new_date", [None, date(2026, 12, 19)])
@pytest.mark.parametrize("progress", [False, True])
def test_date_change_or_loss_warns_and_completes(
    local, tmp_path, monkeypatch, capsys, refresh, new_date, progress
):
    changed = (replace(PAGE[0], updated=new_date), PAGE[1])
    page = Mock(side_effect=[PAGE, changed, changed])
    monkeypatch.setattr(engine, "_get_page", page)
    if refresh:
        original = engine.export
        calls = 0

        def expire_on_second(session, part, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise _export.RefreshRequired("expired")
            return original(session, part, *args, **kwargs)

        monkeypatch.setattr(engine, "export", expire_on_second)
        monkeypatch.setattr(_http, "pause", lambda *_: None)
    with pytest.warns(UserWarning, match="update date") as caught:
        job = run(tmp_path, part_size=1 if refresh else 2, progress=progress)
    assert job.updated == date(2026, 12, 18)
    assert job.update_date_changed is True
    assert manifest(tmp_path)["status"] == "complete"
    assert manifest(tmp_path)["updated"] == "2026-12-18"
    assert_frame_equal(job.collect(values="raw"), DATA)
    notices = [e for e in events(tmp_path) if e["event"] == "update_date_changed"]
    assert len(notices) == 1
    assert notices[0]["old_updated"] == "2026-12-18"
    assert notices[0].get("new_updated") == (new_date.isoformat() if new_date else None)
    assert len(caught) == 1
    assert "update date" not in capsys.readouterr().err
    assert (
        "disappeared (was 2026-12-18)"
        if new_date is None
        else "changed (2026-12-18 -> 2026-12-19)"
    ) in str(caught[0].message)


def test_initially_undated_job_logs_once_and_skips_warning_on_offline_reopen(
    local, tmp_path, monkeypatch, capsys
):
    missing = (replace(PAGE[0], updated=None), PAGE[1])
    page = Mock(side_effect=[missing, PAGE, PAGE])
    monkeypatch.setattr(engine, "_get_page", page)
    job = run(tmp_path, part_size=1)
    assert job.update_date_changed is None
    assert job.updated is None and manifest(tmp_path)["updated"] is None
    capsys.readouterr()
    reopened = run(tmp_path, progress=True)
    assert reopened.reused and reopened.updated is None and page.call_count == 2
    assert "no initial update date" not in capsys.readouterr().err
    notices = [e for e in events(tmp_path) if e["event"] == "update_date_unavailable"]
    assert len(notices) == 1


@pytest.mark.parametrize("integrity", [False, True])
def test_stale_commit_failure_preserves_both_errors(
    local, tmp_path, monkeypatch, integrity
):
    commit = Checkpoint.commit

    def write(job):
        if job.data["status"] == "stale":
            raise OSError("private-path")
        commit(job)

    monkeypatch.setattr(Checkpoint, "commit", write)
    if integrity:
        monkeypatch.setattr(
            engine, "_validate", Mock(side_effect=fedstatru.SDMXError("duplicate"))
        )
        expected = fedstatru.SDMXError
    else:
        renamed = _page_data("31074", HTML.replace("First", "Renamed"))
        monkeypatch.setattr(engine, "_get_page", Mock(side_effect=[PAGE, renamed]))
        expected = fedstatru.MetadataChanged
    with pytest.raises(expected, match="abandon this directory") as caught:
        run(tmp_path)
    assert isinstance(caught.value.__cause__, expected)
    assert not caught.value.retryable
    assert "private-path" in caught.value.__notes__[0]
    assert manifest(tmp_path)["status"] == "running"
    log = events(tmp_path)
    assert log[-1]["cause"] == "OSError" and log[-1]["error"] == expected.__name__
    assert "private-path" not in str(log)


@pytest.mark.parametrize("mode", ["numeric", "raw"])
@pytest.mark.parametrize("redirect", [False, True])
def test_empty_retrieval_schema_with_xml_or_confirmed_zero(
    mode, redirect, tmp_path, monkeypatch, delays
):
    xml = (FIXTURES / "generic.xml").read_bytes().split(b"<DataSet>")[
        0
    ] + b"<DataSet/></GenericData>"

    def replies():
        if redirect:
            return [
                httpx.Response(302),
                httpx.Response(200, json={"__count": 0, "results": []}),
            ]
        return [httpx.Response(200, headers={"Content-Type": "text/xml"}, content=xml)]

    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    send = Mock(side_effect=replies() + replies())
    monkeypatch.setattr(httpx.Client, "send", send)
    dtype = pl.String if mode == "raw" else pl.Float64
    expected = pl.DataFrame(schema={"Time": pl.String, "ObsValue": dtype})
    assert_frame_equal(fedstatru.fetch(31074, FILTERS, values=mode), expected)
    job = run(tmp_path)
    assert_frame_equal(job.collect(values=mode), expected)
    query = job.scan(values=mode)
    assert_frame_equal(query.collect(), expected)
    path = tmp_path / "empty.parquet"
    query.sink_parquet(path)
    assert_frame_equal(pl.read_parquet(path), expected)
    assert send.call_count == (4 if redirect else 2)
    assert pl.read_parquet(tmp_path / "part-1.parquet").columns == (
        ["ObsValue"] if redirect else fedstatru.read_sdmx(xml).columns
    )


def test_final_get_required_even_for_one_part(local, tmp_path, monkeypatch):
    pages = iter([PAGE, _page_data("31074", HTML.replace("First", "Other"))])
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: next(pages))
    with pytest.raises(fedstatru.MetadataChanged, match="final metadata") as error:
        run(tmp_path)
    assert "Labels changed" in str(error.value)
    assert str(error.value).lower().count("start") == 1
    assert manifest(tmp_path)["status"] == "stale"


def test_reused_token_rejection_switches_to_refresh(
    local, tmp_path, monkeypatch, delays
):
    html_three = HTML.replace(
        "2025: {title: '2025'}",
        "2025: {title: '2025'}, 2026: {title: '2026'}",
    )
    page_1 = _page_data("31074", html_three.replace("fixture-token", "tok1"))
    page_2 = _page_data("31074", html_three.replace("fixture-token", "tok2"))
    page_3 = _page_data("31074", html_three.replace("fixture-token", "tok3"))
    pages = iter([page_1, page_2, page_3, page_3])
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: next(pages))
    seen_tokens = []

    def read(session, part, page, token, **kwargs):
        seen_tokens.append(token[1])
        if len(seen_tokens) == 2:
            raise _export.RefreshRequired("expired")
        years = list(dict(part.fields[1].values))
        return DATA.filter(pl.col("Time").is_in(years))

    monkeypatch.setattr(engine, "export", read)
    job = run(tmp_path, part_size=1)
    assert job.rows == 2
    # Part 1 uses tok1, part 2 tries reused tok1 -> RefreshRequired -> refreshes tok2,
    # part 3 does NOT reuse tok2 -> refreshes tok3 automatically.
    assert seen_tokens == ["tok1", "tok1", "tok2", "tok3"]


def test_nonempty_redirect_does_not_force_always_refresh(
    local, tmp_path, monkeypatch, delays
):
    html_three = HTML.replace(
        "2025: {title: '2025'}",
        "2025: {title: '2025'}, 2026: {title: '2026'}",
    )
    page_1 = _page_data("31074", html_three.replace("fixture-token", "tok1"))
    page_2 = _page_data("31074", html_three.replace("fixture-token", "tok2"))
    pages = iter([page_1, page_2, page_2])
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: next(pages))
    seen_tokens = []

    def read(session, part, page, token, **kwargs):
        seen_tokens.append(token[1])
        if len(seen_tokens) == 2:
            raise _export.NonemptyRedirect("redirect")
        years = list(dict(part.fields[1].values))
        return DATA.filter(pl.col("Time").is_in(years))

    monkeypatch.setattr(engine, "export", read)
    job = run(tmp_path, part_size=1)
    assert job.rows == 2
    # tok2 is reused for part 3 because NonemptyRedirect is not a token rejection.
    assert seen_tokens == ["tok1", "tok1", "tok2", "tok2"]


@pytest.mark.parametrize("value", ["...", "1.2,3", "NaN", "-Inf", "1e999"])
def test_raw_marker_survives_numeric_failure_and_empty_part(
    local, tmp_path, monkeypatch, value
):
    marker = DATA.head(1).with_columns(ObsValue=pl.lit(value))
    parts = iter([marker, pl.DataFrame(schema={"ObsValue": pl.String})])
    monkeypatch.setattr(engine, "export", lambda *args, **kwargs: next(parts))
    job = run(tmp_path, part_size=1)
    monkeypatch.setattr(_http, "client", forbid)
    with pytest.raises(fedstatru.SDMXError, match="ObsValue"):
        job.collect()
    assert_frame_equal(job.collect(values="raw"), marker)
    with pytest.raises(fedstatru.SDMXError, match='ObsValue.*values="raw"'):
        job.scan()
    assert run(tmp_path).reused
    assert_frame_equal(job.scan(values="raw").collect(), marker)
    assert manifest(tmp_path)["parts"]["1.2"]["rows"] == 0
    fedstatru.cleanup(job)


def test_scan_checks_even_a_missing_conversion_result(local, tmp_path, monkeypatch):
    job = run(tmp_path)
    with pytest.raises(ValueError, match="numeric.*raw"):
        job.scan(values="text")
    monkeypatch.setattr(
        "fedstatru.sdmx._numeric_expr",
        lambda: pl.col("ObsValue").replace("123,4", None).cast(pl.Float64),
    )
    with pytest.raises(fedstatru.SDMXError, match="123,4"):
        job.scan()


def test_scan_blanks_and_scientific_notation(local, tmp_path, monkeypatch):
    data = DATA.with_columns(pl.Series("ObsValue", [" \t ", " -2,5e+3 "]))
    monkeypatch.setattr(engine, "export", lambda *a, **kw: data)
    job = run(tmp_path)
    assert job.scan().collect()["ObsValue"].to_list() == [None, -2500.0]
    assert_frame_equal(job.scan(values="raw").collect(), data)


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("mode", ["numeric", "raw"])
def test_lazy_scan_uses_only_verified_parts_in_manifest_order(
    four_years, tmp_path, monkeypatch, empty, mode
):
    narrow = pl.DataFrame(schema={"ObsValue": pl.String})
    data = DATA.clear() if empty else DATA
    parts = [narrow, data.head(1), narrow, data.tail(1).select(data.columns[::-1])]
    monkeypatch.setattr(engine, "export", Mock(side_effect=parts))
    directory = tmp_path / "job=[a]"
    job = run(directory, part_size=1)
    (directory / "part-9.parquet").write_bytes(b"unlisted")
    expected = job.collect(values=mode)
    monkeypatch.setattr(_http, "client", forbid)
    monkeypatch.setattr(engine, "_combine", forbid)
    query = job.scan(values=mode)
    assert isinstance(query, pl.LazyFrame)
    assert_frame_equal(query.collect(), expected)
    if mode == "numeric":
        assert_frame_equal(job.scan().collect(), expected)
    elif not empty:
        assert_frame_equal(expected, data)
    target = tmp_path / "result.parquet"
    query.sink_parquet(target)
    assert_frame_equal(pl.read_parquet(target), expected)
    if empty:
        assert expected.columns == ["Time", "ObsValue"]
    else:
        assert expected["AREA_code"].to_list() == ["001", "001"]
    counts = query.filter(pl.col("Time") == "2025").select(pl.col("ObsValue").count())
    assert counts.collect().item() == (0 if empty else 1)


@pytest.mark.parametrize("empty", [True, False])
@pytest.mark.parametrize("mode", ["numeric", "raw"])
def test_legacy_column_order_across_retrievals(
    local, tmp_path, monkeypatch, empty, mode
):
    # The old export puts codes in concept order, independently of label order.
    legacy = DATA.with_columns(
        ZONE=pl.lit("North"),
        ZONE_code=pl.lit("007"),
        EI=pl.lit("units"),
        PERIOD=pl.lit("annual"),
        NOTE=pl.Series([None, "text"]),
        FLAG=pl.lit("a"),
    ).select(
        "ZONE",
        "AREA",
        "EI",
        "NOTE",
        "ObsValue",
        "PERIOD",
        "FLAG",
        "Time",
        "AREA_code",
        "ZONE_code",
    )
    if empty:
        legacy = legacy.clear()
    columns = [
        "ZONE",
        "AREA",
        "ZONE_code",
        "AREA_code",
        "Time",
        "PERIOD",
        "EI",
        "FLAG",
        "NOTE",
        "ObsValue",
    ]
    if empty:
        columns = ["Time", "ObsValue"]
    expected = legacy.select(columns)
    if mode == "numeric":
        expected = expected.with_columns(
            pl.Series("ObsValue", [] if empty else [123.4, 125.0], dtype=pl.Float64)
        )
    parts = [legacy.head(1), legacy.tail(1).select(legacy.columns[::-1])]
    monkeypatch.setattr(engine, "export", Mock(side_effect=parts * 2))
    assert_frame_equal(
        fedstatru.fetch(31074, FILTERS, part_size=1, values=mode), expected
    )
    job = run(tmp_path / "legacy", part_size=1)
    saved = {p: p.read_bytes() for p in job.directory.glob("part-*.parquet")}
    monkeypatch.setattr(_http, "client", forbid)
    reopened = run(job.directory)
    query = reopened.scan(values=mode)
    target = tmp_path / "result.parquet"
    query.sink_parquet(target)
    for frame in (job.collect(values=mode), query.collect(), pl.read_parquet(target)):
        assert frame.columns == columns
        assert_frame_equal(frame, expected, check_exact=True)
    assert all(p.read_bytes() == data for p, data in saved.items())


def test_scan_checks_handle_and_releases_lock_before_deferred_read(local, tmp_path):
    job = run(tmp_path)
    with pytest.raises(fedstatru.CheckpointError, match="replaced"):
        replace(job, _job_id="old").scan()
    with locked(tmp_path), pytest.raises(fedstatru.CheckpointError, match="busy"):
        job.scan()
    query = job.scan()
    with locked(tmp_path):
        (tmp_path / "part-1.parquet").rename(tmp_path / "moved.parquet")
    with pytest.raises((FileNotFoundError, pl.exceptions.PolarsError)):
        query.collect()


def test_duplicate_part_keys_never_mark_job_complete(local, tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "export", lambda *args, **kwargs: DATA.head(1))
    with pytest.raises(fedstatru.SDMXError, match=r"Duplicate.*1\.1 and 1\.2"):
        run(tmp_path, part_size=1)
    assert manifest(tmp_path)["status"] == "stale"


def test_collision_checks_reuse_eager_frames_and_verify_lazy_rereads(
    local, tmp_path, monkeypatch
):
    job = run(tmp_path, part_size=1)
    monkeypatch.setattr(
        _validation,
        "_fingerprints",
        lambda keys: pl.Series([2**64 - 1], dtype=pl.UInt64),
    )
    read = Checkpoint.read_part
    calls = []

    def checked(saved, key, part, **kwargs):
        if key in calls:
            (tmp_path / f"part-{key}.parquet").write_bytes(b"changed")
        calls.append(key)
        return read(saved, key, part, **kwargs)

    monkeypatch.setattr(Checkpoint, "read_part", checked)
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert calls == ["1.1", "1.2"]
    calls.clear()
    with pytest.raises(fedstatru.CheckpointError, match="damaged part 1.1"):
        job.scan()
    assert calls == ["1.1", "1.2", "1.1"]


@pytest.mark.parametrize("empty", [False, True])
def test_finish_and_reopen_validate_without_combining(
    local, tmp_path, monkeypatch, empty
):
    expected = DATA.clear() if empty else DATA
    if empty:
        monkeypatch.setattr(engine, "export", lambda *a, **k: expected)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_combine", forbid)
        job = run(tmp_path, part_size=1)
        assert not job.reused and events(tmp_path)[-1]["rows"] == expected.height
        patch.setattr(_http, "client", forbid)
        assert run(tmp_path).reused
        assert events(tmp_path)[-1]["rows"] == expected.height
        for mode in ("numeric", "raw"):
            job.scan(values=mode).sink_parquet(tmp_path / f"{mode}.parquet")
    if empty:
        expected = expected.select("Time", "ObsValue")
    assert_frame_equal(job.collect(values="raw"), expected)
    monkeypatch.setattr(engine, "_combine", forbid)
    fedstatru.cleanup(job)


def test_interruption_during_validation_keeps_every_saved_part(
    local, tmp_path, monkeypatch
):
    read = Checkpoint.read_part

    def stop(job, key, part, **kwargs):
        if key == "1.2":
            raise KeyboardInterrupt
        return read(job, key, part, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "read_part", stop)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path, part_size=1)
    before = manifest(tmp_path)
    assert before["status"] == "running"
    assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)
    assert local == [["2024"], ["2025"]]
    assert manifest(tmp_path)["parts"] == before["parts"]


@pytest.mark.parametrize("persistent", [False, True])
def test_incompatible_second_part_stops_before_save_and_third_export(
    four_years, tmp_path, monkeypatch, persistent
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    get = Mock(wraps=engine._get_page)
    monkeypatch.setattr(engine, "_get_page", get)
    bad = (
        DATA.tail(1)
        .drop("AREA")
        .with_columns(extra=pl.lit("x"), Time=pl.col("Time").cast(pl.Int64))
    )
    export = Mock(side_effect=[DATA.head(1), bad])
    monkeypatch.setattr(engine, "export", export)
    saved = []
    save = Checkpoint.save_part

    def record(job, key, frame):
        saved.append(key)
        save(job, key, frame)

    monkeypatch.setattr(Checkpoint, "save_part", record)
    folder = tmp_path / "job"
    with pytest.raises(fedstatru.SDMXError) as caught:
        if persistent:
            run(folder, part_size=1)
        else:
            fedstatru.fetch(31074, FILTERS, part_size=1)
    assert not caught.value.retryable
    for detail in (
        "31074, export",
        "Part 1.2",
        "reference part 1.1",
        "missing ['AREA']",
        "extra ['extra']",
        "changed types ['Time']",
        "diagnostic log",
        "one export",
    ):
        assert detail in str(caught.value)
    assert get.call_count == 1 and export.call_count == 2
    assert saved == ["1.1"]
    message = str(caught.value)
    assert message.count("one export") == 1
    assert "start a fresh download" not in message
    assert ("new directory if you change the selection" in message) is persistent
    if persistent:
        assert manifest(folder)["status"] == "stale"
        assert manifest(folder)["parts"]["1.2"] == {"status": "pending"}
        assert not (folder / "part-1.2.parquet").exists()
        before = (folder / "part-1.1.parquet").read_bytes()
        monkeypatch.setattr(_http, "client", forbid)
        with pytest.raises(fedstatru.MetadataChanged, match="new directory"):
            run(folder)
        assert (folder / "part-1.1.parquet").read_bytes() == before
    else:
        (folder,) = tmp_path.iterdir()
        assert list(folder.iterdir()) == [folder / "events.jsonl"]
    failure = events(folder)[-1]
    assert failure["event"] == "failed" and failure["saved_parts"] == 1
    assert failure["part"] == "1.2" and failure["parser"] == "values_or_schema"


@pytest.mark.parametrize("already_saved", [False, True])
def test_resume_checks_schema_during_existing_reads(
    four_years, tmp_path, monkeypatch, already_saved
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    bad = DATA.tail(1).drop("AREA")
    if already_saved:
        Checkpoint.open(tmp_path).save_part("1.2", bad)
        monkeypatch.setattr(_http, "client", forbid)
    before = {p: p.read_bytes() for p in tmp_path.glob("*.parquet")}
    original = Checkpoint.read_part
    reads = []

    def read(job, key, part, **kwargs):
        reads.append(key)
        return original(job, key, part, **kwargs)

    monkeypatch.setattr(Checkpoint, "read_part", read)
    export = Mock(return_value=bad)
    monkeypatch.setattr(engine, "export", export)
    with pytest.raises(fedstatru.SDMXError, match=r"1\.2.*1\.1.*missing") as caught:
        run(tmp_path)
    assert ("resume" if already_saved else "export") in str(caught.value)
    assert reads == (["1.1", "1.2"] if already_saved else ["1.1"])
    assert export.call_count == (0 if already_saved else 1)
    assert manifest(tmp_path)["status"] == "stale"
    assert {p: p.read_bytes() for p in tmp_path.glob("*.parquet")} == before


def test_empty_parts_never_set_or_reset_the_reference(
    four_years, tmp_path, monkeypatch
):
    frames = [
        DATA.clear().with_columns(unrelated=pl.lit("x")),
        DATA.head(1),
        pl.DataFrame(schema={"ObsValue": pl.String}),
        DATA.tail(1).drop("AREA"),
    ]
    monkeypatch.setattr(engine, "export", Mock(side_effect=frames))
    with pytest.raises(fedstatru.SDMXError, match=r"1\.4.*reference part 1\.2"):
        run(tmp_path, part_size=1)
    assert manifest(tmp_path)["parts"]["1.4"] == {"status": "pending"}


@pytest.mark.parametrize("problem", ["duplicate", "labels", "schema"])
def test_distant_conflicts_fail_on_finish_reopen_and_collect(
    four_years, tmp_path, monkeypatch, problem
):
    first = DATA.head(1).with_columns(
        PERIOD=pl.lit("Q1"),
        flag=pl.lit(None, dtype=pl.String),
        other_code=pl.col("AREA_code"),
        other=pl.lit("Distinct dimension"),
    )
    # Only Time, PERIOD or the nullable attribute distinguishes each valid row.
    last = first.with_columns(flag=pl.lit("revised")).select(first.columns[::-1])
    frames = [
        first,
        first.with_columns(Time=pl.lit("2025")),
        first.with_columns(PERIOD=pl.lit("Q2")),
        last,
    ]
    monkeypatch.setattr(engine, "export", Mock(side_effect=frames))
    job = run(tmp_path, part_size=1)
    assert run(tmp_path).reused and job.collect().height == 4
    if problem == "duplicate":
        bad = last.with_columns(
            flag=pl.lit(None, dtype=pl.String), ObsValue=pl.lit("999")
        )
        error, match = fedstatru.SDMXError, r"Duplicate.*1\.1 and 1\.4"
    elif problem == "labels":
        bad = last.with_columns(AREA=pl.lit("Conflicting"))
        error, match = fedstatru.MetadataChanged, "labels"
    else:
        bad = last.drop("flag")
        error, match = fedstatru.SDMXError, "schemas"
    # Keep the checksum and row count valid to exercise global validation.
    saved = Checkpoint.open(tmp_path)
    saved.save_part("1.4", bad)
    with pytest.raises(error, match=match):
        job.collect()
    with pytest.raises(error, match=match):
        job.scan()
    with pytest.raises(error, match=match):
        run(tmp_path)
    saved.data["status"] = "running"
    saved.commit()
    with pytest.raises(error, match=match):
        run(tmp_path)
    assert manifest(tmp_path)["status"] == "stale"


def test_incomplete_job_checks_saved_parquet_before_network(
    local, tmp_path, monkeypatch
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    (tmp_path / "part-1.1.parquet").write_bytes(b"damaged")
    monkeypatch.setattr(_http, "client", forbid)
    with pytest.raises(fedstatru.CheckpointError, match="damaged") as error:
        run(tmp_path)
    assert error.value.reason == "damaged"


@pytest.mark.parametrize(
    "pauses",
    [
        None,
        60,
        "60",
        b"AB",
        {60, 90},
        iter([60]),
        (False,),
        (60, True),
        (59.99,),
        (61, 60),
        (60, "90"),
        (float("nan"),),
        (float("inf"),),
    ],
)
def test_invalid_recovery_schedule_precedes_io(tmp_path, monkeypatch, pauses):
    monkeypatch.setattr(_http, "client", forbid)
    directory = tmp_path / "job"
    with pytest.raises((TypeError, ValueError), match="recovery_pauses"):
        run(directory, recovery_pauses=pauses)
    assert not directory.exists()


@pytest.fixture
def delays(monkeypatch):
    waits = []
    clock = SimpleNamespace(monotonic=lambda: sum(waits), sleep=waits.append)
    for module in (engine, _recovery, _http, import_module("fedstatru.indicator")):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    return waits


@pytest.mark.parametrize("phase", ["_combine", "_numeric_values", "_validate"])
def test_last_local_phase_can_finish_after_deadline(
    phase, tmp_path, local, monkeypatch, delays
):
    original = getattr(engine, phase)

    def slow(*args, **kwargs):
        delays.append(11)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, phase, slow)
    if phase == "_validate":
        assert not run(tmp_path, time_limit=10).reused
        monkeypatch.setattr(_http, "client", forbid)
        assert run(tmp_path, time_limit=10).reused
        assert delays == [11, 11]
    else:
        assert fedstatru.fetch(31074, FILTERS, time_limit=10).height == 2
        # Windows may need the final rmdir retry after assembling the frame.
        assert delays in ([11], [11, 0.05])


def test_expired_budget_does_not_bypass_validation(
    tmp_path, local, monkeypatch, delays
):
    def invalid(*args):
        delays.append(11)
        raise fedstatru.SDMXError("duplicate")

    monkeypatch.setattr(engine, "_validate", invalid)
    with pytest.raises(fedstatru.SDMXError, match="duplicate"):
        run(tmp_path, time_limit=10)
    assert manifest(tmp_path)["status"] == "stale"


def test_expired_before_required_final_get_can_resume(
    tmp_path, local, monkeypatch, delays
):
    original = Checkpoint.save_part
    page = Mock(return_value=PAGE)
    monkeypatch.setattr(engine, "_get_page", page)

    def save(*args):
        original(*args)
        delays.append(11)

    monkeypatch.setattr(Checkpoint, "save_part", save)
    with pytest.raises(fedstatru.TimeLimitExceeded, match="final metadata"):
        run(tmp_path, time_limit=10)
    assert page.call_count == 1
    assert manifest(tmp_path)["status"] == "running"
    assert manifest(tmp_path)["parts"]["1"]["status"] == "complete"
    assert run(tmp_path).collect().height == 2
    assert page.call_count == 3 and len(local) == 1


@pytest.mark.parametrize("status", [504, 503, None, 413])
def test_over_cap_preserves_pending_parent_for_same_cap_resume(
    status, tmp_path, monkeypatch, delays
):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)

    def fail(*args, **kwargs):
        if status is None:
            raise httpx.ReadTimeout("private")
        return httpx.Response(status, headers={"Retry-After": "70"})

    send = Mock(side_effect=fail)
    monkeypatch.setattr(httpx.Client, "send", send)
    definite = status == 413
    with pytest.raises(
        fedstatru.InvalidSelection if definite else fedstatru.ServiceError
    ) as caught:
        run(tmp_path, max_parts=1, recovery_pauses=())
    log = events(tmp_path)
    assert not any(e["event"] == "split" for e in log)
    assert manifest(tmp_path)["parts"] == {"1": {"status": "pending"}}
    assert send.call_count == (1 if definite else 2)
    assert log[-1]["retryable"] is caught.value.retryable is not definite
    assert log[-1]["event"] == "failed"
    assert (
        caught.value.retry_after
        == log[-1].get("retry_after")
        == (70 if status else None)
    )
    if definite:
        assert "max_parts=2" in str(caught.value)
        return
    error = caught.value
    assert error.reason == log[-1]["reason"] == "temporary"
    assert error.http_status == log[-1].get("http_status") == status
    assert "same max_parts" in str(error) and "raise max_parts" in str(error)
    assert "lower part_size" in str(error)
    assert log[-1]["attempt"] == 2 and log[-1]["operation"] == "export"
    assert isinstance(error.__cause__.__cause__, SmallerExport)
    assert sum(delays) >= (70 if status else 30)
    monkeypatch.setattr(engine, "export", Mock(return_value=DATA))
    assert_frame_equal(run(tmp_path, max_parts=1).collect(values="raw"), DATA)
    assert set(manifest(tmp_path)["parts"]) == {"1"}


def test_fetch_413_at_part_limit_preserves_cooldown(tmp_path, monkeypatch, delays):
    years = ", ".join(f"{y}: {{title: '{y}'}}" for y in range(2000, 2040))
    page = _page_data(
        "31074", HTML.replace("2024: {title: '2024'}, 2025: {title: '2025'}", years)
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: page)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    send = Mock(return_value=httpx.Response(413, headers={"Retry-After": "900"}))
    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(
        fedstatru.InvalidSelection, match="21 parts.*download"
    ) as caught:
        fedstatru.fetch(31074, FILTERS, part_size=2)
    send.assert_called_once()
    (folder,) = tmp_path.glob("fedstat-log-*")
    failed = events(folder)[-1]
    assert failed["event"] == "failed"
    assert failed["retryable"] is caught.value.retryable is False
    assert failed["retry_after"] == caught.value.retry_after == 900


@pytest.mark.parametrize("attempts", [1, 2])
def test_timeout_retries_same_export_with_fresh_token(
    local, tmp_path, monkeypatch, delays, attempts
):
    page = Mock(side_effect=[PAGE, (PAGE[0], ("name", "renewed")), PAGE])
    monkeypatch.setattr(engine, "_get_page", page)
    if attempts == 1:
        # Exhausting max_attempts=1 with no recovery pauses splits a splittable
        # part instead of looping forever as a retryable error.
        export = Mock(
            side_effect=[_export.ExportTimeout("timeout"), DATA.head(1), DATA.tail(1)]
        )
        monkeypatch.setattr(engine, "export", export)
        assert (
            run(tmp_path, max_attempts=attempts, recovery_pauses=()).collect().height
            == 2
        )
        assert not delays
        assert [call.args[3] for call in export.call_args_list] == [
            PAGE[1],
            ("name", "renewed"),
            ("name", "renewed"),
        ]
        assert export.call_count == 3
        assert set(manifest(tmp_path)["parts"]) == {"1", "1.1", "1.2"}
        return
    export = Mock(side_effect=[_export.ExportTimeout("timeout"), DATA])
    monkeypatch.setattr(engine, "export", export)
    assert run(tmp_path, max_attempts=attempts).collect().height == 2
    first, second = export.call_args_list
    assert first.args[1] == second.args[1]
    assert first.args[3] == PAGE[1] and second.args[3] == ("name", "renewed")
    assert export.call_count == attempts
    assert set(manifest(tmp_path)["parts"]) == {"1"}


@pytest.mark.parametrize("outage", [False, True])
def test_short_budget_only_blocks_a_required_wait(
    tmp_path, monkeypatch, delays, outage
):
    page = httpx.Response(200, text=HTML)
    xml = httpx.Response(
        200,
        headers={"Content-Type": "text/xml"},
        content=(FIXTURES / "generic.xml").read_bytes(),
    )
    send = Mock(side_effect=[httpx.Response(503)] if outage else [page, xml, page])
    monkeypatch.setattr(httpx.Client, "send", send)
    if outage:
        with pytest.raises(fedstatru.TimeLimitExceeded) as error:
            run(tmp_path, time_limit=30, max_attempts=1)
        assert error.value.retry_after == 60
        assert send.call_count == 1 and not delays
    else:
        assert run(tmp_path, time_limit=30).collect().height == 2
        assert send.call_count == 3 and 0 < sum(delays) < 30


def test_recovery_does_not_shorten_server_delay(tmp_path, monkeypatch, delays):
    send = Mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "150"}),
            httpx.Response(403, headers={"Retry-After": "450"}),
        ]
    )
    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(fedstatru.ServiceError) as error:
        run(tmp_path, recovery_pauses=(60, 120), max_attempts=1)
    assert delays == [60, 90]
    assert error.value.reason == "access_refused" and not error.value.retryable
    assert _http._pacer.delay(sum(delays), False) == 450
    assert send.call_count == 2


def test_custom_wait_must_fit_remaining_budget(local, tmp_path, monkeypatch, delays):
    fail = Mock(side_effect=_http.TemporaryFailure("outage"))
    monkeypatch.setattr(engine, "_get_page", fail)
    with pytest.raises(fedstatru.TimeLimitExceeded) as error:
        run(tmp_path, time_limit=100, recovery_pauses=(60, 75), max_attempts=1)
    assert delays == [60] and fail.call_count == 2
    assert error.value.retry_after == 75
    assert events(tmp_path)[-1]["retry_after"] == 75


def test_refresh_and_splits_do_not_reset_stalled_exports(
    local, tmp_path, monkeypatch, delays
):
    years = ", ".join(f"{y}: {{title: '{y}'}}" for y in range(2000, 2256))
    page = _page_data(
        "31074", HTML.replace("2024: {title: '2024'}, 2025: {title: '2025'}", years)
    )
    refresh = Mock(return_value=page)
    monkeypatch.setattr(engine, "_get_page", refresh)
    sizes = []

    def timeout(session, part, *args, **kwargs):
        sizes.append(len(part.fields[1].values))
        raise _export.ExportTimeout("gateway timeout")

    monkeypatch.setattr(engine, "export", timeout)
    with pytest.raises(fedstatru.ServiceError):
        run(tmp_path, recovery_pauses=(90, 120))
    assert sizes == [256, 256, 128, 128, 64, 64, 64, 64]
    assert refresh.call_count == len(sizes)
    assert all(1 <= wait <= 2 for wait in delays[:3])
    assert delays[3:] == [90, 120]


@pytest.mark.parametrize("operation", ["fetch", "codes", "export_excel"])
def test_other_retrievals_keep_only_short_retries(
    local, tmp_path, monkeypatch, delays, operation
):
    fail = Mock(side_effect=_http.TemporaryFailure("outage"))
    monkeypatch.setattr(engine if operation == "fetch" else _single, "_get_page", fail)
    options = {"path": tmp_path / "result.xls"} if operation == "export_excel" else {}
    with pytest.raises(fedstatru.ServiceError):
        getattr(fedstatru, operation)(31074, FILTERS, max_attempts=2, **options)
    assert fail.call_count == 2
    assert len(delays) == 1 and 1 <= delays[0] <= 2


@pytest.mark.parametrize("schedule", [(), [60, 60, 90.5, 180]])
def test_each_recovery_delay_follows_exhausted_short_retries(
    local, tmp_path, monkeypatch, delays, schedule
):
    fail = Mock(side_effect=_http.TemporaryFailure("outage"))
    monkeypatch.setattr(engine, "_get_page", fail)
    with pytest.raises(fedstatru.ServiceError):
        run(tmp_path, recovery_pauses=schedule, max_attempts=2)
    assert fail.call_count == 2 * (len(schedule) + 1)
    assert all(1 <= seconds <= 2 for seconds in delays[::2])
    assert delays[1::2] == list(schedule)
    assert events(tmp_path)[0]["recovery_pauses"] == list(schedule)


def test_resume_changes_recovery_after_confirmed_empty_export(
    local, tmp_path, monkeypatch, delays
):
    empty = pl.DataFrame(schema={"ObsValue": pl.String})
    failure = _http.TemporaryFailure("outage")
    export = Mock(side_effect=[failure, empty, failure, failure, failure, DATA.tail(1)])
    monkeypatch.setattr(engine, "export", export)
    with pytest.raises(fedstatru.ServiceError):
        run(tmp_path, part_size=1, recovery_pauses=(65,), max_attempts=1)
    assert delays == [65, 65]
    first = tmp_path / "part-1.1.parquet"
    stamp = first.stat().st_mtime_ns
    job = run(tmp_path, recovery_pauses=[80], max_attempts=1)
    assert delays == [65, 65, 80]
    assert not job.reused and first.stat().st_mtime_ns == stamp
    assert_frame_equal(job.collect(values="raw"), DATA.tail(1))
    assert "recovery_pauses" not in manifest(tmp_path)
    assert run(tmp_path, recovery_pauses=()).reused


def test_outage_after_split_keeps_both_pending_and_never_rejoins(
    local, tmp_path, monkeypatch
):
    def fail(session, part, *args, **kwargs):
        if len(part.fields[1].values) > 1:
            raise SmallerExport("timeout")
        raise _http.TemporaryFailure("outage")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "export", fail)
        waits = []
        patch.setattr(_http, "pause", lambda seconds, *_: waits.append(seconds))
        with pytest.raises(fedstatru.ServiceError, match="resume"):
            run(tmp_path, max_attempts=1)
        assert waits == [60, 120, 240]
    parts = manifest(tmp_path)["parts"]
    assert parts["1"] == {"status": "split", "limit": None, "children": 2}
    assert parts["1.1"]["status"] == parts["1.2"]["status"] == "pending"
    with pytest.raises(fedstatru.InvalidSelection, match="2 projected parts"):
        run(tmp_path, max_parts=1)
    assert not local
    assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)
    assert local == [["2024"], ["2025"]]


def test_smaller_limit_after_failure_with_no_saved_leaves(local, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise fedstatru.TimeLimitExceeded("deadline")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "export", fail)
        with pytest.raises(fedstatru.TimeLimitExceeded, match="resume"):
            run(tmp_path)
    assert_frame_equal(run(tmp_path, part_size=1).collect(values="raw"), DATA)
    assert local == [["2024"], ["2025"]]


def test_download_singletons_recover_and_progress_resets_backoff(
    local, tmp_path, monkeypatch
):
    original = engine.export
    attempts = []
    waits = []

    def read(*args, **kwargs):
        attempts.append(1)
        if len(attempts) % 3:
            raise engine.ExportFailure("HTTP 503")
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "export", read)
    monkeypatch.setattr(_http, "pause", lambda delay, *_: waits.append(delay))
    job = run(tmp_path, part_size=1, max_parts=2, preview_first=True)
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert [delay for delay in waits if delay >= 60] == [60, 60]
    assert len(attempts) == 6


def test_no_credentials_in_files_and_retry_logged(
    local, tmp_path, monkeypatch, capsys, caplog
):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    selection = PAGE[0].select(FILTERS)
    original = engine.export
    attempts = []

    def attempt(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise _http.TemporaryFailure("private-error")
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "export", attempt)
    monkeypatch.setattr(_http, "pause", lambda *args: None)
    fedstatru.download(
        selection,
        directory=tmp_path,
        progress=False,
        http=fedstatru.HttpOptions(headers={"Authorization": "private-header"}),
    )
    output = capsys.readouterr()
    assert not output.out and not output.err
    names = [entry["event"] for entry in events(tmp_path)]
    assert "retry" in names and names[-1] == "complete"
    assert log_events(caplog) == events(tmp_path)
    assert "    Temporary request failure — retrying after a pause" in caplog.messages
    assert all(
        text not in str(log_events(caplog)) and text not in caplog.text
        for text in ("First", "private-", "fixture-token", tmp_path.name)
    )
    for file in tmp_path.iterdir():
        data = file.read_bytes()
        assert b"private-" not in data and b"fixture-token" not in data
    monkeypatch.setattr(_http, "client", forbid)
    assert_frame_equal(
        fedstatru.download(selection, directory=tmp_path).collect(values="raw"), DATA
    )


def test_atomic_failure_before_manifest_update_leaves_pending(
    local, tmp_path, monkeypatch
):
    original = Checkpoint.commit

    def stop(job):
        if job.parts["1"]["status"] == "complete":
            raise KeyboardInterrupt
        original(job)

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "commit", stop)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path)
    assert manifest(tmp_path)["parts"]["1"]["status"] == "pending"
    assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)
    assert len(local) == 2


def test_immediate_reopen_and_collection(local, tmp_path, monkeypatch):
    run(tmp_path)
    monkeypatch.setattr(_http, "client", forbid)
    for _ in range(5):
        assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)


@pytest.mark.skipif(os.name != "nt", reason="Windows byte-range locking")
def test_windows_unlock_only_acquired_byte_and_keep_primary_error(
    tmp_path, monkeypatch
):
    import msvcrt

    real = msvcrt.locking
    calls = []

    def track(fd, mode, length):
        calls.append((mode, os.lseek(fd, 0, os.SEEK_CUR), length))
        real(fd, mode, length)
        if mode == msvcrt.LK_UNLCK:
            raise OSError("unlock")

    monkeypatch.setattr(msvcrt, "locking", track)
    with pytest.raises(KeyboardInterrupt), locked(tmp_path):
        with pytest.raises(fedstatru.CheckpointError, match="busy"), locked(tmp_path):
            pytest.fail("second writer")
        raise KeyboardInterrupt
    assert calls == [(msvcrt.LK_NBLCK, 0, 1)] * 2 + [(msvcrt.LK_UNLCK, 0, 1)]
    with (
        pytest.raises(fedstatru.CheckpointError, match="Cannot access"),
        locked(tmp_path),
    ):
        pass


def test_lock_releases_after_interrupt(tmp_path):
    with pytest.raises(KeyboardInterrupt), locked(tmp_path):
        with (
            pytest.raises(fedstatru.CheckpointError, match="busy") as error,
            locked(tmp_path),
        ):
            pytest.fail("second writer")
        assert error.value.reason == "busy"
        raise KeyboardInterrupt
    with locked(tmp_path):
        pass


def test_checkpoint_io_error(tmp_path, local):
    file = tmp_path / "file"
    file.touch()
    with pytest.raises(fedstatru.CheckpointError) as error:
        run(file)
    assert error.value.reason == "io"
    assert not local


def test_manifest_rejects_unreachable_or_damaged_records(local, tmp_path):
    job = run(tmp_path)
    checkpoint = Checkpoint.open(tmp_path)
    checkpoint.parts["1.5"] = {"status": "pending"}
    checkpoint.commit()
    with pytest.raises(fedstatru.CheckpointError, match="Unreachable"):
        job.collect()
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(fedstatru.CheckpointError, match="Invalid manifest") as error:
        job.collect()
    assert error.value.reason == "damaged"


def test_date_change_survives_interruption_reversal_and_offline_opens(
    local, tmp_path, monkeypatch
):
    interrupt(tmp_path, monkeypatch, part_size=1)
    changed = (replace(PAGE[0], updated=date(2026, 12, 19)), PAGE[1])
    monkeypatch.setattr(engine, "_get_page", Mock(side_effect=[changed, PAGE, PAGE]))
    with monkeypatch.context() as patch:
        patch.setattr("warnings.warn", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path)
    assert manifest(tmp_path)["update_date_changed"] is True
    job = run(tmp_path)
    monkeypatch.setattr(_http, "client", forbid)
    for result in (job, run(tmp_path), fedstatru.Download.open(tmp_path)):
        assert result.updated == PAGE[0].updated
        assert result.update_date_changed is True
    assert local == [["2024"], ["2025"]]


def test_legacy_date_unknown_and_bad_flag_rejected(local, tmp_path):
    run(tmp_path)
    saved = Checkpoint.open(tmp_path)
    del saved.data["update_date_changed"]
    saved.commit()
    assert fedstatru.Download.open(tmp_path).update_date_changed is None
    assert run(tmp_path).update_date_changed is None
    saved.data["update_date_changed"] = 1
    saved.commit()
    with pytest.raises(fedstatru.CheckpointError, match="manifest"):
        fedstatru.Download.open(tmp_path)


def test_typo_has_no_empty_retry_details(local):
    with pytest.raises(fedstatru.InvalidSelection) as error:
        fedstatru.fetch(31074, {"Yera": "*"})
    assert "Details:" not in str(error.value)
    assert "retry" not in str(error.value)


@pytest.mark.parametrize("status", [429, 503])
def test_indicator_retries_once_then_works_offline(monkeypatch, delays, status):
    send = Mock(
        side_effect=[
            httpx.Response(status, headers={"Retry-After": "20"}),
            httpx.Response(200, text=HTML),
        ]
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    ind = fedstatru.indicator(31074)
    assert ind.select(FILTERS).combinations == 2
    assert [call.args[0].method for call in send.call_args_list] == ["GET", "GET"]
    assert sum(delays) == pytest.approx(20)


@pytest.mark.parametrize(
    "status,reason,wait",
    [(403, "access_refused", 300), (429, "rate_limited", 900), (503, "temporary", 10)],
)
def test_indicator_bounded_errors(monkeypatch, delays, status, reason, wait):
    send = Mock(return_value=httpx.Response(status, headers={"Retry-After": str(wait)}))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.ServiceError) as error:
        fedstatru.indicator(31074)
    assert send.call_count == (2 if status == 503 else 1)
    assert (error.value.http_status, error.value.reason, error.value.retry_after) == (
        status,
        reason,
        wait,
    )


def test_indicator_invalid_page_is_permanent(monkeypatch, delays):
    send = Mock(return_value=httpx.Response(200, text="bad page"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.MetadataError):
        fedstatru.indicator(31074)
    send.assert_called_once()


def xml_response(xml):
    return httpx.Response(200, headers={"Content-Type": "text/xml"}, content=xml)


# The site chrome of every Fedstat page, including indicator pages: an empty
# help-desk CAPTCHA slot near the top and a widget rendered later by script.
SITE_TEMPLATE = """<html><body>
<div class="modal" id="questionModal"><form id="questionForm">
<div id="questionCaptcha"></div></form></div>
<main>Сервис временно недоступен</main>
<script>
var RecaptchaCallback = function () {
    grecaptcha.render('questionCaptcha', {'sitekey': 'site-key'});
};
if (!response) alert('Пройдите проверку reCaptcha');
</script>
<script src="//www.google.com/recaptcha/api.js?onload=RecaptchaCallback&render=explicit"></script>
</body></html>"""


@pytest.mark.parametrize("cut", [60, 350, -80])
@pytest.mark.parametrize("dictionary", [False, True])
def test_incomplete_xml_retries_same_request(monkeypatch, delays, cut, dictionary):
    xml = (FIXTURES / "generic.xml").read_bytes()
    page = httpx.Response(200, text=HTML)
    send = Mock(side_effect=[page, xml_response(xml[:cut]), page, xml_response(xml)])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    if dictionary:
        assert fedstatru.codes(31074, FILTERS).height == 1
    else:
        assert_frame_equal(fedstatru.fetch(31074, FILTERS, values="raw"), DATA)
    requests = [c.args[0] for c in send.call_args_list]
    assert [r.method for r in requests] == ["GET", "POST", "GET", "POST"]
    assert requests[1].content == requests[3].content


@pytest.mark.parametrize("preview", [True, False])
def test_ambiguous_html_refreshes_once_before_success(monkeypatch, delays, preview):
    replies = [
        httpx.Response(200, text=HTML),
        httpx.Response(200, html="unavailable"),
        httpx.Response(200, text=HTML.replace("fixture-token", "renewed")),
    ]
    if preview:
        replies.append(httpx.Response(200, json={"results": [{}]}))
    replies.append(xml_response((FIXTURES / "generic.xml").read_bytes()))
    send = Mock(side_effect=replies)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    assert_frame_equal(
        fedstatru.fetch(31074, FILTERS, preview_first=preview, values="raw"), DATA
    )
    requests = [c.args[0] for c in send.call_args_list]
    assert [r.method for r in requests] == ["GET", "POST", "GET", "POST"] + [
        "POST"
    ] * preview
    assert requests[1].url == requests[3].url
    assert b"renewed" in requests[-1].content


@pytest.mark.parametrize("failure", ["html", "template", "data"])
def test_repeated_rejection_splits_then_resume_reuses_first(
    monkeypatch, delays, tmp_path, failure
):
    xml = (FIXTURES / "generic.xml").read_bytes()
    before, observations = xml.split(b"<generic:Obs>", 1)
    first, second = observations.split(b"<generic:Obs>")
    a = before + b"<generic:Obs>" + first + second.split(b"</generic:Obs>")[1]
    b = before + b"<generic:Obs>" + second
    page = httpx.Response(200, text=HTML)
    reject = {
        "html": httpx.Response(200, html="unavailable"),
        # Fedstat's site chrome is not an access check, so it must not stop the job.
        "template": httpx.Response(200, html=SITE_TEMPLATE),
        "data": xml_response(xml[:-80]),
    }[failure]
    send = Mock(
        side_effect=[
            page,
            reject,
            page,
            reject,
            page,
            xml_response(a),
            httpx.Response(403),
        ]
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.ServiceError, match="refused"):
        run(tmp_path)
    assert [c.args[0].method for c in send.call_args_list] == [
        "GET",
        "POST",
        "GET",
        "POST",
        "GET",
        "POST",
        "POST",
    ]
    assert manifest(tmp_path)["parts"]["1.2"] == {"status": "pending"}
    first_file = tmp_path / "part-1.1.parquet"
    stamp = first_file.stat().st_mtime_ns
    send.side_effect = [page, xml_response(b), page]
    job = run(tmp_path)
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert send.call_count == 10 and first_file.stat().st_mtime_ns == stamp


@pytest.mark.parametrize(
    "failure",
    ["header", "token", "refresh", "503", "429", "challenge", "invalid", "wrong"],
)
def test_non_size_evidence_keeps_parent_pending(monkeypatch, delays, tmp_path, failure):
    xml = (FIXTURES / "generic.xml").read_bytes()
    page = httpx.Response(200, text=HTML)
    bad = httpx.Response(200, html="unexpected")
    replies = {
        "header": [xml_response(xml[:350]), page, xml_response(xml[:350])],
        "token": [bad, page, httpx.Response(200, html="Invalid token")],
        "refresh": [bad, httpx.Response(503)],
        "503": [bad, page, httpx.Response(503)],
        "429": [bad, page, httpx.Response(429)],
        "challenge": [bad, page, httpx.Response(200, html="captcha")],
        "invalid": [xml_response(xml.replace(b"</DataSet>", b"</Error>"))],
        "wrong": [xml_response(xml.replace(b"31074", b"99999"))],
    }[failure]
    send = Mock(side_effect=[page, *replies])
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.FedstatError) as caught:
        run(tmp_path, recovery_pauses=())
    assert caught.value.retryable == (failure in ("header", "refresh", "503", "429"))
    assert send.call_count == len(replies) + 1
    assert manifest(tmp_path)["parts"] == {"1": {"status": "pending"}}
    assert not list(tmp_path.glob("*.parquet"))


@pytest.mark.parametrize("preview", [True, False])
@pytest.mark.parametrize("persistent", [True, False])
def test_repeated_html_respects_caps_and_server_delay(
    monkeypatch, delays, tmp_path, preview, persistent
):
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: PAGE)
    monkeypatch.setattr(engine, "MAX_FETCH_PARTS", 1)
    send = Mock(
        return_value=httpx.Response(
            200, html="unavailable", headers={"Retry-After": "70"}
        )
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.InvalidSelection) as caught:
        if persistent:
            run(tmp_path, max_parts=1, preview_first=preview)
        else:
            fedstatru.fetch(31074, FILTERS, preview_first=preview)
    assert send.call_count == 2 and sum(delays) >= 70
    assert caught.value.retry_after == 70
    assert all(
        ("dataGrid" in str(c.args[0].url)) == preview for c in send.call_args_list
    )
    if persistent:
        assert manifest(tmp_path)["parts"] == {"1": {"status": "pending"}}
        assert events(tmp_path)[-1]["retry_after"] == 70


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize(
    "status, message, delay",
    [
        (200, "Verify you are human", 300),
        (200, "Verify that you are not a robot", 300),
        (200, "Подтвердите, что вы не робот", 300),
        (200, "Доступ запрещен", 300),
        (200, "ДОСТУП&nbsp;ЗАПРЕЩЁН", 300),
        (200, "Verify <b>you are</b> human", 900),
        (302, "Verify you are human", 300),
    ],
)
def test_challenge_stops_before_retry_split_or_empty_redirect(
    tmp_path, monkeypatch, delays, preview, status, message, delay
):
    replies = [httpx.Response(200, html=HTML)]
    if preview and status == 302:
        replies.append(httpx.Response(200, json={"results": [], "__count": 0}))
    replies.append(
        httpx.Response(
            status,
            html=f"<html><body>{message}</body></html>",
            headers={"Retry-After": "900"} if delay == 900 else {},
        )
    )
    send = Mock(side_effect=replies)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.ServiceError) as caught:
        run(tmp_path, preview_first=preview, recovery_pauses=())
    assert caught.value.reason == "access_refused" and not caught.value.retryable
    assert caught.value.retry_after == delay
    assert _http._pacer.delay(sum(delays), False) == delay
    requests = [call.args[0] for call in send.call_args_list]
    expected = ["GET", "POST", "POST"] if preview and status == 302 else ["GET", "POST"]
    assert [r.method for r in requests] == expected
    assert ("dataGrid" in str(requests[1].url)) is preview
    assert manifest(tmp_path)["parts"] == {"1": {"status": "pending"}}


def test_discovery_challenge_sets_cooldown(monkeypatch, delays):
    send = Mock(return_value=httpx.Response(200, html="Verify you are human"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    with pytest.raises(fedstatru.ServiceError) as caught:
        fedstatru.indicator(31074)
    send.assert_called_once()
    assert caught.value.reason == "access_refused" and not caught.value.retryable
    assert caught.value.retry_after == _http._pacer.delay(sum(delays), False) == 300


def test_indicator_ignores_hidden_verification_dialog(monkeypatch, delays):
    html = HTML.replace("<body>", "<body><div hidden>Verify you are human</div>")
    send = Mock(return_value=httpx.Response(200, html=html))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    assert fedstatru.indicator(31074).select(FILTERS).combinations == 2
    send.assert_called_once()
    assert _http._pacer.delay(sum(delays), False) <= 5


@pytest.mark.parametrize(
    "body",
    [
        b"<script>const prompt = 'Verify you are human'</script>Human and robot",
        SITE_TEMPLATE.encode(),
    ],
)
def test_generic_html_is_not_a_challenge(monkeypatch, body):
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    with pytest.raises(_export.AmbiguousResponse):
        _export._check_response(_http.Payload(200, "text/html", body), is_export=True)
    assert _http._pacer.next_request == 0


@pytest.mark.parametrize(
    "widget",
    [
        '<div class="g-recaptcha" data-sitekey="key"></div>',
        '<iframe src="https://challenges.cloudflare.com/turnstile/v0/api"></iframe>',
        '<input type="hidden" name="cf-turnstile-response">',
        "<p>Please complete the CAPTCHA</p>",
    ],
)
def test_rendered_challenge_widget_stops(monkeypatch, widget):
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    body = SITE_TEMPLATE.replace("<main>", widget + "<main>").encode()
    with pytest.raises(fedstatru.ServiceError) as caught:
        _export._check_response(_http.Payload(200, "text/html", body), is_export=True)
    assert caught.value.reason == "access_refused" and not caught.value.retryable


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("renew", [False, True])
@pytest.mark.parametrize("later", [None, date(2026, 12, 19)])
def test_fetch_stops_after_first_success_on_revision(
    tmp_path, monkeypatch, delays, empty, renew, later
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    changed = (replace(PAGE[0], updated=later), PAGE[1])
    get = Mock(side_effect=[PAGE, changed, PAGE])
    monkeypatch.setattr(engine, "_get_page", get)
    second = _export.RefreshRequired("token") if renew else DATA.tail(1)
    send = Mock(side_effect=[DATA.clear() if empty else DATA.head(1), second])
    monkeypatch.setattr(engine, "export", send)
    with pytest.raises(fedstatru.MetadataChanged, match="update date") as caught:
        fedstatru.fetch(31074, FILTERS, part_size=1)
    assert not caught.value.retryable
    assert get.call_count == send.call_count == 2
    log = events(next(tmp_path.glob("fedstat-log-*")))
    assert log[-1]["event"] == "failed" and log[-1]["saved_parts"] == (
        1 if renew else 2
    )
    assert not any(e["event"] == "update_date_changed" for e in log)


@pytest.mark.parametrize(
    "initial,first,last", [(18, 19, 19), (18, None, 19), (None, 19, 20), (18, 19, 18)]
)
@pytest.mark.parametrize("split", [False, True])
def test_fetch_first_success_date(monkeypatch, delays, initial, first, last, split):
    def page(day):
        return replace(PAGE[0], updated=date(2026, 12, day) if day else None), PAGE[1]

    get = Mock(side_effect=[page(initial), page(first), page(last)])
    failure = (
        _export.SmallerExport("size") if split else _export.RefreshRequired("token")
    )
    send = Mock(side_effect=[failure, DATA.head(1), DATA.tail(1)])
    monkeypatch.setattr(engine, "_get_page", get)
    monkeypatch.setattr(engine, "export", send)

    def fetch():
        return fedstatru.fetch(
            31074, FILTERS, part_size=2 if split else 1, values="raw"
        )

    if initial and first and last != first:
        with pytest.raises(fedstatru.MetadataChanged):
            fetch()
    else:
        assert_frame_equal(fetch(), DATA)
    assert get.call_count == send.call_count == 3


@pytest.mark.parametrize("flag", [None, True])
@pytest.mark.parametrize("reused", [True, False])
def test_scheduled_publication_needs_verified_date(tmp_path, monkeypatch, flag, reused):
    monkeypatch.chdir(tmp_path)
    target = Path("data/cpi/key.parquet")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"prior")
    job = Mock(rows=2, update_date_changed=flag, reused=reused)
    monkeypatch.setattr(fedstatru, "download", Mock(return_value=job))
    with pytest.raises(RuntimeError, match="new run_key"):
        runpy.run_path(str(SCHEDULE))["publish"]("key")
    job.write_parquet.assert_not_called()
    assert target.read_bytes() == b"prior"


@pytest.mark.parametrize("extended", [True, False])
def test_half_hour_disconnect_after_first_part(tmp_path, monkeypatch, delays, extended):
    schedule = (60, 120, 240, 600, 900, 1800, 3600)
    first = tmp_path / "part-1.1.parquet"
    stamp = None

    def send(request):
        nonlocal stamp
        if request.method == "GET":
            return httpx.Response(200, text=HTML)
        if first.exists():
            if stamp is None:
                stamp = first.read_bytes(), first.stat().st_mtime_ns
            if sum(delays) < 1800:
                raise httpx.ConnectError("offline", request=request)
        xml = (FIXTURES / "generic.xml").read_bytes()
        prefix, one, two = xml.split(b"<generic:Obs>")
        obs = two if first.exists() else one + two.split(b"</generic:Obs>")[1]
        return xml_response(prefix + b"<generic:Obs>" + obs)

    transport = Mock(side_effect=send)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    if extended:
        job = run(tmp_path, part_size=1, recovery_pauses=schedule, time_limit=86400)
    else:
        with pytest.raises(fedstatru.ServiceError) as caught:
            run(tmp_path, part_size=1)
        assert caught.value.retryable and sum(delays) < 1800
        assert manifest(tmp_path)["parts"]["1.2"] == {"status": "pending"}
        assert transport.call_count == 17
        delays.append(1800)
        job = run(tmp_path)
    assert transport.call_count == (24 if extended else 20)
    assert stamp == (first.read_bytes(), first.stat().st_mtime_ns)
    assert_frame_equal(job.collect(values="raw"), DATA)


def test_resume_ignores_unselected_value_changes(local, tmp_path, monkeypatch):
    interrupt(tmp_path, monkeypatch, part_size=1)
    before = manifest(tmp_path)
    changed = _page_data(
        "31074", HTML.replace("2: {title: 'Second'}", "3: {title: 'Third'}")
    )
    monkeypatch.setattr(engine, "_get_page", lambda *a, **k: changed)
    assert_frame_equal(run(tmp_path).collect(values="raw"), DATA)
    assert manifest(tmp_path)["selection"] == before["selection"]


@pytest.mark.parametrize("preview", [False, True])
def test_saved_selection_fresh_limits_before_get(
    tmp_path, monkeypatch, preview, delays
):
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    page = PAGE[0]
    item, year, area = page.select(FILTERS).fields

    def selection(n):
        choices = tuple((str(i), str(i)) for i in range(n))
        return fedstatru.Selection(page.id, (item, replace(year, values=choices), area))

    calls = Mock(side_effect=AssertionError("discovery"))
    monkeypatch.setattr(engine, "_get_page", calls)
    with pytest.raises(fedstatru.InvalidSelection, match="21"):
        fedstatru.fetch(selection(21), part_size=1, preview_first=preview)
    with pytest.raises(fedstatru.InvalidSelection, match="typical pacing"):
        fedstatru.fetch(
            selection(17), part_size=1, time_limit=600, preview_first=preview
        )
    with pytest.raises(fedstatru.InvalidSelection, match="max_parts=21"):
        fedstatru.download(selection(21), directory=tmp_path, part_size=1, max_parts=20)
    calls.assert_not_called()
    for n in (20, 1):
        with pytest.raises(AssertionError, match="discovery"):
            fedstatru.fetch(
                selection(n),
                part_size=1,
                time_limit=3600 if n == 20 else 1,
                preview_first=preview,
            )
    with pytest.raises(AssertionError, match="discovery"):
        fedstatru.download(
            selection(20), directory=tmp_path, part_size=1, max_parts=20, time_limit=1
        )
    assert calls.call_count == 3


def test_fresh_budget_rechecked_after_discovery(local, monkeypatch, delays):
    def delayed(*a, **kw):
        delays.append(30)
        return PAGE

    monkeypatch.setattr(engine, "_get_page", delayed)
    with pytest.raises(fedstatru.InvalidSelection, match="typical pacing"):
        fedstatru.fetch(PAGE[0].select(FILTERS), part_size=1, time_limit=60)
    assert not local


def test_saved_selection_resume_uses_existing_tree(local, tmp_path, monkeypatch):
    sel = PAGE[0].select(FILTERS)
    original = engine.export
    send = Mock(
        side_effect=[_export.SmallerExport("size"), DATA.head(1), KeyboardInterrupt()]
    )
    monkeypatch.setattr(engine, "export", send)
    with pytest.raises(KeyboardInterrupt):
        fedstatru.download(sel, directory=tmp_path)
    first = tmp_path / "part-1.1.parquet"
    before = first.read_bytes(), first.stat().st_mtime_ns
    monkeypatch.setattr(engine, "_initial_parts", forbid)
    monkeypatch.setattr(engine, "export", original)
    with monkeypatch.context() as p:
        p.setattr(_http, "client", forbid)
        with pytest.raises(fedstatru.InvalidSelection, match="max_parts=2"):
            fedstatru.download(sel, directory=tmp_path, max_parts=1)
        with pytest.raises(fedstatru.CheckpointError, match="pinned Selection"):
            run(tmp_path)
    job = fedstatru.download(sel, directory=tmp_path, max_parts=2)
    assert local == [["2025"]]
    monkeypatch.setattr(_http, "client", forbid)
    assert fedstatru.download(sel, directory=tmp_path, max_parts=1, part_size=1).reused
    assert_frame_equal(job.collect(values="raw"), DATA)
    assert before == (first.read_bytes(), first.stat().st_mtime_ns)


@pytest.mark.parametrize("bad", ["abc", "-1", -2, "12.3", "１２", "3/4", True, 1.1])
def test_all_network_functions_reject_invalid_ids_before_http(
    bad, tmp_path, monkeypatch
):
    monkeypatch.setattr(_http, "client", forbid)
    for fn, kw in [
        (fedstatru.indicator, {}),
        (fedstatru.fetch, {}),
        (fedstatru.download, {"directory": tmp_path}),
        (fedstatru.codes, {}),
        (fedstatru.export_excel, {"path": tmp_path / "test.xls"}),
    ]:
        with pytest.raises((TypeError, ValueError), match="indicator ID"):
            fn(bad, **kw)


def test_year_hint_is_explicit_only_for_mistakes():
    ru = _page_data("31074", HTML.replace("Year", "Год"))[0]
    for value in ("2024", 2024):
        with pytest.raises(fedstatru.InvalidSelection, match="Год"):
            ru.select({"Year": value, "Area": "First"})
    assert ru.select({"Год": 2024, "Area": "First"}).combinations == 1
    assert PAGE[0].select({"Year": "2024", "Area": "First"}).combinations == 1


def test_request_mismatch_advice(local, tmp_path, monkeypatch):
    run(tmp_path)
    pinned = tmp_path / "saved"
    fedstatru.download(PAGE[0].select(FILTERS), directory=pinned)
    monkeypatch.setattr(_http, "client", forbid)
    for code, filters, folder, reason in [
        (123, FILTERS, tmp_path, "indicator ID"),
        (31074, dict(FILTERS, Area="Second"), tmp_path, "filter choices"),
        (PAGE[0].select(FILTERS), None, tmp_path, "pinned Selection"),
        (
            PAGE[0].select(dict(FILTERS, Area="Second")),
            None,
            pinned,
            "selected website IDs",
        ),
    ]:
        with pytest.raises(fedstatru.CheckpointError, match=reason) as e:
            fedstatru.download(code, filters, directory=folder)
        assert e.value.reason == "mismatch" and "original request" in str(e.value)


@pytest.mark.parametrize("api", ["indicator", "catalog", "codes", "export_excel"])
@pytest.mark.parametrize("outcome", ["success", "parse", "refused"])
def test_operation_logs(api, outcome, monkeypatch, tmp_path, delays, caplog, capsys):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    options = fedstatru.HttpOptions(headers={"Authorization": "private-auth"})
    page = httpx.Response(200, text=HTML.replace("fixture-token", "private-token"))
    replies = []
    if outcome == "refused":
        replies = [
            httpx.Response(403, text="private-refusal", headers={"Retry-After": "901"})
        ]
    elif outcome == "parse":
        replies = [httpx.Response(200, text="private-body")]
    elif api == "catalog":
        replies = [
            httpx.Response(200, content=(FIXTURES / "organizations.html").read_bytes())
        ]
    else:
        replies = [httpx.Response(503), page]
        if api == "codes":
            replies.append(xml_response((FIXTURES / "generic.xml").read_bytes()))
        if api == "export_excel":
            replies.append(
                httpx.Response(
                    200,
                    content=(FIXTURES / "fedstat-37089.xls").read_bytes(),
                    headers={"Content-Type": "application/vnd.ms-excel"},
                )
            )
    send = Mock(side_effect=replies)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)

    def invoke():
        if api == "catalog":
            return fedstatru.catalog("private-query", refresh=True, http=options)
        if api == "indicator":
            return fedstatru.indicator(" 31074 ", http=options)
        if api == "codes":
            return fedstatru.codes(31074, FILTERS, http=options)
        return fedstatru.export_excel(
            31074, FILTERS, path=tmp_path / "private.xls", http=options
        )

    if outcome == "success":
        invoke()
    else:
        with pytest.raises(fedstatru.FedstatError) as caught:
            invoke()
        if api != "catalog":
            assert str(caught.value).count("Indicator 31074") == 1
        if outcome == "refused":
            assert caught.value.retry_after == 901 and not caught.value.retryable
    assert send.call_count == len(replies)
    logs = [r for r in caplog.records if r.name == "fedstatru"]
    rows = [r.fedstatru for r in logs]
    assert {r["api"] for r in rows} == {api}
    assert len({r["run_id"] for r in rows}) == 1
    assert all(("indicator_id" in r) == (api != "catalog") for r in rows)
    events_ = [r["event"] for r in rows]
    assert events_.count("request") == len(replies)
    assert events_.count("retry") == int(outcome == "success" and api != "catalog")
    assert events_.count("start") == 1 and events_[-1] == (
        "success" if outcome == "success" else "failed"
    )
    assert logs[0].levelno == logs[-1].levelno == logging.INFO
    assert "private" not in str(rows) + str([r.getMessage() for r in logs])
    assert not list(tmp_path.glob("*.jsonl"))
    assert capsys.readouterr() == ("", "")
    caplog.clear()
    fedstatru.catalog()
    assert not any(r.name == "fedstatru" for r in caplog.records)


def test_broken_handler_does_not_break_indicator(monkeypatch, delays):
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        Mock(return_value=httpx.Response(200, text=HTML)),
    )
    broken = Mock(side_effect=RuntimeError("broken handler"))
    monkeypatch.setattr(logging.getLogger("fedstatru"), "log", broken)
    assert fedstatru.indicator(31074).id == "31074"
    assert broken.called
