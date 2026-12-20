"""Explicit job folders and compatibility with previously generated paths."""

import json
import logging
import os
import shutil
import sys
import tempfile
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import polars as pl
import pytest

import fedstatru
from fedstatru import _http, _recovery
from fedstatru._checkpoint import Checkpoint, locked
from fedstatru.indicator import _page_data

engine = import_module("fedstatru.fetch")
FIXTURES = Path(__file__).resolve().parent / "fixtures"
HTML = (FIXTURES / "indicator.html").read_text(encoding="utf-8").replace("Year", "Год")
DATED = HTML.replace("<body>", "<body>Последнее обновление данных: 18.12.2026")
PAGE, TOKEN = _page_data("31074", DATED)
XML = (FIXTURES / "generic.xml").read_bytes()
DATA = fedstatru.read_sdmx(XML, values="raw")
FILTERS = {"Год": "*", "Area": "First"}


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(logs))
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        Mock(side_effect=AssertionError("Unexpected network")),
    )


@pytest.fixture
def local(monkeypatch):
    page = Mock(return_value=(PAGE, TOKEN))

    def read(session, part, current, token, **kwargs):
        assert token == TOKEN
        return DATA.filter(pl.col("Time").is_in([v for _, v in part.fields[1].values]))

    export = Mock(side_effect=read)
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", page)
    monkeypatch.setattr(engine, "export", export)
    return page, export


def snapshot(directory):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()}


def events(directory):
    return [
        json.loads(line)
        for line in (directory / "events.jsonl").read_bytes().splitlines()
    ]


@pytest.fixture
def linked_folder(tmp_path):
    target = tmp_path / "physical"
    target.mkdir()
    link = tmp_path / "linked"
    if os.name == "nt":
        import _winapi

        try:
            _winapi.CreateJunction(str(target), str(link))
        except PermissionError:
            pytest.skip("Windows denied directory junction creation")
    else:
        link.symlink_to(target, target_is_directory=True)
    return link


def test_linked_parent_allows_resume_and_offline_reopen(
    local, linked_folder, monkeypatch
):
    page, export = local
    folder = linked_folder / "study"
    save = Checkpoint.save_part

    def interrupt(job, key, frame):
        save(job, key, frame)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "save_part", interrupt)
        with pytest.raises(KeyboardInterrupt):
            fedstatru.download(31074, FILTERS, directory=folder, part_size=1)
    first = snapshot(folder)["part-1.1.parquet"]
    resumed = fedstatru.download(31074, FILTERS, directory=folder)
    assert not resumed.reused and resumed.directory == folder.resolve()
    assert snapshot(folder)["part-1.1.parquet"] == first
    assert [call.args[1].fields[1].values[0][0] for call in export.call_args_list] == [
        "2024",
        "2025",
    ]
    monkeypatch.setattr(_http, "client", Mock(side_effect=AssertionError("offline")))
    reopened = fedstatru.download(31074, FILTERS, directory=folder)
    assert reopened.reused and reopened.collect(values="raw").equals(DATA)
    assert page.call_count == 3


def test_linked_job_itself_is_rejected_before_writing(local, linked_folder):
    with pytest.raises(fedstatru.CheckpointError, match="link"):
        fedstatru.download(31074, FILTERS, directory=linked_folder)
    assert not list(linked_folder.iterdir())
    assert not local[0].called and not local[1].called


@pytest.mark.parametrize(
    "error",
    [
        BrokenPipeError(),
        ValueError("closed stream"),
        UnicodeEncodeError("ascii", "·", 0, 1, "unsupported"),
    ],
)
def test_completion_output_failure_does_not_fail_job(local, monkeypatch, error):
    failed_writes = []

    def write(text):
        if text.startswith("==> Complete · 2 rows"):
            failed_writes.append(text)
            raise error

    stream = Mock(isatty=Mock(return_value=False), write=write)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stream)
        job = fedstatru.download(31074, FILTERS, directory="study")
    assert len(failed_writes) == 1
    assert job.collect(values="raw").equals(DATA)
    assert Checkpoint.open(job.directory).data["status"] == "complete"
    names = [item["event"] for item in events(job.directory)]
    assert names[-1] == "complete" and "failed" not in names


def test_diagnostic_file_failure_still_stops_download(local, monkeypatch, tmp_path):
    original = Path.open

    def deny(path, *args, **kwargs):
        if path == tmp_path / "study" / "events.jsonl":
            raise PermissionError("cannot append diagnostics")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny)
    with pytest.raises(fedstatru.CheckpointError) as error:
        fedstatru.download(31074, FILTERS, directory="study")
    assert error.value.reason == "io"
    assert not local[1].called


def test_directory_required_before_io(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _http, "client", Mock(side_effect=AssertionError("unexpected client"))
    )
    with pytest.raises(TypeError, match="directory"):
        fedstatru.download(31074, FILTERS)
    with pytest.raises(TypeError):
        fedstatru.download(31074, FILTERS, "job")
    for directory in (None, "", "  ", Path("  ")):
        with pytest.raises(ValueError, match="directory"):
            fedstatru.download(31074, FILTERS, directory=directory)
    assert list(tmp_path.iterdir()) == [tmp_path / "logs"]


def test_explicit_http_progress_and_offline_reuse(
    monkeypatch, tmp_path, capsys, caplog
):
    caplog.set_level(logging.DEBUG, logger="fedstatru")
    monkeypatch.setattr(_http, "_pacer", _http._Pacer())
    monkeypatch.setattr(_http.time, "sleep", lambda _: None)
    send = Mock(
        side_effect=[
            httpx.Response(
                200, text=DATED, headers={"Set-Cookie": "sid=private-cookie; Path=/"}
            ),
            httpx.Response(200, content=XML, headers={"Content-Type": "text/xml"}),
            httpx.Response(200, text=DATED),
        ]
    )
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    job = fedstatru.download(31074, FILTERS, directory="study")
    assert job.directory == tmp_path / "study"
    assert not job.reused
    assert "Complete · 2 rows" in capsys.readouterr().err
    assert repr(job) == str(job) == "Fedstat 31074: complete · 1 part · 2 rows · study"
    assert job._job_id not in repr(job) and "_job_id" not in repr(job)
    assert job.parts == 1 and job.rows == 2
    assert job.selection.indicator_id == "31074"
    assert len(repr(job).splitlines()) == 1
    monkeypatch.setattr(_http, "client", Mock(side_effect=AssertionError("offline")))
    again = fedstatru.download(31074, FILTERS, directory=job.directory, progress=False)
    assert again.reused and not capsys.readouterr().err
    assert repr(again) == "Fedstat 31074: complete (reused) · 1 part · 2 rows · study"
    opened = fedstatru.Download.open(job.directory)
    assert opened.reused and opened.parts == 1 and opened.rows == 2
    assert opened.selection == job.selection
    requests = [call.args[0] for call in send.call_args_list]
    assert [r.method for r in requests] == ["GET", "POST", "GET"]
    assert b"fixture-token" in requests[1].content
    assert requests[1].headers["cookie"] == "sid=private-cookie"
    history = events(job.directory)
    records = [r for r in caplog.records if r.name == "fedstatru"]
    assert [r.fedstatru for r in records] == history
    for record, item in zip(records, history, strict=True):
        if item["event"] in (
            "start",
            "phase",
            "request_pending",
            "request",
            "response",
            "transfer",
        ):
            assert record.levelno == logging.DEBUG
        if item["event"] in ("saved", "complete", "reused"):
            assert record.levelno == logging.INFO
        if record.levelno == logging.DEBUG:
            assert json.loads(record.getMessage()) == item
    assert (
        records[-1].getMessage()
        == "==> Indicator 31074 · complete (reused offline) · 2 rows"
    )
    assert [e["method"] for e in history if e["event"] == "request"] == [
        "GET",
        "POST",
        "GET",
    ]
    assert len({e["run_id"] for e in history}) == 2
    assert history[-1]["event"] == "reused" and history[-1]["offline"] is True
    assert all(
        value not in str(history)
        for value in ("private-cookie", "fixture-token", job.directory.name)
    )


@pytest.mark.parametrize("rows", [0, 1])
def test_summary_uses_verified_counts_without_reopening(local, monkeypatch, rows):
    monkeypatch.setattr(
        engine, "export", Mock(side_effect=[DATA.head(rows), DATA.clear()])
    )
    job = fedstatru.download(31074, FILTERS, directory="data/cpi-study", part_size=1)
    monkeypatch.setattr(
        Checkpoint, "open", Mock(side_effect=AssertionError("unexpected read"))
    )
    monkeypatch.setattr(
        Checkpoint, "read_part", Mock(side_effect=AssertionError("unexpected read"))
    )
    quantity = "1 row" if rows else "0 rows"
    assert (
        repr(job) == f"Fedstat 31074: complete · 2 parts · {quantity} · data/cpi-study"
    )


def test_download_open_and_write_parquet_offline(local, tmp_path, monkeypatch):
    job = fedstatru.download(31074, FILTERS, directory="study")
    monkeypatch.setattr(_http, "client", Mock(side_effect=AssertionError("offline")))
    before = snapshot(job.directory)
    opened = fedstatru.Download.open(job.directory)
    assert opened.reused and opened.parts == 1 and opened.rows == 2
    assert snapshot(job.directory) == before  # does not append to events.jsonl

    # Ordinary output files inside the download directory are allowed.
    inside = opened.directory / "result.parquet"
    assert opened.write_parquet(inside) == inside
    assert pl.read_parquet(inside).equals(job.collect())
    inside.unlink()

    dest = tmp_path / "out" / "cpi.parquet"
    assert opened.write_parquet(dest) == dest
    assert pl.read_parquet(dest).equals(job.collect())

    dest.write_bytes(b"keep-me")
    with monkeypatch.context() as patch:
        patch.setattr(
            pl.LazyFrame, "sink_parquet", Mock(side_effect=OSError("disk full"))
        )
        with pytest.raises(OSError, match="disk full"):
            opened.write_parquet(dest)
    assert dest.read_bytes() == b"keep-me"
    assert not list(dest.parent.glob("*.partial"))

    with pytest.raises(IsADirectoryError):
        opened.write_parquet(dest.parent)
    with pytest.raises(ValueError, match="nonempty"):
        fedstatru.Download.open("   ")
    with pytest.raises(ValueError, match="nonempty"):
        opened.write_parquet("   ")

    # Lock held during write_parquet prevents concurrent writers.
    with locked(job.directory), pytest.raises(fedstatru.CheckpointError, match="busy"):
        opened.write_parquet(dest)

    # Incomplete folder rejected by Download.open().
    saved = Checkpoint.open(job.directory)
    saved.data["status"] = "running"
    saved.commit()
    with pytest.raises(fedstatru.CheckpointError, match="incomplete"):
        fedstatru.Download.open(job.directory)


def test_write_parquet_rejects_checkpoint_owned_files(local, tmp_path, monkeypatch):
    job = fedstatru.download(31074, FILTERS, directory="study", part_size=1)
    monkeypatch.setattr(_http, "client", Mock(side_effect=AssertionError("offline")))
    before = snapshot(job.directory)
    part_name = min(p.name for p in job.directory.glob("part-*.parquet"))
    targets = [
        job.directory / part_name,
        job.directory / "manifest.json",
        job.directory / "events.jsonl",
        job.directory / ".fedstat.lock",
        job.directory / "sub" / ".." / part_name,
        job.directory / part_name.upper(),
        job.directory / "MANIFEST.JSON",
    ]
    if os.name != "nt":
        # Case-distinct names are separate files on case-sensitive POSIX filesystems.
        targets = targets[:-2]
    for bad in targets:
        with pytest.raises(fedstatru.CheckpointError) as caught:
            job.write_parquet(bad)
        assert caught.value.reason == "mismatch"
    alias = tmp_path / "alias.parquet"
    try:
        alias.hardlink_to(job.directory / part_name)
    except OSError:
        alias = None
    if alias is not None:
        with pytest.raises(fedstatru.CheckpointError) as caught:
            job.write_parquet(alias)
        assert caught.value.reason == "mismatch"
    assert snapshot(job.directory) == before
    assert not list(job.directory.glob("*.partial"))
    assert job.collect(values="raw").equals(DATA)


def test_download_write_parquet_empty_job(local, tmp_path, monkeypatch):
    monkeypatch.setattr(
        engine,
        "export",
        Mock(return_value=pl.DataFrame(schema={"ObsValue": pl.String})),
    )
    job = fedstatru.download(31074, FILTERS, directory="empty-study")
    assert job.rows == 0 and job.parts == 1
    out = tmp_path / "empty.parquet"
    job.write_parquet(out)
    assert pl.read_parquet(out).equals(job.collect())
    raw_out = tmp_path / "empty-raw.parquet"
    job.write_parquet(raw_out, values="raw")
    assert pl.read_parquet(raw_out).equals(job.collect(values="raw"))


def test_style_stderr_uses_color_only_on_tty_without_no_color(monkeypatch):
    from fedstatru._checkpoint import _style_stderr

    class FakeTTY:
        def isatty(self):
            return True

    class FakePipe:
        def isatty(self):
            return False

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("WT_SESSION", "test")
    monkeypatch.setattr(sys, "stderr", FakeTTY())
    styled = _style_stderr("==> Complete · 2 rows", "complete")
    assert styled.startswith("\033[1;32m==>\033[0m")
    monkeypatch.setenv("NO_COLOR", "1")
    assert _style_stderr("==> Complete · 2 rows", "complete") == "==> Complete · 2 rows"
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stderr", FakePipe())
    assert _style_stderr("==> Complete · 2 rows", "complete") == "==> Complete · 2 rows"


@pytest.mark.parametrize("suffix", ["undated-001", "2026-12-18"])
def test_legacy_folder_resumes_then_reopens_by_path(local, monkeypatch, suffix):
    page, export = local
    if suffix.startswith("undated"):
        page.return_value = _page_data("31074", HTML)
    save = Checkpoint.save_part

    def stop(job, key, frame):
        save(job, key, frame)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoint, "save_part", stop)
        with pytest.raises(KeyboardInterrupt) as caught:
            fedstatru.download(31074, FILTERS, directory="source", part_size=1)
    assert "events.jsonl" in caught.value.__notes__[0]
    folder = shutil.copytree(
        "source", Path.cwd() / f"fedstat-31074-0123456789abcdef-{suffix}"
    )
    names = set(Path.cwd().iterdir())
    first = snapshot(folder)["part-1.1.parquet"]
    resumed = fedstatru.download(31074, FILTERS, directory=folder)
    assert not resumed.reused and resumed.directory == folder
    assert (page.call_count, export.call_count) == (3, 2)
    assert [c.args[1].fields[1].values[0][0] for c in export.call_args_list] == [
        "2024",
        "2025",
    ]
    before = snapshot(folder)
    assert before["part-1.1.parquet"] == first
    monkeypatch.setattr(_http, "client", Mock(side_effect=AssertionError("offline")))
    reopened = fedstatru.download(31074, FILTERS, directory=folder)
    assert reopened.reused and reopened.collect().equals(resumed.collect())
    assert set(Path.cwd().iterdir()) == names
    assert {k: v for k, v in snapshot(folder).items() if k != "events.jsonl"} == {
        k: v for k, v in before.items() if k != "events.jsonl"
    }


@pytest.mark.parametrize("dated", [True, False])
@pytest.mark.parametrize("problem", ["busy", "corrupt", "cleaned", "stale", "mismatch"])
def test_explicit_reopen_checks_existing_job(local, dated, problem):
    page, export = local
    if not dated:
        page.return_value = _page_data("31074", HTML)
    job = fedstatru.download(31074, FILTERS, directory="fedstat-test")
    folder = job.directory
    filters = FILTERS
    guard = nullcontext()
    if problem == "busy":
        guard = locked(folder)
    elif problem == "corrupt":
        (folder / "part-1.parquet").write_bytes(b"broken")
    elif problem == "cleaned":
        fedstatru.cleanup(job)
    elif problem == "mismatch":
        filters = {**FILTERS, "Год": 2024}
    else:
        saved = Checkpoint.open(folder)
        saved.data["status"] = "stale"
        saved.commit()
    before = snapshot(folder)
    with (
        guard,
        pytest.raises((fedstatru.CheckpointError, fedstatru.MetadataChanged)) as caught,
    ):
        fedstatru.download(31074, filters, directory=folder)
    if problem in ("busy", "cleaned"):
        assert caught.value.reason == problem
    assert list(Path.cwd().glob("fedstat-*")) == [folder]
    assert snapshot(folder)["manifest.json"] == before["manifest.json"]
    assert export.call_count == 1


def test_fresh_directory_never_falls_back_to_old_results(local, tmp_path):
    page, export = local
    job = fedstatru.download(31074, FILTERS, directory="old")
    before = snapshot(job.directory)
    page.side_effect = fedstatru.ServiceError(
        "private-body", reason="access_refused", retry_after=400
    )
    with pytest.raises(fedstatru.ServiceError) as caught:
        fedstatru.download(31074, FILTERS, directory="new")
    assert caught.value.retry_after == 400 and not caught.value.retryable
    log = tmp_path / "new" / "events.jsonl"
    assert str(log) in caught.value.__notes__[0]
    assert events(log.parent)[-1]["event"] == "failed"
    assert "private-body" not in log.read_text()
    assert snapshot(job.directory) == before
    assert (page.call_count, export.call_count) == (3, 1)


def test_discovery_and_export_share_recovery_and_deadline(local, monkeypatch):
    page, export = local
    waits = []
    clock = SimpleNamespace(monotonic=lambda: sum(waits), sleep=waits.append)
    for module in (engine, _http, _recovery):
        monkeypatch.setattr(module, "time", clock)
    page.side_effect = [_http.TemporaryFailure("busy"), (PAGE, TOKEN)]
    export.side_effect = _http.TemporaryFailure("busy")
    with pytest.raises(fedstatru.TimeLimitExceeded) as caught:
        fedstatru.download(
            31074,
            FILTERS,
            directory="fedstat-test",
            recovery_pauses=(60, 70),
            time_limit=100,
            max_attempts=1,
        )
    assert waits == [60] and caught.value.retry_after == 70
    assert (page.call_count, export.call_count) == (2, 1)
    (folder,) = Path.cwd().glob("fedstat-*")
    assert str(folder) in str(caught.value)
    assert [e["seconds"] for e in events(folder) if e["event"] == "recovery"] == [
        60,
        70,
    ]


def test_invalid_options_precede_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _http, "client", Mock(side_effect=AssertionError("unexpected client"))
    )
    for options in (
        {"part_size": 0},
        {"max_parts": 0},
        {"recovery_pauses": [1]},
        {"progress": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            fedstatru.download(31074, FILTERS, directory="fedstat-test", **options)
    with pytest.raises(fedstatru.InvalidSelection):
        fedstatru.download(31074, {"Год": True}, directory="fedstat-test")
    assert not list(tmp_path.glob("fedstat-*"))


def test_unwritable_target_stops_before_export(local, monkeypatch):
    page, export = local
    mkdir = Path.mkdir

    def deny(path, *args, **kwargs):
        if path.parent == Path.cwd():
            raise PermissionError("read only")
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", deny)
    with pytest.raises(fedstatru.CheckpointError, match="permissions"):
        fedstatru.download(31074, FILTERS, directory="fedstat-test")
    assert not page.called and not export.called


@pytest.mark.parametrize(
    "files",
    [
        ("notes.txt",),
        ("manifest.json", "events.jsonl"),
        ("notes.txt", "events.jsonl"),
        (".fedstat.lock", "notes.txt", "events.jsonl"),
    ],
)
def test_rejected_folder_keeps_entire_listing_and_contents(local, files):
    folder = Path("other")
    folder.mkdir()
    for name in files:
        (folder / name).write_bytes(b"original content")
    before = snapshot(folder)
    with pytest.raises(
        fedstatru.CheckpointError, match="empty directory|Invalid manifest"
    ):
        fedstatru.download(31074, FILTERS, directory=folder)
    assert snapshot(folder) == before
    assert not any(call.called for call in local)


def test_interrupted_setup_can_restart_but_late_unrelated_file_is_rejected(local):
    folder = Path("job")
    with locked(folder):
        log = folder / "events.jsonl"
        log.write_bytes(b"{}\n")
        other = folder / "other.txt"
        other.touch()
        with pytest.raises(fedstatru.CheckpointError, match="empty directory"):
            Checkpoint.open(folder, {"indicator_id": "31074"})
        other.unlink()
    assert fedstatru.download(31074, FILTERS, directory=folder).collect().height == 2
    assert log.read_bytes().startswith(b"{}\n")


@pytest.mark.parametrize("link", [True, False])
def test_unrelated_or_redirected_target_is_untouched(local, link):
    folder = Path("fedstat-test")
    target = Path("unrelated") if link else folder
    target.mkdir()
    (target / "events.jsonl").write_bytes(b"unrelated")
    if link:
        try:
            folder.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("Cannot create directory symlink")
    before = snapshot(target)
    with pytest.raises(fedstatru.CheckpointError):
        fedstatru.download(31074, FILTERS, directory="fedstat-test")
    assert snapshot(target) == before and not local[1].called
