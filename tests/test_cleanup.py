"""Exercise irreversible cleanup only inside pytest's scratch directories."""

import json
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

import fedstatru
from fedstatru import _http
from fedstatru._checkpoint import Checkpoint, locked
from fedstatru.indicator import _parse_page

FIXTURES = Path(__file__).parent / "fixtures"
FILTERS = {"Year": "*", "Area": "First"}


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _http, "client", Mock(side_effect=AssertionError("unexpected HTTP"))
    )
    page = _parse_page(
        "31074", (FIXTURES / "indicator.html").read_text(encoding="utf-8")
    )
    raw = fedstatru.read_sdmx(FIXTURES / "generic.xml", values="raw")
    request = {"indicator_id": page.id, "filters": FILTERS}
    saved = Checkpoint.start(tmp_path, request, page.select(FILTERS), None, 1)
    saved.record_split("1", 1, 2)
    saved.save_part("1.1", raw.head(1))
    saved.save_part("1.2", raw.tail(1))
    saved.data["status"] = "complete"
    saved.commit()
    return fedstatru.download(31074, FILTERS, directory=tmp_path)


def status(directory):
    return json.loads((directory / "manifest.json").read_bytes())["status"]


def assert_unavailable(job):
    for read in (
        job.collect,
        job.scan,
        lambda: fedstatru.download(31074, FILTERS, directory=job.directory),
    ):
        with pytest.raises(fedstatru.CheckpointError) as caught:
            read()
        assert caught.value.reason == "cleaned"
        assert "new directory" in str(caught.value)


def test_cleanup_preserves_everything_except_listed_parts(job, tmp_path):
    (tmp_path / "part-9.parquet").write_bytes(b"unrelated")
    job.write_parquet(tmp_path / "result.parquet")
    keep = {
        name: (tmp_path / name).read_bytes()
        for name in ("events.jsonl", "part-9.parquet", "result.parquet")
    }
    fedstatru.cleanup(job)
    assert status(tmp_path) == "cleaned"
    assert not (tmp_path / "part-1.1.parquet").exists()
    assert not (tmp_path / "part-1.2.parquet").exists()
    # Even reusing the old filename after completion must be safe.
    other = tmp_path / "part-1.1.parquet"
    other.write_bytes(b"new file")
    fedstatru.cleanup(str(tmp_path))
    assert other.read_bytes() == b"new file"
    for name, content in keep.items():
        assert (tmp_path / name).read_bytes() == content
    assert_unavailable(job)
    assert (tmp_path / "events.jsonl").read_bytes() == keep["events.jsonl"]


@pytest.mark.parametrize(
    "problem", ["missing", "changed", "path", "hardlink", "directory", "duplicate"]
)
def test_bad_last_target_preserves_first_and_manifest(job, tmp_path, problem):
    first = tmp_path / "part-1.1.parquet"
    last = tmp_path / "part-1.2.parquet"
    saved = Checkpoint.open(tmp_path)
    if problem == "missing":
        last.unlink()
    elif problem == "changed":
        last.write_bytes(b"changed")
    elif problem == "path":
        saved.parts["1.2"]["file"] = "../part-1.2.parquet"
        saved.commit()
    elif problem == "hardlink":
        try:
            (tmp_path / "other").hardlink_to(last)
        except PermissionError:
            pytest.skip("This filesystem restricts hard link creation")
    elif problem == "directory":
        last.unlink()
        last.mkdir()
    else:
        saved.save_part("1.2", next(saved.frames()))
    before = first.read_bytes(), (tmp_path / "manifest.json").read_bytes()
    with pytest.raises((fedstatru.CheckpointError, fedstatru.SDMXError)):
        fedstatru.cleanup(tmp_path)
    assert (first.read_bytes(), (tmp_path / "manifest.json").read_bytes()) == before


def test_cleanup_checks_lock_handle_and_status(job, tmp_path):
    with locked(tmp_path), pytest.raises(fedstatru.CheckpointError, match="busy"):
        fedstatru.cleanup(job)
    with pytest.raises(fedstatru.CheckpointError, match="replaced"):
        fedstatru.cleanup(replace(job, _job_id="previous"))
    saved = Checkpoint.open(tmp_path)
    saved.data["status"] = "running"
    saved.commit()
    with pytest.raises(fedstatru.CheckpointError, match="incomplete"):
        fedstatru.cleanup(tmp_path)
    saved.data["status"] = "stale"
    saved.commit()
    with pytest.raises(fedstatru.MetadataChanged):
        fedstatru.cleanup(job)
    assert len(list(saved.frames())) == 2


def test_cleanup_rejects_non_job_directory_without_creating_it(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        fedstatru.cleanup("")
    directory = tmp_path / "absent"
    with pytest.raises(fedstatru.CheckpointError):
        fedstatru.cleanup(directory)
    assert not directory.exists()


def test_cleanup_marker_must_commit_before_deletion(job, tmp_path, monkeypatch):
    monkeypatch.setattr(Checkpoint, "commit", Mock(side_effect=OSError("disk full")))
    with pytest.raises(fedstatru.CheckpointError):
        fedstatru.cleanup(job)
    assert status(tmp_path) == "complete"
    assert job.collect().height == 2


@pytest.mark.parametrize("failures", [1, 3])
def test_windows_manifest_replace_retry_is_atomic_and_bounded(
    job, tmp_path, monkeypatch, failures
):
    rename = os.replace
    attempts = []

    def deny(source, target):
        attempts.append(target)
        if len(attempts) <= failures:
            error = PermissionError("access denied")
            error.winerror = 5
            raise error
        rename(source, target)

    monkeypatch.setattr(os, "replace", deny)
    if failures == 1:
        fedstatru.cleanup(job)
        assert status(tmp_path) == "cleaned"
    else:
        before = (tmp_path / "manifest.json").read_bytes()
        with pytest.raises(fedstatru.CheckpointError) as error:
            fedstatru.cleanup(job)
        assert error.value.reason == "io"
        assert (tmp_path / "manifest.json").read_bytes() == before
        assert job.collect().height == 2
    assert attempts == [tmp_path / "manifest.json"] * 3


def test_cleanup_checks_again_if_target_changes_after_preflight(
    job, tmp_path, monkeypatch
):
    first = tmp_path / "part-1.1.parquet"
    original = Checkpoint.commit

    def replace_file(saved):
        original(saved)
        if saved.data["status"] == "cleaning":
            first.write_bytes(b"replaced")

    monkeypatch.setattr(Checkpoint, "commit", replace_file)
    with pytest.raises(fedstatru.CheckpointError, match="changed"):
        fedstatru.cleanup(job)
    assert first.read_bytes() == b"replaced"
    assert (tmp_path / "part-1.2.parquet").exists()


def test_interrupted_cleanup_rechecks_remaining_parts(job, tmp_path, monkeypatch):
    first = tmp_path / "part-1.1.parquet"
    last = tmp_path / "part-1.2.parquet"
    original = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == last:
            assert status(tmp_path) == "cleaning"
            raise KeyboardInterrupt
        original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        with pytest.raises(KeyboardInterrupt):
            fedstatru.cleanup(tmp_path)
    assert not first.exists()
    assert_unavailable(job)
    content = last.read_bytes()
    last.write_bytes(b"changed after interruption")
    with pytest.raises(fedstatru.CheckpointError, match="damaged"):
        fedstatru.cleanup(job)
    assert last.exists() and status(tmp_path) == "cleaning"
    last.write_bytes(content)
    fedstatru.cleanup(job)
    assert not last.exists() and status(tmp_path) == "cleaned"
    assert_unavailable(job)


def test_cleanup_refuses_symlinks(job, tmp_path):
    last = tmp_path / "part-1.2.parquet"
    other = last.rename(tmp_path / "keep.parquet")
    try:
        last.symlink_to(other)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows requires permission to create symbolic links")
        raise
    with pytest.raises(fedstatru.CheckpointError):
        fedstatru.cleanup(job)
    assert last.is_symlink() and other.is_file()
    assert (tmp_path / "part-1.1.parquet").exists()
