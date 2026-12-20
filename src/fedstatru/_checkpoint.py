"""Single-writer, versioned Fedstat download directories."""

import hashlib
import io
import json
import logging
import os
import re
import stat
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import polars as pl

from ._export import check_years
from ._partition import format_wait, split, verify_split
from .errors import CheckpointError, FedstatError, MetadataChanged
from .selection import Selection, _unique_keys, request_key


def _check_setup(directory: Path):
    """Only an interrupted setup can already have a log or temporary files."""
    lock = directory / ".fedstat.lock"
    for path in directory.iterdir():
        if path == lock:
            continue
        if (
            path.name == "events.jsonl" or path.match(".fedstat-*.tmp")
        ) and lock.exists():
            continue
        raise CheckpointError(
            f"No manifest in {directory}. Use a new empty directory.", reason="damaged"
        )


@contextmanager
def locked(directory: Path, *, require_existing=False):
    """The OS releases this lock even if the writer is killed."""
    try:
        path = directory / ".fedstat.lock"
        if directory.is_symlink() or directory.resolve() != Path(
            os.path.abspath(directory)
        ):
            raise CheckpointError(
                f"Unexpected directory link at {directory}.", reason="damaged"
            )
        if require_existing:
            if (
                not directory.is_dir()
                or _file_identity(directory / "manifest.json") is None
            ):
                raise CheckpointError(
                    f"Expected an existing download directory without links at {directory}.",
                    reason="damaged",
                )
            if _file_identity(path) is None:
                # A different application may also have a manifest.json.
                Checkpoint.open(directory, for_cleanup=True)
        else:
            directory.mkdir(parents=True, exist_ok=True)
            if not (directory / "manifest.json").is_file():
                _check_setup(directory)
        if path.is_symlink():
            raise CheckpointError(f"Unexpected lock link in {directory}.")
        with path.open("a+b") as handle:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise CheckpointError(
                    f"Download directory is busy: {directory}. Try later.",
                    reason="busy",
                ) from exc
            try:
                yield
            finally:
                if sys.platform == "win32":
                    # Release the same byte before close, even on interruption.
                    unwinding = sys.exception() is not None
                    try:
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        if not unwinding:
                            raise
    except FedstatError:
        raise
    except OSError as exc:
        raise CheckpointError(
            f"Cannot access {directory}. Check permissions and free space."
        ) from exc


def _replace_atomic(temporary: Path, path: Path) -> None:
    # Windows may briefly deny replacement while another reader closes.
    # Retry only the atomic rename, never write through the destination.
    for attempt in range(3):
        try:
            os.replace(temporary, path)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))


@contextmanager
def _atomic(path: Path):
    temporary = path.with_name(f".fedstat-{uuid4().hex}.tmp")
    try:
        with temporary.open("x+b") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        _replace_atomic(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _file_identity(path: Path):
    """Reject links, Windows reparse points and special files."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise CheckpointError(f"Unsafe file at {path}.", reason="damaged")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


class Checkpoint:
    def __init__(self, directory: Path, data: dict):
        self.directory = directory
        self.data = data
        self.root = Selection._from_dict(data["selection"])
        self.updated = (
            date.fromisoformat(data["updated"]) if data["updated"] is not None else None
        )
        changed = data.get("update_date_changed")
        if changed is not None and (type(changed) is not bool or self.updated is None):
            raise ValueError("Invalid update_date_changed")
        self.parts = data["parts"]

    @classmethod
    def start(cls, directory, request, root, updated, part_size):
        job = cls(
            directory,
            {
                "version": 1,
                "job_id": uuid4().hex,
                "request": request,
                "selection": root._to_dict(),
                "updated": updated.isoformat() if updated else None,
                "update_date_changed": False if updated else None,
                "part_size": part_size,
                "status": "running",
                "parts": {"1": {"status": "pending"}},
            },
        )
        job.commit()
        return job

    @classmethod
    def open(cls, directory: Path, request: dict | None = None, *, for_cleanup=False):
        path = directory / "manifest.json"
        if not path.exists():
            if request is None:
                raise CheckpointError(
                    f"No manifest in {directory}. Use a new empty directory.",
                    reason="damaged",
                )
            _check_setup(directory)
            return None
        incoming = request_key(request) if request is not None else None
        try:
            if path.is_symlink():
                raise ValueError
            data = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
            )
            if (
                not isinstance(data, dict)
                or data.pop("sha256") != _digest(data)
                or data["version"] != 1
            ):
                raise ValueError
            status = data["status"]
            if (
                status not in ("running", "complete", "stale", "cleaning", "cleaned")
                or not data["job_id"]
            ):
                raise ValueError
            if status in ("cleaning", "cleaned") and not for_cleanup:
                state = (
                    "Cleanup started. Repeat cleanup() to finish."
                    if status == "cleaning"
                    else "Download was cleaned."
                )
                raise CheckpointError(
                    f"{state} Parts in {directory} are unavailable. Use a new directory.",
                    reason="cleaned",
                )
            if (
                type(data["part_size"]) is not int
                or not 1 <= data["part_size"] <= 250_000
            ):
                raise ValueError
            job = cls(directory, data)
            if (
                incoming is not None
                and (saved := request_key(data["request"])) != incoming
            ):
                if saved[1] != incoming[1]:
                    difference = "indicator ID changed"
                elif saved[0] != incoming[0]:
                    difference = "a filter dictionary and a pinned Selection identify different jobs"
                elif saved[0] == "selection":
                    difference = "selected website IDs changed"
                else:
                    difference = "filter choices changed"
                raise CheckpointError(
                    f"Different request in {directory}: {difference}. "
                    "Resume with the original request or use a new directory.",
                    reason="mismatch",
                )
            if data["status"] == "stale":
                raise MetadataChanged(
                    f"Saved data or metadata is inconsistent in {directory}. Start in a new directory."
                )
            for key, _ in job.leaves():
                entry = job.parts[key]
                if entry["status"] == "complete":
                    if (
                        entry["file"] != f"part-{key}.parquet"
                        or type(entry["rows"]) is not int
                    ):
                        raise ValueError
                    if not isinstance(entry["sha256"], str) or entry["rows"] < 0:
                        raise ValueError
                elif entry["status"] != "pending" or status != "running":
                    raise ValueError
            return job
        except (AttributeError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise CheckpointError(
                f"Invalid manifest in {directory}. Restore it or start in a new directory.",
                reason="damaged",
            ) from exc

    def commit(self):
        data = {**self.data, "sha256": _digest(self.data)}
        with _atomic(self.directory / "manifest.json") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    def leaves(self):
        # Manifest v1 fixes field ties, ID ordering, group boundaries and child
        # numbering. Preserve v1 replay or bump the version before changing them.
        pending = [("1", self.root)]
        visited = 0
        while pending:
            key, part = pending.pop()
            visited += 1
            entry = self.parts[key]
            if entry["status"] != "split":
                yield key, part
                continue
            limit = entry["limit"]
            if limit is not None and (
                type(limit) is not int or not 1 <= limit <= 250_000
            ):
                raise CheckpointError(
                    f"Invalid split limit for part {key}.", reason="damaged"
                )
            children = split(part, limit)
            try:
                verify_split(part, children)
            except FedstatError as exc:
                raise CheckpointError(
                    f"Invalid split for part {key} in {self.directory}.",
                    reason="damaged",
                ) from exc
            if len(children) != entry["children"]:
                raise CheckpointError(
                    f"Invalid child count for part {key}.", reason="damaged"
                )
            pending.extend(
                (f"{key}.{i}", children[i - 1]) for i in range(len(children), 0, -1)
            )
        if visited != len(self.parts):
            raise CheckpointError("Unreachable parts in manifest.", reason="damaged")

    def record_split(self, key, limit, count):
        self.parts[key] = {"status": "split", "limit": limit, "children": count}
        for i in range(1, count + 1):
            self.parts[f"{key}.{i}"] = {"status": "pending"}
        self.commit()

    def save_part(self, key: str, frame: pl.DataFrame):
        path = self.directory / f"part-{key}.parquet"
        with _atomic(path) as stream:
            frame.write_parquet(stream)
            stream.seek(0)
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        self.parts[key] = {
            "status": "complete",
            "file": path.name,
            "sha256": checksum,
            "rows": frame.height,
        }
        self.commit()

    def read_part(self, key: str, part: Selection, *, progress=None) -> pl.DataFrame:
        entry = self.parts[key]
        if entry["status"] != "complete":
            raise CheckpointError(
                f"Part {key} is incomplete. Resume download() in {self.directory}."
            )
        path = self.directory / entry["file"]
        try:
            if path.is_symlink() or path.name != f"part-{key}.parquet":
                raise ValueError
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != entry["sha256"]:
                raise ValueError
            frame = pl.read_parquet(io.BytesIO(content))
            if (
                frame.height != entry["rows"]
                or "ObsValue" not in frame.columns
                or any(dtype != pl.String for dtype in frame.dtypes)
            ):
                raise ValueError
        except (FileNotFoundError, ValueError, pl.exceptions.PolarsError) as exc:
            raise CheckpointError(
                f"Missing or damaged part {key} at {path}. Restore it or start in a new directory.",
                reason="damaged",
            ) from exc

        try:
            conclusive = check_years(frame, part, self.root.fields)
        except MetadataChanged as exc:
            raise CheckpointError(
                f"Part {key}: {exc} Keep this copy and start in a new directory.",
                reason="damaged",
            ) from exc
        if not conclusive and progress:
            progress("inconclusive_labels", part=key, fields=1)
        return frame

    def frames(self, *, only=None, progress=None) -> Iterator[pl.DataFrame]:
        for key, part in self.leaves():
            if only is not None and key not in only:
                continue
            yield self.read_part(key, part, progress=progress)

    def cleanup_targets(self):
        targets = {}
        for key, _ in self.leaves():
            path = self.directory / self.parts[key]["file"]
            identity = _file_identity(path)
            if identity is None:
                if self.data["status"] == "cleaning":
                    continue
                raise CheckpointError(f"Missing part at {path}.", reason="damaged")
            targets[key] = path, identity
        return targets


def _quantity(n: int, unit: str) -> str:
    return f"{n:,} {unit}" + ("" if n == 1 else "s")


def _coverage(info: dict) -> str:
    # Round down so even a tiny unfinished leaf prevents a premature 100%.
    tenths = 1000 * info["covered"] // info["combinations"]
    return f"{tenths / 10:g}% covered"


def _progress_line(
    event: str, info: dict, code: str, *, elapsed: float = 0.0
) -> str | None:
    if event == "verify":
        return f"==> Indicator {code} · checking saved parts"
    if event == "plan":
        total = info["total_parts"]
        line = f"==> Indicator {code} · {_quantity(total, 'part')} planned"
        saved = total - info["pending_parts"]
        if saved:
            line += f" ({saved:,} saved · {_quantity(info['saved_rows'], 'row')} · {_coverage(info)})"
        return line
    if event in ("part", "saved"):
        prefix = f"[{info['number']:,}/{info['total_parts']:,}]"
        if event == "part":
            return f"==> {prefix} Requesting {_quantity(info['combinations'], 'combination')}"
        return f"    Saved {_quantity(info['rows'], 'row')} · {_coverage(info)}"
    if event == "split" and info["reason"] == "adaptive":
        return f"    Export failed — splitting into smaller parts ({info['total_parts']:,} parts now planned)"
    if event == "part_size_advice":
        option = f"part_size={info['suggested_part_size']:_}"
        if info["persistent"]:
            return (
                f"    Tip: interrupt and rerun download() with {option} and the same "
                "request and directory (saved parts are kept)."
            )
        return (
            f"    Tip: fetch() starts fresh on retry — for resumable work, try "
            f"download() with {option}."
        )
    if event == "wait" and info["seconds"] >= 5:
        operation = info["operation"]
        target = f"next {operation}" if operation else "retrying"
        if operation == "metadata":
            target = "requesting metadata"
        return f"    Waiting {info['seconds']:.0f} s before {target}"
    if event in ("retry", "recovery"):
        cause = {
            "temporary": "Temporary request failure",
            "rate_limited": "Fedstat rate limit reached",
            "unexpected_response": "Unexpected response",
        }[info["reason"]]
        return (
            f"    {cause} — retrying after a pause"
            if event == "retry"
            else f"    {cause} — pausing before recovery"
        )
    if event == "check_metadata":
        return "==> Checking metadata for changes"
    if event == "update_date_unavailable":
        return "    Warning: no initial update date; date-based revision checks are unavailable."
    if event == "update_date_changed":
        change = (
            f"disappeared (was {info['old_updated']})"
            if info["new_updated"] is None
            else f"changed ({info['old_updated']} -> {info['new_updated']})"
        )
        return (
            f"Fedstat update date {change}. Continuing with the saved selection. "
            "The result may contain observations from different revisions."
        )
    if event == "validate":
        return "==> Validating saved parts"
    if event == "complete":
        summary = f"==> Complete · {_quantity(info['rows'], 'row')}"
        if elapsed >= 1:
            summary += f" in {format_wait(round(elapsed))}"
        return summary
    if event == "reused":
        offline = " offline" if info["offline"] else ""
        return f"==> Indicator {code} · complete (reused{offline}) · {_quantity(info['rows'], 'row')}"
    if event == "interrupted":
        if not info["persistent"]:
            return "==> Interrupted — run fetch() again to start over."
        return (
            f"==> Interrupted · {_quantity(info['saved_parts'], 'part')} saved "
            f"({_quantity(info['saved_rows'], 'row')}) — repeat download() with the same "
            "request and directory to resume."
        )
    if event == "failed":
        return f"==> Stopped during {info['stage']} — see the error for details."
    return None


def _style_stderr(line: str, event: str) -> str:
    """Add subtle Homebrew-style ANSI styling only on color-capable TTYs."""
    stream = sys.stderr
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty) or not isatty():
        return line
    if "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb":
        return line
    if sys.platform == "win32" and not (
        os.environ.get("WT_SESSION")
        or os.environ.get("TERM_PROGRAM")
        or os.environ.get("FORCE_COLOR")
    ):
        return line
    reset = "\033[0m"
    if line.startswith("==> "):
        color = {
            "complete": "\033[1;32m",
            "reused": "\033[1;32m",
            "failed": "\033[1;31m",
            "interrupted": "\033[1;33m",
        }.get(event, "\033[1;34m")
        return f"{color}==>{reset}{line[3:]}"
    if event in (
        "update_date_unavailable",
        "part_size_advice",
        "retry",
        "recovery",
    ):
        return f"\033[33m{line}{reset}"
    return line


_LOGGER = logging.getLogger("fedstatru")

# Never serialize request objects, arbitrary options, response text or messages.
_LOG_FIELDS = frozenset(
    """
    persistent time_limit max_attempts part_size max_parts preview_first
    proxy_configured recovery_pauses timeout
    part number rows saved_rows saved_parts total_parts pending_parts covered combinations
    initial_parts minimum_wait_seconds typical_wait_seconds pacing children fields offline
    failed_sizes suggested_part_size old_updated new_updated
    stage operation method attempt seconds wait_seconds blocked reason error cause
    http_status retry_after retryable transport transport_operation transport_attempt
    duration_seconds bytes_read finished content_category parser
""".split()  # noqa: SIM905
)


class Events:
    """Append one invocation's safe diagnostics, optionally showing brief progress."""

    def __init__(self, progress: bool, code: str, *, api: str | None = None):
        self.api = api
        self.path: Path | None = None
        self.pending: list[str] = []
        self.progress = progress
        self.run_id = uuid4().hex
        self.code = code if re.fullmatch("[0-9]+", code) else None
        self.job_id = None
        self.started = self.phase_start = time.monotonic()
        self.stage = "setup"
        self.part = None
        self.sequence = 0
        self.attempt = 1
        self.failure: dict = {}

    def attach(self, directory: Path):
        """Append discovery events only after verifying and locking the target."""
        path = directory / "events.jsonl"
        _file_identity(path)
        with path.open("a", encoding="utf-8") as log:
            log.writelines(self.pending)
        self.pending.clear()
        self.path = path

    def failure_log(self) -> Path:
        if self.path is None:
            self.attach(Path(mkdtemp(prefix="fedstat-log-")))
        assert self.path is not None
        return self.path

    def phase(self, stage: str):
        self.part = None
        self.failure.clear()
        now = time.monotonic()
        self("phase_end", duration_seconds=now - self.phase_start)
        self.stage = stage
        self.phase_start = now
        self("phase")

    def __call__(self, event: str, **details):
        if self.path is not None and self.path.is_symlink():
            raise CheckpointError(f"Unexpected log link at {self.path}.")
        if event == "part":
            self.part = details["part"]
            self.failure.clear()
        elif event == "request_pending":
            # The lock or pacing may exhaust the budget before a request is sent.
            self.failure.update(operation=details["operation"], attempt=self.attempt)
            self.failure.pop("http_status", None)
        elif event == "request":
            self.sequence += 1
        elif event == "response":
            self.failure["http_status"] = details["http_status"]
        elif event == "transport_error":
            details["attempt"] = self.attempt
            # A later request can exhaust the budget during a different operation.
            self.failure.update(
                transport=details["transport"],
                transport_operation=details["operation"],
                transport_attempt=self.attempt,
            )
        elif event == "wait_exceeded":
            details["attempt"] = self.attempt
            details["operation"] = self.failure.get("operation")
            self.failure["wait_seconds"] = details["wait_seconds"]
        now = time.monotonic()
        elapsed: float = now - self.started
        record = {
            "time": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "elapsed_seconds": elapsed,
            "stage": self.stage,
            "phase_seconds": now - self.phase_start,
            "event": event,
        }
        if self.api:
            record["api"] = self.api
        if self.code:
            record["indicator_id"] = self.code
        if isinstance(self.job_id, str) and re.fullmatch("[0-9a-f]{32}", self.job_id):
            record["job_id"] = self.job_id
        if self.part:
            record["part"] = self.part
        if event == "start":
            record["versions"] = {
                "python": sys.version.split()[0],
                **{name: version(name) for name in ("fedstatru", "polars", "httpx")},
            }
        if event in ("request", "response", "transfer", "transport_error"):
            record["request_id"] = self.sequence
        if self.failure.get("operation"):
            record.update(operation=self.failure["operation"], attempt=self.attempt)
        record.update(
            {k: v for k, v in details.items() if k in _LOG_FIELDS and v is not None}
        )
        message = json.dumps(record)
        progress_line = _progress_line(
            event, details, self.code or "?", elapsed=elapsed
        )
        if self.api and event in ("start", "success", "failed"):
            target = f" for indicator {self.code}" if self.code else ""
            progress_line = f"{self.api}(){target} · {event}"
        # Log once at creation, never again when buffered lines reach disk.
        # A broken application handler must not interrupt a job or mask its error.
        with suppress(Exception):
            _LOGGER.log(
                logging.INFO if progress_line else logging.DEBUG,
                progress_line or message,
                extra={"fedstatru": record},
            )
        if self.api:
            return
        line = message + "\n"
        if self.path is None:
            self.pending.append(line)
        else:
            with self.path.open("a", encoding="utf-8") as log:
                log.write(line)
        if event == "update_date_changed" and progress_line:
            # UserWarning already reaches stderr by default, even for quiet fetches.
            with suppress(Exception):
                warnings.warn(progress_line, UserWarning, stacklevel=4)
        elif self.progress and progress_line:
            # A broken pipe, closed stream or encoding error cannot invalidate saved work.
            with suppress(OSError, ValueError):
                print(
                    _style_stderr(progress_line, event),
                    file=sys.stderr,
                    flush=True,
                )
        if event in ("saved", "split"):
            self.part = None


@contextmanager
def operation_events(api: str, code: str = "") -> Iterator[Events]:
    """One sanitized logging context for a network call without a job folder."""
    report = Events(False, code, api=api)
    report.stage = api
    report("start")
    try:
        yield report
    except Exception as exc:
        details = {}
        if isinstance(exc, FedstatError):
            details = {
                "retryable": exc.retryable,
                "retry_after": exc.retry_after,
                "reason": getattr(exc, "reason", None),
                "http_status": getattr(exc, "http_status", None),
            }
        report("failed", stage=api, error=type(exc).__name__, **details)
        raise
    else:
        report("success")
