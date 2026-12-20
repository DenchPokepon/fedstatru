"""Synchronous retrieval of a complete, validated selection."""

import math
import os
import sys
import time
import warnings
from collections.abc import Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Literal
from uuid import uuid4

import polars as pl

from . import _http
from ._checkpoint import (
    Checkpoint,
    Events,
    _file_identity,
    _quantity,
    _replace_atomic,
    locked,
)
from ._export import (
    AmbiguousResponse,
    ExportFailure,
    RefreshRequired,
    SmallerExport,
    bind,
    export,
)
from ._partition import (
    DEFAULT_MAX_PARTS,
    DEFAULT_PART_SIZE,
    MAX_FETCH_PARTS,
    check_part_size,
    check_size,
    combinations,
    format_wait,
    minimum_wait,
    plan,
    split,
    suggested_part_size,
    typical_wait,
    verify_split,
)
from ._recovery import DEFAULT_RECOVERY_PAUSES, _Recovery, _retry, checked_pauses
from ._validation import SchemaMismatch, _combine, _empty_result, _PartSchema, _validate
from .errors import (
    CheckpointError,
    FedstatError,
    InvalidSelection,
    MetadataChanged,
    MetadataError,
    ServiceError,
    TimeLimitExceeded,
)
from .indicator import Indicator, _get_page, _indicator_id
from .sdmx import (
    SDMXError,
    TruncatedExport,
    _numeric_expr,
    _numeric_values,
    _result_columns,
)
from .selection import Filters, Selection, prepare_filters, resolve


def fetch(
    indicator_id: int | str | Selection,
    filters: Filters | None = None,
    *,
    values: Literal["numeric", "raw"] = "numeric",
    part_size: int = DEFAULT_PART_SIZE,
    preview_first: bool = False,
    time_limit: float = 3600,
    max_attempts: int = 2,
    progress: bool = False,
    http: _http.HttpOptions | None = None,
) -> pl.DataFrame:
    """Retrieve a fresh Fedstat selection into an in-memory Polars DataFrame.

    Large requests are split into parts of up to ``part_size`` combinations,
    with 30-60 s pauses between exports. Temporary files are removed on
    success; if interrupted or failed, the next call starts over (check
    ``exc.__notes__`` for the retained temporary diagnostic log). For larger,
    resumable or scheduled work, use :func:`download`.

    After the first successful part, a change or loss of the known baseline
    date on a later page read raises :exc:`MetadataChanged`. A single successful
    export has no final page read. No date check guarantees a snapshot.

    Parameters
    ----------
    indicator_id
        Numeric indicator code (e.g. ``31074``) or a saved
        :class:`Selection` (omit ``filters``).
    filters
        Russian filter names mapped to a label, list/tuple of labels, ``"*"``,
        or ``{value_id: label}`` for disambiguating repeated labels. ``"Год"``
        also accepts integers.
    values
        ``"numeric"`` (default) converts ``ObsValue`` to ``Float64`` (blanks
        become null; text notes raise :exc:`SDMXError`). ``"raw"`` preserves
        Fedstat's exact strings, including decimal commas and note markers.
    part_size
        Combinations per export (default 50,000; max 100,000; warns above
        50,000). Lower to 20,000 or 10,000 if exports repeatedly fail.
    preview_first
        Send the website's Apply preview before each export (adds one paced
        POST per attempt).
    time_limit
        Total invocation budget in seconds (default 3,600). Multipart calls
        check before the first POST that typical pacing fits the remaining
        budget.
    max_attempts
        Short retry attempts per operation (default 2).
    progress
        Quiet by default. Set True for progress output on stderr. Python's
        ``fedstatru`` logger receives events independently.
    http
        Optional :class:`HttpOptions` for timeouts, proxies or TLS settings.

    Raises
    ------
    InvalidSelection
        Invalid filters, more than 20 parts (including adaptive splits), or
        insufficient ``time_limit`` for expected multipart pacing.
    ServiceError, TimeLimitExceeded, MetadataChanged, MetadataError, SDMXError
        Inspect ``exc.retryable`` and ``exc.retry_after`` before retrying.

    Examples
    --------
    >>> filters = {
    ...     "Год": 2024,
    ...     "Период": ["январь", "февраль"],
    ...     "Классификатор объектов административно-территориального деления (ОКАТО)":
    ...         "Приморский край",
    ...     "Виды показателя": "К предыдущему месяцу",
    ...     "Виды товаров и услуг": "Все товары и услуги",
    ... }
    >>> data = fedstatru.fetch(31074, filters)  # doctest: +SKIP
    """
    if values not in ("numeric", "raw"):
        raise ValueError("Expected values='numeric' or 'raw'.")
    temporary = TemporaryDirectory(prefix="fedstat-")
    directory = Path(temporary.name)
    failure = None
    try:
        return _run(
            indicator_id,
            filters,
            directory,
            values=values,
            preview_first=preview_first,
            http=http,
            time_limit=time_limit,
            max_attempts=max_attempts,
            part_size=part_size,
            progress=progress,
        )
    except (Exception, KeyboardInterrupt) as exc:
        failure = exc
        _note_log(exc, directory / "events.jsonl", progress, temporary=True)
        raise
    finally:
        try:
            _cleanup_fetch(temporary)
        except OSError:
            if (finalizer := getattr(temporary, "_finalizer", None)) is not None:
                finalizer.detach()
            message = f"Could not remove temporary directory {directory}."
            if failure is None:
                with suppress(Exception):
                    warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                failure.add_note(message)


def _cleanup_fetch(temporary: TemporaryDirectory) -> None:
    try:
        temporary.cleanup()
    except OSError as exc:
        # Windows can report a nonempty directory just after deleting its files.
        # Retry only the final rmdir, never the export or recursive deletion.
        if getattr(exc, "winerror", None) != 145 or exc.filename != temporary.name:
            raise
        time.sleep(0.05)
        Path(temporary.name).rmdir()


def _note_log(exc, path, progress, *, temporary=False):
    """Report only a usable log. Diagnostic I/O must not replace the failure."""
    with suppress(Exception):
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            return
        if temporary:
            folder = Path(mkdtemp(prefix="fedstat-log-"))
            try:
                path = path.replace(folder / path.name)
            except OSError:
                folder.rmdir()
                return
        note = f"Inspect {path} before attaching it to an issue."
        if temporary:
            note += " A new fetch() starts from scratch."
        exc.add_note(note)
        if progress:
            print(note, file=sys.stderr)


def _lazy_frame(
    job: Checkpoint, rows: int, values: Literal["numeric", "raw"]
) -> pl.LazyFrame:
    if not rows:
        empty = _empty_result()
        return (empty if values == "raw" else _numeric_values(empty)).lazy()
    scans = [
        pl.scan_parquet(
            job.directory / job.parts[key]["file"],
            glob=False,
            hive_partitioning=False,
        )
        for key, _ in job.leaves()
        if job.parts[key]["rows"]
    ]
    columns = _result_columns(list(scans[0].collect_schema()))
    query = pl.concat([scan.select(columns) for scan in scans])
    return query if values == "raw" else query.with_columns(_numeric_expr())


@dataclass(frozen=True)
class Download:
    """Handle to a verified, completed download directory.

    Attributes
    ----------
    directory
        Resolved path to the job folder.
    indicator_id
        Numeric indicator code string.
    reused
        True when reopened offline without new exports.
    updated
        Fedstat update date at the start of the job, or ``None``. A later
        date change can mean that parts come from different revisions.
    update_date_changed
        True if the initial date later changed or disappeared, False if it
        stayed the same on every check. None for an unknown initial date or
        a legacy job without tracking. A stable date cannot prove a snapshot.
    parts
        Number of verified saved part files.
    rows
        Total verified observation count across all parts.
    selection
        Frozen :class:`Selection` used for this job.
    """

    directory: Path
    indicator_id: str
    _job_id: str = field(repr=False)
    reused: bool
    updated: date | None
    parts: int
    rows: int
    selection: Selection = field(repr=False, compare=False)
    update_date_changed: bool | None = None

    @classmethod
    def _finished(
        cls, job: Checkpoint, code: str, rows: int, *, reused: bool = False
    ) -> "Download":
        parts = sum(p["status"] == "complete" for p in job.parts.values())
        return cls(
            directory=job.directory,
            indicator_id=code,
            _job_id=job.data["job_id"],
            reused=reused,
            updated=job.updated,
            update_date_changed=job.data.get("update_date_changed"),
            parts=parts,
            rows=rows,
            selection=job.root,
        )

    @classmethod
    def open(cls, directory: str | Path) -> "Download":
        """Open and verify an already-completed download directory offline.

        Never contacts Fedstat and preserves data files, ``manifest.json``,
        and ``events.jsonl``. Acquires ``.fedstat.lock`` for write/lock access
        (creating the lock file if missing). Raises :exc:`CheckpointError` if
        the directory is incomplete, damaged, busy or cleaned, or
        :exc:`MetadataChanged` if marked stale.
        """
        if directory is None or not str(directory).strip():
            raise ValueError("Pass a nonempty download directory.")
        raw = Path(directory).absolute()
        path = raw.parent.resolve() / raw.name
        with locked(path, require_existing=True):
            job = Checkpoint.open(path)
            if job.data["status"] != "complete":
                raise CheckpointError(
                    f"Download incomplete in {path}.\n"
                    f"  Next: resume download() with the same request and directory.",
                    reason="mismatch",
                )
            rows = _validate(job)
            return cls._finished(job, job.root.indicator_id, rows, reused=True)

    def __repr__(self) -> str:
        path = Path(self.directory)
        with suppress(OSError, ValueError):
            path = path.relative_to(Path.cwd())
        status = "complete (reused)" if self.reused else "complete"
        status += f" · {_quantity(self.parts, 'part')} · {_quantity(self.rows, 'row')}"
        summary = f"Fedstat {self.indicator_id}: {status} · {path.as_posix()}"
        return r"\n".join(summary.splitlines())

    def collect(self, *, values: Literal["numeric", "raw"] = "numeric") -> pl.DataFrame:
        """Verify saved parts and load the complete table into memory offline."""
        if values not in ("numeric", "raw"):
            raise ValueError("Expected values='numeric' or 'raw'.")
        with locked(self.directory):
            raw = _combine(_open_download(self.directory, self))
            return raw if values == "raw" else _numeric_values(raw)

    def scan(self, *, values: Literal["numeric", "raw"] = "numeric") -> pl.LazyFrame:
        """Verify saved parts and return a lazy Polars query offline.

        Numeric mode checks all nonblank ``ObsValue`` entries before
        returning. The directory lock is released before the query executes;
        keep saved part files unchanged until every lazy read finishes.
        """
        if values not in ("numeric", "raw"):
            raise ValueError("Expected values='numeric' or 'raw'.")
        with locked(self.directory):
            job = _open_download(self.directory, self)
            rows = _validate(job, numeric=values == "numeric")
            return _lazy_frame(job, rows, values)

    def write_parquet(
        self,
        path: str | Path,
        *,
        values: Literal["numeric", "raw"] = "numeric",
    ) -> Path:
        """Verify saved parts and stream them atomically to a Parquet file offline.

        Holds the job directory lock across validation and streaming write
        into a sibling temporary file, then atomically replaces ``path``
        (leaving any prior file untouched on failure). Rejects destinations
        that resolve to ``manifest.json``, ``events.jsonl``, ``.fedstat.lock``,
        or any checkpoint-owned part file with :exc:`CheckpointError`
        (``reason="mismatch"``); ordinary output paths inside the download
        directory are allowed. Returns ``Path(path)``.
        """
        if values not in ("numeric", "raw"):
            raise ValueError("Expected values='numeric' or 'raw'.")
        if path is None or (isinstance(path, str) and not path.strip()):
            raise ValueError("Pass a nonempty destination path.")
        target = Path(path)
        if not str(target).strip():
            raise ValueError("Pass a nonempty destination path.")
        if target.is_dir():
            raise IsADirectoryError(target)
        dest_error: OSError | None = None
        with locked(self.directory, require_existing=True):
            job = _open_download(self.directory, self)
            _reject_checkpoint_target(job, target)
            rows = _validate(job, numeric=values == "numeric")
            query = _lazy_frame(job, rows, values)
            staging: Path | None = None
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                staging = target.parent / f".fedstat-staging-{uuid4().hex}.partial"
                # Close the unique sibling file before Polars opens it on Windows.
                with staging.open("xb"):
                    pass
                query.sink_parquet(staging)
                _replace_atomic(staging, target)
            except OSError as exc:
                dest_error = exc
            finally:
                if staging is not None:
                    with suppress(OSError):
                        staging.unlink(missing_ok=True)
        if dest_error is not None:
            raise dest_error
        return target


def _reject_checkpoint_target(job: Checkpoint, target: Path) -> None:
    protected = [
        job.directory / "manifest.json",
        job.directory / "events.jsonl",
        job.directory / ".fedstat.lock",
        *(
            job.directory / entry["file"]
            for entry in job.parts.values()
            if "file" in entry
        ),
    ]
    resolved_target = os.path.normcase(os.path.realpath(target))
    target_exists = False
    with suppress(OSError):
        target_exists = target.exists()
    for item in protected:
        if resolved_target == os.path.normcase(os.path.realpath(item)):
            raise CheckpointError(
                f"Cannot overwrite checkpoint file {item.name} in {job.directory}.\n"
                "  Next: choose a different output path (e.g. result.parquet).",
                reason="mismatch",
            )
        if target_exists:
            with suppress(OSError):
                if os.path.samefile(target, item):
                    raise CheckpointError(
                        f"Cannot overwrite checkpoint file {item.name} in {job.directory}.\n"
                        "  Next: choose a different output path (e.g. result.parquet).",
                        reason="mismatch",
                    )


def _open_download(
    directory: Path, handle: Download | None, *, for_cleanup=False
) -> Checkpoint:
    job = Checkpoint.open(directory, for_cleanup=for_cleanup)
    if job.data["status"] not in ("complete", "cleaning", "cleaned") or (
        handle is not None
        and (
            job.data["job_id"] != handle._job_id
            or job.root.indicator_id != handle.indicator_id
        )
    ):
        raise CheckpointError(
            f"Job replaced or incomplete in {directory}.", reason="mismatch"
        )
    return job


def cleanup(target: Download | str | Path) -> None:
    """Permanently delete the verified part files of a finished download.

    Verify your saved output and finish all ``scan()`` queries and downstream
    retries first. Accepts a :class:`Download` handle or folder path. Keeps
    the directory, manifest, ``events.jsonl`` and unrelated files. Repeat if
    interrupted. A cleaned job cannot resume.
    """
    if isinstance(target, str) and not target.strip():
        raise ValueError("Pass a Download or a nonempty download directory.")
    if isinstance(target, Download):
        handle, directory = target, target.directory
    else:
        handle, directory = None, Path(target)
    with locked(directory, require_existing=True):
        job = _open_download(directory, handle, for_cleanup=True)
        if job.data["status"] == "cleaned":
            return
        targets = job.cleanup_targets()
        _validate(job, only=targets)
        if job.data["status"] == "complete":
            job.data["status"] = "cleaning"
            job.commit()
        for path, identity in targets.values():
            if _file_identity(path) != identity:
                raise CheckpointError(
                    f"Part changed during cleanup at {path}.", reason="damaged"
                )
            path.unlink()
        job.data["status"] = "cleaned"
        job.commit()


def download(
    indicator_id: int | str | Selection,
    filters: Filters | None = None,
    *,
    directory: str | Path,
    part_size: int = DEFAULT_PART_SIZE,
    max_parts: int = DEFAULT_MAX_PARTS,
    preview_first: bool = False,
    time_limit: float = 3600,
    max_attempts: int = 2,
    recovery_pauses: Sequence[float] = DEFAULT_RECOVERY_PAUSES,
    progress: bool = True,
    http: _http.HttpOptions | None = None,
) -> Download:
    """Download a selection into a local directory with verification and resume.

    Repeat the same call and ``directory`` to resume an incomplete job or
    reopen a completed one offline (``job.reused=True``). Choose a new
    directory for fresh data. A saved Selection and a dictionary are distinct
    requests. A change or loss of the original page date warns and sets
    ``update_date_changed``. Review this flag before publishing.

    Parameters
    ----------
    indicator_id, filters
        As in :func:`fetch`.
    directory
        Required job folder (must be a real directory; linked parents are
        allowed).
    part_size
        Combinations per export (default 50,000; max 100,000; warns above
        50,000). Lowering on resume subdivides only remaining pending parts.
    max_parts
        Maximum total parts including saved parts, empty parts and adaptive
        splits (default 200). Review :meth:`Indicator.plan` before raising.
    preview_first, time_limit, max_attempts, http
        As in :func:`fetch`.
    recovery_pauses
        Wait sequence in seconds after short retries exhaust (default
        ``(60, 120, 240)``). Must be finite, nondecreasing and ``>= 60`` each.
        Pass ``()`` to delegate outage waits to an external scheduler. Resets
        on any successful export.
    progress
        Prints progress to stderr by default. Set False for quiet or
        logged runs.

    Returns
    -------
    Download
        Verified job handle with ``collect()``, ``scan()``,
        ``write_parquet()``, ``parts``, ``rows``, ``reused``, ``updated`` and ``update_date_changed``.

    Raises
    ------
    CheckpointError
        Folder is busy (``reason="busy"``, retryable), damaged, cleaned or
        belongs to a different request.
    InvalidSelection, ServiceError, TimeLimitExceeded, MetadataChanged, MetadataError, SDMXError
        As in :func:`fetch`.

    Examples
    --------
    >>> job = fedstatru.download(31074, filters, directory="data/cpi-study")  # doctest: +SKIP
    >>> job.write_parquet("cpi-study.parquet")  # doctest: +SKIP
    """
    if directory is None or not str(directory).strip():
        raise ValueError("Pass a nonempty directory for the download.")
    if type(max_parts) is not int or max_parts < 1:
        raise ValueError("max_parts must be a positive integer")
    schedule = checked_pauses(recovery_pauses)
    return _run(
        indicator_id,
        filters,
        Path(directory).absolute(),
        values=None,
        preview_first=preview_first,
        http=http,
        time_limit=time_limit,
        max_attempts=max_attempts,
        part_size=part_size,
        max_parts=max_parts,
        recovery_pauses=schedule,
        progress=progress,
    )


def _prepare(indicator_id, filters, preview_first, time_limit, max_attempts):
    """Validate shared request options before opening a session."""
    if not isinstance(preview_first, bool):
        raise TypeError("preview_first must be a bool")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    if (
        type(time_limit) not in (float, int)
        or not math.isfinite(time_limit)
        or time_limit <= 0
    ):
        raise ValueError("time_limit must be a positive number of seconds")
    if isinstance(indicator_id, Indicator):
        raise TypeError(
            "Pass indicator.id with filters, or indicator.select(filters) for a frozen Selection."
        )
    deadline = time.monotonic() + time_limit
    saved = indicator_id if isinstance(indicator_id, Selection) else None
    if saved is not None and filters is not None:
        raise InvalidSelection("Pass a Selection without additional filters.")
    code = _indicator_id(saved.indicator_id if saved else indicator_id)
    filters = {} if filters is None else prepare_filters(filters)
    return code, saved, filters, deadline


def _warn_updated(
    job: Checkpoint,
    current: date | None,
    report: Events,
    warned: set[date | None],
) -> None:
    initial = job.updated
    if initial is None or current == initial or current in warned:
        return
    # Persist before a warning filter or interruption can end this invocation.
    if job.data.get("update_date_changed") is not True:
        job.data["update_date_changed"] = True
        job.commit()
    warned.add(current)
    old_date = initial.isoformat()
    new_date = current.isoformat() if current is not None else None
    report("update_date_changed", old_updated=old_date, new_updated=new_date)


def _renew(get_page, root):
    page, token = get_page()
    bind(root, page, frozen=True)
    if token is None:
        raise RefreshRequired("Missing download token on indicator page.")
    return page, token


def _initial_parts(root, part_size, preview_first, persistent, max_parts):
    estimate = plan(root, part_size, preview_first)
    limit = max_parts if persistent else MAX_FETCH_PARTS
    if estimate.initial_parts <= limit:
        return estimate.initial_parts
    if persistent:
        reason = f"download() would exceed max_parts={limit}."
        advice = (
            f"After reviewing the full plan, use at least max_parts={estimate.initial_parts}. "
            "Allow headroom for later splits."
        )
    else:
        reason = f"fetch() allows up to {limit} parts including later splits."
        advice = (
            f"For resumable jobs, download() defaults to max_parts={DEFAULT_MAX_PARTS}."
        )
    raise InvalidSelection(
        f"{estimate._summary()}, at least {format_wait(estimate.min_wait_seconds)} "
        f"(typically ~{format_wait(estimate.typical_wait_seconds)}) of pacing. "
        f"{reason} Narrow the selection, for example by year or region. {advice}"
    )


def _check_fetch_budget(parts, preview_first, deadline):
    if parts == 1:
        return
    # Typical waits from discovery to first POST, between POSTs and to final GET.
    expected = typical_wait(parts, preview_first, final_check=True)
    remaining = _http.remaining(deadline)
    if expected >= remaining:
        raise InvalidSelection(
            f"fetch() needs about {expected} s ({format_wait(expected)}) of typical pacing "
            f"for {parts} parts, with {remaining:.1f} s remaining before server time and retries.\n"
            '  Next: narrow the selection, raise time_limit, or use fedstatru.download(..., directory="data/my-job").'
        )


def _check_projection(
    root, total, completed, max_parts, preview_first, *, part=None, retry_after=None
):
    if total <= max_parts:
        return
    wait = minimum_wait(total - completed, preview_first, final_check=True)
    reason = f"Splitting part {part}" if part else "Resuming"
    raise InvalidSelection(
        f"{reason} would exceed download(max_parts={max_parts}): "
        f"{combinations(root):,} combinations, {total:,} projected parts "
        f"({completed:,} saved), at least {format_wait(wait)} of remaining pacing.\n"
        "  Next: narrow the selection in a new directory, or resume the same request "
        f"in the same directory with max_parts={total} or higher (allow headroom for later splits).",
        retry_after=retry_after,
    )


def _open_target(stack, directory, request, existing):
    """Recheck the directory under the writer lock before attaching the log."""
    stack.enter_context(locked(directory, require_existing=existing))
    return Checkpoint.open(directory, request)


def _resume_plan(job, part_size, preview_first, max_parts, report, schema):
    """Verify saved leaves and count remaining requests before resuming."""
    completed = pending = 0
    for key, part in job.leaves():
        if job.parts[key]["status"] == "complete":
            schema.check(key, job.read_part(key, part, progress=report))
            completed += 1
        else:
            pending += plan(part, part_size, preview_first).initial_parts
    projected = completed + pending
    _check_projection(job.root, projected, completed, max_parts, preview_first)
    return projected


def _run(
    indicator_id,
    filters,
    directory,
    *,
    values,
    preview_first,
    http,
    time_limit,
    max_attempts,
    part_size,
    progress,
    max_parts=DEFAULT_MAX_PARTS,
    recovery_pauses=(),
):
    persistent = values is None
    if not isinstance(progress, bool):
        raise TypeError("progress must be a bool")
    check_part_size(part_size)
    code, saved, filters, deadline = _prepare(
        indicator_id, filters, preview_first, time_limit, max_attempts
    )

    # Follow redirected parents, but leave the job folder itself for locked() to check.
    directory = directory.parent.resolve() / directory.name
    request = (
        {"selection": saved._to_dict()}
        if saved
        else {"indicator_id": code, "filters": filters}
    )
    with ExitStack() as stack:
        # Validate a new job's HTTP configuration before creating files. Defer
        # client creation for existing manifests so completed jobs stay offline.
        existing = (directory / "manifest.json").is_file()
        if not existing:
            session = stack.enter_context(_http.client(http))
        job = None
        report = Events(progress, code)
        recovery = _Recovery(recovery_pauses)
        schema = _PartSchema()

        fetch_date: date | None = None

        def get_page():
            nonlocal fetch_date
            current, token = _get_page(
                session, code, deadline=deadline, progress=report
            )
            if job is not None and persistent:
                _warn_updated(job, current.updated, report, warned_dates)
            elif fetch_date is not None and current.updated != fetch_date:
                raise MetadataChanged(
                    f"Fedstat update date changed or disappeared after a successful "
                    f"part ({fetch_date} to {current.updated}). Retry fetch() from scratch."
                )
            return current, token

        def retry(operation, *, can_split=False):
            return _retry(
                operation,
                max_attempts,
                deadline,
                report,
                recovery=recovery,
                can_split=can_split,
            )

        def discover():
            report.phase("metadata")
            if getattr(session, "timeout", None) is not None:
                report(
                    "http_settings",
                    timeout=session.timeout.as_dict(),
                    proxy_configured=bool(http and http.proxy is not None),
                )
            return retry(get_page)

        try:
            report(
                "start",
                persistent=persistent,
                time_limit=time_limit,
                max_attempts=max_attempts,
                part_size=part_size,
                max_parts=max_parts if persistent else MAX_FETCH_PARTS,
                preview_first=preview_first,
                recovery_pauses=list(recovery_pauses),
            )
            report.phase("resume")
            job = _open_target(stack, directory, request, existing)
            report.attach(directory)
            if job is None and saved is not None:
                # Binding still rechecks the live IDs and remaining budget below.
                initial = _initial_parts(
                    saved, part_size, preview_first, persistent, max_parts
                )
                if not persistent:
                    _check_fetch_budget(initial, preview_first, deadline)
            if job:
                report.job_id = job.data["job_id"]
                report("verify")
                if job.data["status"] == "complete":
                    rows = _validate(job, progress=report)
                    report("reused", rows=rows, offline=True)
                    return Download._finished(job, code, rows, reused=True)
                if job.updated is None:
                    report("update_date_unavailable")
                part_size = min(part_size, job.data["part_size"])
                projected = _resume_plan(
                    job, part_size, preview_first, max_parts, report, schema
                )
            if existing:
                session = stack.enter_context(_http.client(http))
            warned_dates: set[date | None] = set()
            page, token = discover()
            report.phase("selection")
            if job is None:
                root = (
                    bind(saved, page, frozen=False)
                    if saved
                    else resolve(code, page._fields, filters, page._page_order)
                )
                projected = _initial_parts(
                    root, part_size, preview_first, persistent, max_parts
                )
                if not persistent:
                    _check_fetch_budget(projected, preview_first, deadline)
                job = Checkpoint.start(
                    directory, request, root, page.updated, part_size
                )
                report.job_id = job.data["job_id"]
                if job.updated is None:
                    report("update_date_unavailable")
            else:
                bind(job.root, page, frozen=True)
                if part_size < job.data["part_size"]:
                    job.data["part_size"] = part_size
                    job.commit()
                report("resume")
            root = job.root
            token_reused = False
            always_refresh = False

            def read_part(part):
                nonlocal page, token, token_reused, always_refresh, fetch_date
                if token is None:
                    report("refresh")
                    # Revalidate the entire job, even IDs from already completed parts.
                    page, token = _renew(get_page, root)
                    token_reused = False
                current = bind(part, page, frozen=True)
                # A failed POST may have consumed the token before any bytes arrived.
                active, token = token, None
                was_reused = token_reused
                try:
                    frame = export(
                        session,
                        current,
                        page,
                        active,
                        preview_first=preview_first,
                        deadline=deadline,
                        progress=report,
                    )
                except RefreshRequired as exc:
                    if was_reused and not isinstance(exc, AmbiguousResponse):
                        always_refresh = True
                    raise
                if not always_refresh:
                    token = active
                    token_reused = True
                # Failed attempts and pending splits never establish a baseline.
                # Empty exports count. An unknown first date stays unknown.
                if (
                    not persistent
                    and job.updated is not None
                    and not any(p["status"] == "complete" for p in job.parts.values())
                ):
                    fetch_date = page.updated
                recovery.reset()
                return frame

            report.phase("export")
            _read_parts(
                root,
                part_size,
                lambda part: retry(
                    lambda: read_part(part), can_split=combinations(part) > 1
                ),
                preview_first=preview_first,
                progress=report,
                checkpoint=job,
                schema=schema,
                persistent=persistent,
                projected=projected,
                max_parts=max_parts,
            )
            if persistent or len(job.parts) > 1:
                report.phase("final metadata")
                report("check_metadata")
                final, _ = retry(get_page)
                bind(root, final, frozen=True)

            report.phase("collection")
            # The last required response arrived in time. Finish local work.
            report("validate")
            if persistent:
                rows = _validate(job)
                job.data["status"] = "complete"
                job.commit()
                report("complete", rows=rows)
                return Download._finished(job, code, rows)
            raw = _combine(job)
            result = raw if values == "raw" else _numeric_values(raw)
            report("complete", rows=result.height)
            return result
        except KeyboardInterrupt as exc:
            _report_interrupt(exc, report, job, persistent)
            raise
        except Exception as exc:
            failure = _report_failure(exc, report, job, persistent, code, http)
            if failure is exc:
                raise
            raise failure from exc


def _report_interrupt(exc, report, job, persistent):
    with suppress(OSError, CheckpointError):
        # A signal may arrive on either side of the atomic manifest replace.
        saved = Checkpoint.open(job.directory) if job else None
        entries = saved.parts.values() if saved else ()
        rows = [p["rows"] for p in entries if p["status"] == "complete"]
        report(
            "interrupted",
            stage=report.stage,
            persistent=persistent,
            saved_parts=len(rows),
            saved_rows=sum(rows),
        )
        if persistent:
            _note_log(exc, report.failure_log(), report.progress)
            if job:
                exc.add_note(f"Resume with directory={str(job.directory)!r}.")


def _format_failure_message(
    code: str,
    stage: str,
    exc: FedstatError,
    job: Checkpoint | None,
    persistent: bool,
    saved_parts: int,
    saved_rows: int,
    marked_stale: bool | None,
    context: dict,
) -> str:
    message = str(exc).removeprefix(f"Indicator {code}, metadata: ")
    headline = f"Indicator {code}, {stage}: {message}"
    lines = [headline]
    if persistent and job:
        saved_summary = (
            f"{_quantity(saved_parts, 'part')} ({_quantity(saved_rows, 'row')})"
        )
        if marked_stale is not None:
            lines.append(
                f"  Saved: {saved_summary} remain in {job.directory} for inspection; folder marked stale."
                if marked_stale
                else f"  Saved: {saved_summary} remain in {job.directory} (could not mark folder stale)."
            )
        else:
            lines.append(f"  Saved: {saved_summary} kept in {job.directory}.")
    if isinstance(exc, SchemaMismatch):
        if persistent:
            lines.append("  Use a new directory if you change the selection.")
        if marked_stale is False:
            lines.append("  Do not resume this directory.")
    elif marked_stale is True:
        lines.append("  Next: start a fresh download() in a new directory.")
    elif marked_stale is False:
        lines.append(
            "  Next: could not mark the job stale; abandon this directory and start in a new one."
        )
    elif persistent and job:
        if isinstance(exc, ServiceError) and not exc.retryable:
            cooldown = (
                f" and wait at least {math.ceil(exc.retry_after)} s before any manual retry"
                if exc.retry_after is not None
                else ""
            )
            lines.append(
                f"  Next: stop automatic retries, check access to www.fedstat.ru{cooldown}."
            )
        elif isinstance(exc, (ServiceError, TimeLimitExceeded, MetadataError)):
            lines.append(f"  Next: resume with the same request in {job.directory}.")
    info = context.copy()
    if exc.retry_after is not None:
        info["retry_after"] = exc.retry_after
    if info:
        rendered = " ".join(f"{key}={value}" for key, value in info.items())
        lines.append(f"  Details: {rendered}")
    return "\n".join(lines)


def _report_failure(exc, report, job, persistent, code, http):
    """Record the failure and return the exception to propagate to the caller."""
    stage = report.stage
    marked_stale: bool | None = None
    stale_error = None
    if (
        persistent
        and job
        and (
            isinstance(exc, (MetadataChanged, SchemaMismatch))
            or (stage == "collection" and isinstance(exc, SDMXError))
        )
    ):
        job.data["status"] = "stale"
        try:
            job.commit()
            marked_stale = True
        except (OSError, CheckpointError) as write_error:
            stale_error = write_error
            marked_stale = False
    details = {}
    context = {}
    if isinstance(exc, (ServiceError, TimeLimitExceeded)) and report.failure:
        context = report.failure.copy()
        context.setdefault("operation", stage)
        if http and http.proxy is not None:
            context["proxy_configured"] = True
        details.update(context)
    if isinstance(exc, (CheckpointError, ServiceError)):
        details["reason"] = exc.reason
    saved_parts = saved_rows = 0
    if job:
        rows = [p["rows"] for p in job.parts.values() if p["status"] == "complete"]
        saved_parts, saved_rows = len(rows), sum(rows)
        details.update(saved_parts=saved_parts, saved_rows=saved_rows)
    if isinstance(exc, MetadataError) and not isinstance(exc, MetadataChanged):
        details["parser"] = "indicator"
    elif isinstance(exc, SchemaMismatch):
        details["parser"] = "values_or_schema"
    elif isinstance(exc, SDMXError):
        details["parser"] = "sdmx" if stage == "export" else "values_or_schema"
    failure = exc
    if isinstance(exc, FedstatError):
        details.update(retryable=exc.retryable, retry_after=exc.retry_after)
        message = _format_failure_message(
            code,
            stage,
            exc,
            job,
            persistent,
            saved_parts,
            saved_rows,
            marked_stale,
            context,
        )
        failure = exc._with_message(message)
        if stale_error is not None:
            failure.add_note(f"Checkpoint write failed: {stale_error!r}")
            details["cause"] = type(stale_error).__name__
    with suppress(OSError, CheckpointError):
        report("failed", stage=stage, error=type(exc).__name__, **details)
        if persistent:
            _note_log(failure, report.failure_log(), report.progress)
    return failure


def _read_parts(
    root: Selection,
    part_size: int,
    read_part,
    *,
    preview_first: bool = False,
    progress: Events | None = None,
    checkpoint: Checkpoint | None = None,
    schema: _PartSchema | None = None,
    persistent: bool = False,
    projected: int | None = None,
    max_parts: int = DEFAULT_MAX_PARTS,
) -> list[pl.DataFrame]:
    """Keep successful leaves private until the entire partition is complete."""
    if schema is None:
        schema = _PartSchema()
    if projected is None:
        projected = _initial_parts(
            root, part_size, preview_first, persistent, max_parts
        )
    frames = []
    pending = []
    failed_sizes: list[int] = []
    completed = covered = saved_rows = 0
    for path, part in checkpoint.leaves() if checkpoint else [("1", root)]:
        if checkpoint and checkpoint.parts[path]["status"] == "complete":
            completed += 1
            covered += combinations(part)
            saved_rows += checkpoint.parts[path]["rows"]
            if progress:
                progress("skip", part=path, rows=checkpoint.parts[path]["rows"])
        else:
            pending.append((path, part))
    if progress:
        remaining = projected - completed
        final_check = persistent or projected > 1
        wait = minimum_wait(remaining, preview_first, final_check=final_check)
        est = typical_wait(remaining, preview_first, final_check=final_check)
        progress(
            "plan",
            saved_rows=saved_rows,
            covered=covered,
            combinations=combinations(root),
            total_parts=projected,
            pending_parts=remaining,
            minimum_wait_seconds=wait,
            typical_wait_seconds=est,
            pacing=format_wait(wait),
            part_size=part_size,
        )
    pending.reverse()
    while pending:
        path, part = pending.pop()
        count = combinations(part)
        if count > part_size:
            children = split(part, part_size)
            cause = "part_size"
        else:
            check_size(part, part_size)
            if progress:
                progress(
                    "part",
                    part=path,
                    combinations=count,
                    number=completed + 1,
                    total_parts=projected,
                )
            try:
                frame = read_part(part)
            except (TruncatedExport, SmallerExport) as exc:
                cause = type(exc).__name__
                if isinstance(exc.__cause__, (ExportFailure, AmbiguousResponse)):
                    cause = type(exc.__cause__).__name__
                children = split(part)
                if not children:
                    raise exc._with_message(
                        f"Part {path} cannot split further. {exc}"
                    ) from exc
                # Planned splits are already counted. Only adaptive splits add leaves.
                projected += len(children) - 1
                cap = max_parts if persistent else MAX_FETCH_PARTS
                if projected > cap and isinstance(exc, SmallerExport) and exc.retryable:
                    action = (
                        "The parent remains pending. Retry later with the same "
                        "max_parts for a temporary outage, or raise max_parts "
                        "(or lower part_size with a higher max_parts) if the "
                        "export is too large."
                        if persistent
                        else 'Retrying starts fresh. For repeated failures use download(..., directory="data/my-job").'
                    )
                    raise exc._with_message(
                        f"Splitting part {path} after temporary export failures would "
                        f"require {projected} parts (limit {cap}). {action}",
                        ServiceError,
                    ) from exc
                if persistent:
                    _check_projection(
                        root,
                        projected,
                        completed,
                        max_parts,
                        preview_first,
                        part=path,
                        retry_after=exc.retry_after,
                    )
                elif projected > MAX_FETCH_PARTS:
                    raise InvalidSelection(
                        f"Splitting part {path} would require {projected} parts. "
                        f"fetch() allows at most {MAX_FETCH_PARTS} parts and cannot "
                        'reuse temporary parts. Use download(..., directory="data/my-job").',
                        retry_after=exc.retry_after,
                    )
            except FedstatError as exc:
                raise exc._with_message(f"Part {path}: {exc}") from exc
            else:
                schema.check(path, frame)
                completed += 1
                if checkpoint:
                    checkpoint.save_part(path, frame)
                    covered += count
                    if progress:
                        progress(
                            "saved",
                            part=path,
                            rows=frame.height,
                            number=completed,
                            total_parts=projected,
                            covered=covered,
                            combinations=combinations(root),
                        )
                else:
                    frames.append(frame)
                continue
        verify_split(part, children)
        limit = part_size if count > part_size else None
        if checkpoint:
            checkpoint.record_split(path, limit, len(children))
        if progress:
            progress(
                "split",
                part=path,
                children=len(children),
                total_parts=projected,
                reason="limit" if limit else "adaptive",
                cause=cause,
            )
            if limit is None and len(failed_sizes) < 2:
                failed_sizes.append(count)
                if len(failed_sizes) == 2:
                    progress(
                        "part_size_advice",
                        failed_sizes=failed_sizes,
                        suggested_part_size=suggested_part_size(*failed_sizes),
                        persistent=persistent,
                    )
        for i in range(len(children), 0, -1):
            pending.append((f"{path}.{i}", children[i - 1]))
    return frames
