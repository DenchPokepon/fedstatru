"""Bounded SDMX code samples and native Excel exports."""

import random
import struct
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path

import polars as pl

from . import _http
from ._checkpoint import _atomic, operation_events
from ._export import SmallerExport, bind, read_response, request_file
from ._partition import check_excel_limit, check_size, combinations
from ._recovery import _retry
from .errors import FedstatError, InvalidSelection, ServiceError
from .fetch import _prepare, _renew
from .indicator import Indicator, _get_page
from .selection import Filters, Selection

_SAMPLE_LIMIT = 5_000


def _samples(page: Indicator, attempts: int) -> Iterator[Selection]:
    # Use checked IDs directly, even when two choices share the same title.
    fields = []
    for field in page._fields:
        checked = tuple(v for v in field.values if (field.id, v[0]) in page._checked)
        fields.append(replace(field, values=checked or field.values[:1]))
    first = Selection(page.id, tuple(fields))
    while combinations(first) > _SAMPLE_LIMIT:
        index = max(range(len(fields)), key=lambda i: len(fields[i].values))
        field = fields[index]
        fields[index] = replace(
            field, values=field.values[: (len(field.values) + 1) // 2]
        )
        first = Selection(page.id, tuple(fields))
    yield first

    # R draws up to floor(5000 ** (1 / dimensions)) choices per dimension.
    dimensions = sum(len(f.values) > 1 for f in page._fields)
    size = int(_SAMPLE_LIMIT ** (1 / max(1, dimensions)) + 1e-9)
    seen = {first}
    for _ in range(attempts - 1):
        fields = []
        for field in page._fields:
            values = field.values
            if len(values) > size:
                indices = sorted(random.sample(range(len(values)), size))
                values = tuple(values[i] for i in indices)
            fields.append(replace(field, values=values))
        sample = Selection(page.id, tuple(fields))
        if sample not in seen:
            seen.add(sample)
            yield sample


def _single_export(
    indicator_id,
    filters,
    *,
    path: Path | None,
    allow_large_requests: bool,
    preview_first: bool,
    http: _http.HttpOptions | None,
    time_limit: float,
    max_attempts: int,
) -> Path | pl.DataFrame:
    excel = path is not None
    auto = not excel and filters is None and not isinstance(indicator_id, Selection)
    code, saved, filters, deadline = _prepare(
        indicator_id, filters, preview_first, time_limit, max_attempts
    )
    limit = check_excel_limit(allow_large_requests) if excel else _SAMPLE_LIMIT
    stage = "Excel" if excel else "codes"

    def check_sample(sample, *, warn=True):
        try:
            check_size(sample, limit, warn_above_default=warn)
        except InvalidSelection as exc:
            advice = (
                "Narrow filters or use download() for SDMX."
                if excel
                else "Choose a smaller sample."
            )
            raise InvalidSelection(f"{exc} {advice}") from exc

    try:
        with (
            operation_events("export_excel" if excel else "codes", code) as report,
            _http.client(http) as session,
        ):
            if saved is not None:
                check_sample(saved, warn=False)

            def get_page():
                return _get_page(session, code, deadline=deadline, progress=report)

            page, token = _retry(
                get_page, max_attempts, deadline, report, can_split=False
            )
            if auto:
                candidates = _samples(page, max_attempts)
            else:
                selected = (
                    bind(saved, page, frozen=False, excel=excel)
                    if saved
                    else page.select(filters)
                )
                candidates = iter([selected])

            remaining = max_attempts

            def attempt(sample):
                nonlocal page, token, remaining
                remaining -= 1
                if token is None:
                    page, token = _renew(get_page, sample)
                current = bind(
                    sample, page, frozen=True, excel=excel and saved is not None
                )
                active, token = token, None
                response = request_file(
                    session,
                    current,
                    page,
                    active,
                    excel=excel,
                    preview_first=preview_first,
                    deadline=deadline,
                    progress=report,
                )
                if response is None:
                    return None
                if excel:
                    return response.content
                return read_response(response, code, "dictionary")[0]

            for sample in candidates:
                check_sample(sample)
                content = _retry(
                    partial(attempt, sample),
                    remaining,
                    deadline,
                    report,
                    can_split=False,
                )
                if content is not None:
                    if path is None:
                        return content
                    _validate_xls(content)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with _atomic(path) as stream:
                        stream.write(content)
                    return path
                if not remaining:
                    break
            raise ServiceError(
                "No data for the selection. Pass filters with observations."
            )
    except SmallerExport as exc:
        raise exc._with_message(
            f"Indicator {code}, {stage}: narrow the filters and retry.", ServiceError
        ) from exc
    except FedstatError as exc:
        message = (
            str(exc)
            .removeprefix(f"Indicator {code}, metadata: ")
            .removeprefix(f"Indicator {code}: ")
        )
        raise exc._with_message(f"Indicator {code}, {stage}: {message}") from exc


def codes(
    indicator_id: int | str | Selection,
    filters: Filters | None = None,
    *,
    preview_first: bool = False,
    time_limit: float = 3600,
    max_attempts: int = 5,
    http: _http.HttpOptions | None = None,
) -> pl.DataFrame:
    """Return SDMX classification codes and labels for an indicator.

    Columns: ``column`` (SDMX data column name, e.g. ``"s_OKATO"``), ``title``
    (Russian classification name), ``code`` (string code in ``*_code`` columns,
    preserving leading zeros) and ``label`` (Russian value description).

    Fedstat includes code lists only with a data export, so this requests a
    small sample (up to 5,000 combinations): the website's default selection,
    then up to ``max_attempts - 1`` small random samples if empty. If all
    samples are empty, pass explicit ``filters`` known to contain
    observations.
    """
    result = _single_export(
        indicator_id,
        filters,
        path=None,
        allow_large_requests=False,
        preview_first=preview_first,
        http=http,
        time_limit=time_limit,
        max_attempts=max_attempts,
    )
    assert isinstance(result, pl.DataFrame)
    return result


def _validate_xls(data: bytes) -> None:
    """Check Fedstat's OLE/BIFF8 envelope without rewriting any workbook data."""
    invalid = ServiceError(
        "Expected a complete native Excel .xls workbook.", http_status=200
    )
    if len(data) < 512 or not data.startswith(bytes.fromhex("d0cf11e0a1b11ae1")):
        raise invalid
    version, endian, shift = struct.unpack_from("<HHH", data, 26)
    if endian != 0xFFFE or (version, shift) not in ((3, 9), (4, 12)):
        raise invalid
    size = 1 << shift
    count = len(data) // size - 1
    if len(data) % size or count < 1:
        raise invalid

    def sector(index):
        if index >= count:
            raise invalid
        return memoryview(data)[(index + 1) * size : (index + 2) * size]

    # The header lists the first 109 FAT sectors. Larger files use continuation blocks.
    nfat, directory = struct.unpack_from("<II", data, 44)
    width = size // 4
    if not 0 < nfat <= count or nfat * width < count:
        raise invalid
    fat = list(struct.unpack_from("<109I", data, 76))
    extra = struct.unpack_from("<I", data, 68)[0]
    while len(fat) < nfat:
        block = struct.unpack(f"<{width}I", sector(extra))
        fat.extend(block[:-1])
        extra = block[-1]

    entries = sector(directory).tobytes()
    name = "Workbook\0".encode("utf-16-le")
    for offset in range(0, size, 128):
        if entries[offset + 66] == 2 and entries.startswith(name, offset):
            start, length = struct.unpack_from("<IQ", entries, offset + 116)
            break
    else:
        raise invalid

    if not 4096 <= length <= len(data) - size:
        raise invalid
    # Walk the actual Workbook chain. A truncated file may still end on a sector boundary.
    chunks = []
    for _ in range((length + size - 1) // size):
        chunks.append(sector(start))
        table, index = divmod(start, width)
        start = struct.unpack_from("<I", sector(fat[table]), index * 4)[0]
    if start != 0xFFFFFFFE:
        raise invalid
    workbook = b"".join(chunks)[:length]
    # BIFF8 workbook globals and final EOF record.
    if not (
        workbook.startswith(b"\x09\x08\x10\x00\x00\x06\x05\x00")
        and workbook.endswith(b"\x0a\x00\x00\x00")
    ):
        raise invalid

    # BOUNDSHEET offsets are relative to the Workbook stream. Check every
    # declared worksheet so a valid passport cannot mask a damaged data sheet.
    sheet_offsets: set[int] = set()
    pos = 0
    while pos + 4 <= length:
        record, record_size = struct.unpack_from("<HH", workbook, pos)
        pos += 4
        if pos + record_size > length:
            raise invalid
        if record == 0x000A:  # end of workbook globals
            if record_size or not sheet_offsets or min(sheet_offsets) < pos:
                raise invalid
            return
        if record == 0x0085:  # BOUNDSHEET
            if record_size < 8:
                raise invalid
            offset = struct.unpack_from("<I", workbook, pos)[0]
            if offset in sheet_offsets or not workbook.startswith(
                b"\x09\x08\x10\x00\x00\x06\x10\x00", offset
            ):
                raise invalid
            sheet_offsets.add(offset)
        pos += record_size
    raise invalid


def export_excel(
    indicator_id: int | str | Selection,
    filters: Filters | None = None,
    *,
    path: str | Path,
    allow_large_requests: bool = False,
    preview_first: bool = False,
    time_limit: float = 3600,
    max_attempts: int = 2,
    http: _http.HttpOptions | None = None,
) -> Path:
    """Save one native Fedstat Excel (``.xls``) export to ``path``.

    With a saved Selection, each field's ``layout`` requests placement on
    rows (``lineObjectIds``), columns (``columnObjectIds``) or filters
    (``filterObjectIds``). Fedstat controls the final workbook layout.
    A filter dictionary uses the website layout.

    Excel exports cannot be split into parts: up to 100,000 combinations are
    allowed by default (warns above 50,000), or up to 250,000 with
    ``allow_large_requests=True``. Validates the OLE/BIFF8 workbook envelope
    and replaces ``path`` atomically.
    """
    check_excel_limit(allow_large_requests)
    if path is None or (isinstance(path, str) and not path.strip()):
        raise ValueError("Pass a nonempty destination path.")
    target = Path(path)
    if not str(target).strip():
        raise ValueError("Pass a nonempty destination path.")
    if target.is_dir():
        raise IsADirectoryError(target)
    result = _single_export(
        indicator_id,
        filters,
        path=target,
        allow_large_requests=allow_large_requests,
        preview_first=preview_first,
        http=http,
        time_limit=time_limit,
        max_attempts=max_attempts,
    )
    assert isinstance(result, Path)
    return result
