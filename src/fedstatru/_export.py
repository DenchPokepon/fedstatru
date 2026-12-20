"""Encoding and validation for one Fedstat SDMX export."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict
from urllib.parse import quote, urlencode

import polars as pl

from . import _http, sdmx
from .errors import InvalidSelection, MetadataChanged, ServiceError
from .selection import _LAYOUTS, Field, Selection, _normalize, _unique_keys

if TYPE_CHECKING:
    from .indicator import Indicator

_BASE = "https://www.fedstat.ru/indicator/"
_FORM = "application/x-www-form-urlencoded"


class RefreshRequired(ServiceError):
    """The export can be retried once after renewing the page token."""


class AmbiguousResponse(RefreshRequired):
    """An export or Apply rejection that may also indicate excessive size."""


class NonemptyRedirect(AmbiguousResponse):
    """An export redirected despite a preview confirming observations."""


class SmallerExport(ServiceError):
    """Only a data export with evidence of a size problem may be subdivided."""


class ExportFailure(_http.TemporaryFailure):
    """Repeated failures for the same data export can justify a smaller part."""


class ExportTimeout(ExportFailure):
    """A timeout can indicate an oversized export or a wider outage."""


class PartialExport(ExportFailure):
    """The data stream broke mid-export. Require repetition before splitting."""


def bind(
    selection: Selection, page: Indicator, *, frozen: bool, excel: bool = False
) -> Selection:
    """Rebind IDs to the current page. Only Excel honors saved placements."""
    fields = {f.id: f for f in selection.fields}
    if (
        page.id != selection.indicator_id
        or len(fields) != len(selection.fields)
        or fields.keys() != {f.id for f in page._fields}
    ):
        raise MetadataChanged(
            "Indicator or field set changed. Start with a new selection."
        )
    result = []
    for offered in page._fields:
        old = fields[offered.id]
        requested = dict(old.values)
        if not requested or len(requested) != len(old.values):
            raise InvalidSelection(f"Empty or duplicate IDs in {old.title!r}.")
        values = tuple(pair for pair in offered.values if pair[0] in requested)
        if len(values) != len(requested):
            raise MetadataChanged(
                f"Missing selected IDs in {old.title!r}. Start with a new selection."
            )
        if frozen and (old.title != offered.title or dict(values) != requested):
            raise MetadataChanged(f"Labels changed for {old.title!r}.")
        if excel and old.layout not in _LAYOUTS:
            raise InvalidSelection(
                f"Invalid layout for {old.title!r}. Expected one of {_LAYOUTS}."
            )
        layout = old.layout if excel else offered.layout
        result.append(replace(offered, values=values, layout=layout))
    return Selection(page.id, tuple(result))


def form(selection: Selection, token: tuple[str, str] | None = None) -> bytes:
    """Without a token, encode the Apply preview for the same selection."""
    pairs = []
    if token:
        title = next(f.values[0][1] for f in selection.fields if f.id == "0")
        pairs.extend(
            [
                ("title", title),
                ("struts.token.name", token[0]),
                token,
                ("id", selection.indicator_id),
            ]
        )
    # R's downloader orders both IDs as strings before building the form.
    fields = sorted(selection.fields, key=lambda f: f.id)
    for field in fields:
        layout = field.layout
        if not token and layout == "filterObjectIds":
            layout = "lineObjectIds"
        pairs.append((layout, field.id))
    for field in fields:
        pairs.extend(
            ("selectedFilterIds", f"{field.id}_{key}")
            for key, _ in sorted(field.values)
        )
    return urlencode(pairs, quote_via=quote).encode("ascii")


def preview_empty(content: bytes) -> bool:
    """Require explicit, consistent zero evidence. Error objects cannot prove absence."""
    try:
        data = json.loads(content, object_pairs_hook=_unique_keys)
    except ValueError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        count = data.get("__count")
        zero = (type(count) in (int, float) and count == 0) or count == "0"
        if not data["results"] and zero and data.keys() == {"results", "__count"}:
            return True
        if data["results"] and not zero:
            return False
    raise ServiceError(
        "Invalid preview. Fedstat did not confirm the observation count.",
        http_status=200,
    )


class _ResponseDetails(TypedDict):
    http_status: int
    retry_after: float | None


def _check_response(response: _http.Payload, *, is_export: bool = False) -> None:
    status = response.status_code
    details = _ResponseDetails(http_status=status, retry_after=response.retry_after)
    if response.check_access():
        raise RefreshRequired("Fedstat rejected the download token.", **details)
    if is_export and status in (500, 502, 503):
        raise ExportFailure(f"Fedstat export failed (HTTP {status}).", **details)
    if is_export and status == 302:
        return
    if is_export and status == 413:
        raise SmallerExport("Fedstat rejected the export size (HTTP 413).", **details)
    if is_export and status == 504:
        raise ExportTimeout("Fedstat gateway timed out (HTTP 504).", **details)
    if status != 200:
        _http.reject(status, response.retry_after)
    if response.html:
        raise AmbiguousResponse("Fedstat returned HTML instead of data.", **details)


def _export_empty(
    response: _http.Payload, empty: bool | None, preview: Callable[[], bool]
) -> bool:
    _check_response(response, is_export=True)
    if response.status_code != 302:
        return False
    if empty is None:
        empty = preview()
    if not empty:
        raise NonemptyRedirect(
            "Export redirected (302) but the preview reported data.",
            http_status=302,
            retry_after=response.retry_after,
        )
    return True


def check_years(
    frame: pl.DataFrame, selection: Selection, offered: tuple[Field, ...]
) -> bool:
    """Check plain years and known labels. Saved jobs only know the root choices."""
    if frame.is_empty():
        return True
    fields = [f for f in selection.fields if _normalize(f.title) == "год"]
    if len(fields) != 1:
        return False
    field = fields[0]
    years = {_normalize(label) for _, label in field.values}
    plain = all(re.fullmatch("[0-9]{4}", year) for year in years)
    known = {
        _normalize(label) for f in offered if f.id == field.id for _, label in f.values
    }
    if "Time" not in frame.columns:
        raise MetadataChanged("Missing Time for selected Год.")
    conclusive = True
    for value in frame["Time"].unique():
        year = _normalize(value or "")
        if not year:
            raise MetadataChanged("Empty Time for selected Год.")
        if year in years:
            continue
        if year in known or (plain and re.fullmatch("[0-9]{4}", year)):
            raise MetadataChanged(
                f"Unrequested year {year} in Time. Expected Год in {sorted(years)}."
            )
        conclusive = False
    return conclusive


def _check_labels(
    frame: pl.DataFrame,
    titles: dict[str, str],
    selection: Selection,
    page: Indicator,
    progress: Callable | None = None,
) -> None:
    # Fedstat's website IDs and SDMX codes differ. Reject positive evidence
    # of an unrequested choice, never guess a mapping for unfamiliar labels.
    if frame.is_empty():
        return
    inconclusive = int(not check_years(frame, selection, page._fields))
    offered = {field.id: field for field in page._fields}
    attributes = {"PERIOD": "Период", "EI": "Единица измерения"}
    for column, title in (attributes | titles).items():
        if column not in frame.columns:
            continue
        matches = [
            f for f in selection.fields if _normalize(f.title) == _normalize(title)
        ]
        if len(matches) != 1:
            inconclusive += 1
            continue
        field = matches[0]
        selected = {_normalize(v) for _, v in field.values}
        unmatched = {
            _normalize(v) for v in frame[column].drop_nulls().unique()
        } - selected
        if not unmatched:
            continue
        if any(_normalize(v) in unmatched for _, v in offered[field.id].values):
            raise MetadataChanged(
                f"Export contains an unrequested value for {title!r}."
            )
        inconclusive += 1
    if inconclusive and progress:
        progress("inconclusive_labels", fields=inconclusive)


def request_file(
    session,
    selection: Selection,
    page: Indicator,
    token: tuple[str, str],
    *,
    excel: bool = False,
    preview_first: bool,
    deadline: float,
    progress: Callable | None,
) -> _http.Payload | None:
    """One export attempt. Only a confirmed empty redirect returns None."""

    def post(path, *, preview=False):
        headers = {"Content-Type": _FORM}
        if preview:
            headers["X-Requested-With"] = "XMLHttpRequest"
        return _http.request(
            session,
            "POST",
            _BASE + path,
            headers=headers,
            content=form(selection, None if preview else token),
            deadline=deadline,
            progress=progress,
        )

    def preview():
        try:
            result = post("dataGrid.do?id=" + quote(page.id, safe=""), preview=True)
            _check_response(result)
        except ServiceError as exc:
            raise exc._with_message(f"Preview failed. {exc}") from exc
        return preview_empty(result.content)

    empty = preview() if preview_first else None
    try:
        response = post("downloadData.do?format=" + ("excel" if excel else "sdmx"))
    except _http.ReadTimeout as exc:
        raise exc._with_message("Timed out reading the export.", ExportTimeout) from exc
    except _http.InterruptedTransfer as exc:
        raise exc._with_message(
            "The export transfer stopped early.", PartialExport
        ) from exc
    if _export_empty(response, empty, preview):
        return None
    types = ("application/vnd.ms-excel",) if excel else ("text/xml", "application/xml")
    if not response.content or response.content_type not in (
        *types,
        "application/octet-stream",
    ):
        expected = "Excel" if excel else "SDMX XML"
        raise ServiceError(
            f"Expected a nonempty {expected} export from Fedstat.",
            http_status=response.status_code,
            retry_after=response.retry_after,
        )
    return response


def read_response(response: _http.Payload, code: str, values: str):
    """Map incomplete network transfers to retries without changing offline reads."""
    try:
        return sdmx._read(response.content, code, values)
    except (sdmx._IncompleteHeader, sdmx._IncompleteData) as exc:
        failure = (
            PartialExport
            if isinstance(exc, sdmx._IncompleteData)
            else _http.TemporaryFailure
        )
        raise failure(
            str(exc), http_status=200, retry_after=response.retry_after
        ) from exc


def export(
    session,
    selection: Selection,
    page: Indicator,
    token: tuple[str, str],
    *,
    preview_first: bool,
    deadline: float,
    progress: Callable | None,
) -> pl.DataFrame:
    response = request_file(
        session,
        selection,
        page,
        token,
        preview_first=preview_first,
        deadline=deadline,
        progress=progress,
    )
    if response is None:
        return pl.DataFrame(schema={"ObsValue": pl.String})
    frame, titles = read_response(response, page.id, "raw")
    _check_labels(frame, titles, selection, page, progress)
    return frame
