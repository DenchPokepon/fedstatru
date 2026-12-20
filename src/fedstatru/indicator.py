"""Fedstat indicator discovery from the page's Grid definitions."""

import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote

import polars as pl

from . import _http
from ._checkpoint import operation_events
from ._partition import DEFAULT_PART_SIZE, Plan
from ._recovery import _retry
from .errors import InvalidSelection, MetadataError, ServiceError
from .selection import (
    Field,
    FilterChoice,
    Filters,
    Selection,
    _normalize,
    _suggest,
    _text,
    _unique_keys,
    prepare_filters,
    resolve,
)


@dataclass(frozen=True)
class Indicator:
    """Offline metadata for one Fedstat indicator, loaded by :func:`indicator`.

    Attributes
    ----------
    id
        Indicator code string (e.g. ``"31074"``).
    title
        Indicator title in Russian.
    updated
        Last update date displayed on the Fedstat page (day precision), or ``None``.
    """

    id: str
    updated: date | None
    _fields: tuple[Field, ...]
    _checked: frozenset[tuple[str, str]]
    _page_order: tuple[str, ...] = ()

    @property
    def title(self) -> str:
        """Indicator title in Russian."""
        return next(f.values[0][1] for f in self._fields if f.id == "0")

    @property
    def filters(self) -> pl.DataFrame:
        """All filter choices as a Polars DataFrame (offline).

        Columns: ``field_id``, ``field``, ``value_id``, ``label`` and
        ``default`` (bool). Excludes the internal indicator field. Note that
        website ``value_id`` values differ from SDMX ``code`` values returned
        by :func:`codes`.
        """
        return pl.DataFrame(
            [
                (f.id, f.title, key, label, (f.id, key) in self._checked)
                for f in self._fields
                if f.id != "0"
                for key, label in f.values
            ],
            schema={
                "field_id": pl.String,
                "field": pl.String,
                "value_id": pl.String,
                "label": pl.String,
                "default": pl.Boolean,
            },
            orient="row",
        )

    def values(self, field: str, query: str | None = None) -> pl.DataFrame:
        """Return choices for one filter as a Polars DataFrame (offline).

        Columns: ``value_id``, ``label`` and ``default`` (bool).

        Parameters
        ----------
        field
            Russian filter name (case- and whitespace-insensitive). Raises
            :exc:`InvalidSelection` with closest names if not found.
        query
            Optional case-insensitive literal substring filter on ``label``.
        """
        if not isinstance(field, str) or not (target := _normalize(field)):
            raise InvalidSelection(
                f"Indicator {self.id}: expected a nonempty filter name, got {field!r}."
            )
        if query is not None:
            if not isinstance(query, str):
                raise TypeError("query must be a string or None")
            needle = _normalize(query)
            if not needle:
                raise ValueError("query must be a nonempty string")
        else:
            needle = None
        user_fields = [f for f in self._fields if f.id != "0"]
        matches = [f for f in user_fields if _normalize(f.title) == target]
        if not matches:
            titles = [f.title for f in user_fields]
            first = _suggest(field, titles)
            available = first + [t for t in titles if t not in first]
            raise InvalidSelection(
                f"Indicator {self.id}: unknown filter {field!r}.\n"
                f"  Available filters: {available}"
            )
        if len(matches) > 1:
            raise InvalidSelection(
                f"Indicator {self.id}: ambiguous filter name {field!r}."
            )
        chosen = matches[0]
        rows = [
            (key, label, (chosen.id, key) in self._checked)
            for key, label in chosen.values
            if needle is None or needle in _normalize(label)
        ]
        return pl.DataFrame(
            rows,
            schema={
                "value_id": pl.String,
                "label": pl.String,
                "default": pl.Boolean,
            },
            orient="row",
        )

    @property
    def defaults(self) -> dict[str, FilterChoice]:
        """Return a fresh ``filters`` dictionary matching the website's initial selection.

        Edit and pass to :func:`fetch`, :func:`download`, :meth:`select` or
        :meth:`plan`. When a chosen label is ambiguous or equals literal
        ``"*"``, that filter maps website ``value_id`` strings to their labels.
        """
        result: dict[str, FilterChoice] = {}
        for field in self._fields:
            if len(field.values) == 1:
                continue
            chosen = {
                key: title
                for key, title in field.values
                if (field.id, key) in self._checked
            }
            if len(chosen) == len(field.values):
                result[field.title] = "*"
            else:
                chosen = chosen or dict(field.values[:1])
                labels = list(chosen.values())
                counts = Counter(_normalize(label) for _, label in field.values)
                if any(
                    _normalize(label) == "*" or counts[_normalize(label)] > 1
                    for label in labels
                ):
                    result[field.title] = chosen
                else:
                    result[field.title] = labels[0] if len(labels) == 1 else labels
        return result

    def select(self, filters: Filters) -> Selection:
        """Validate ``filters`` offline and freeze them to exact website IDs.

        Wildcards (``"*"``) expand to the values currently listed on this page.
        Save the returned :class:`Selection` with ``.save("cpi.json")`` to
        reuse exact IDs later.
        """
        try:
            return resolve(
                self.id, self._fields, prepare_filters(filters), self._page_order
            )
        except InvalidSelection as exc:
            raise InvalidSelection(f"Indicator {self.id}: {exc}") from exc

    def plan(
        self,
        filters: Filters,
        *,
        part_size: int = DEFAULT_PART_SIZE,
        preview_first: bool = False,
    ) -> Plan:
        """Estimate combinations, initial parts and pacing waits offline.

        Parameters
        ----------
        filters
            Filter mapping as passed to :func:`fetch` or :func:`download`.
        part_size
            Combinations per export (default 50,000; max 100,000).
        preview_first
            Whether each export is preceded by a paced Apply preview POST.
        """
        return self.select(filters).plan(
            part_size=part_size,
            preview_first=preview_first,
        )

    def __str__(self) -> str:
        lines = [
            f"Indicator {self.id} — {self.title}",
            f"Updated: {self.updated or 'unavailable'}",
        ]
        for field in self._fields:
            if field.id == "0":
                continue
            if len(field.values) == 1:
                note = f"{field.values[0][1]!r} (single value, auto-selected)"
            else:
                sample = ", ".join(repr(label) for _, label in field.values[:3])
                if len(field.values) > 3:
                    sample += ", ..."
                note = sample
            lines.append(f"  {field.title} ({len(field.values)})  {note}")
        defaults = json.dumps(self.defaults, ensure_ascii=False, indent=4)
        lines.extend(
            [
                "",
                '# The selection the website shows first. "*" selects every value.',
                f"filters = {defaults}",
            ]
        )
        return "\n".join(lines)

    __repr__ = __str__


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts = []
        self.text = []
        self._container = None
        self._holder_depth = 0
        self._inputs = {}

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._container = tag
        elif tag == "div":
            if self._holder_depth or dict(attrs).get("id") == "downloadTokenHolder":
                self._holder_depth += 1
        elif tag == "input" and self._holder_depth:
            attrs = dict(attrs)
            self._inputs[attrs.get("name")] = attrs.get("value")

    def handle_endtag(self, tag):
        if tag == self._container:
            self._container = None
        if tag == "div" and self._holder_depth:
            self._holder_depth -= 1

    def token(self) -> tuple[str, str] | None:
        name = self._inputs.get("struts.token.name")
        value = self._inputs.get(name)
        return (name, value) if name and value else None

    def handle_data(self, data):
        if self._container == "script":
            self.scripts.append(data)
        elif self._container is None:
            self.text.append(data)

    def updated(self) -> date | None:
        text = " ".join(" ".join(self.text).split())
        match = re.search(
            r"Последнее обновление данных\s*:?\s*(\d{2}\.\d{2}\.\d{4})\b",
            text,
            re.IGNORECASE,
        )
        if match:
            try:
                return datetime.strptime(match[1], "%d.%m.%Y").date()
            except ValueError:
                pass
        return None

    def grid(self) -> dict:
        candidates = []
        for script in self.scripts:
            if re.search(r"""\bleft_columns['"]?\s*:""", script):
                for start in re.finditer(r"""\bfilters['"]?\s*:\s*(?=\{)""", script):
                    candidates.append("{filters:" + script[start.end() :])
        if len(candidates) != 1:
            raise ValueError("Expected one filter script")
        return _decode_grid(candidates[0])


# Only the data literal starting at "filters", never the surrounding JavaScript.
# The final alternative exposes unexpected characters to the parser.
_TOKEN = re.compile(
    r"""//[^\r\n\u2028\u2029]*|/\*.*?\*/"""
    r"""|'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"|[a-zA-Z_$][\w$]*|[0-9]+|\S""",
    re.DOTALL,
)


def _string(token: str) -> str:
    # Preserve escaped backslashes while converting single quotes to JSON.
    if len(token) < 2:
        raise ValueError("Unterminated string")
    escapes = {r"\'": "'"}
    if token.startswith("'"):
        escapes['"'] = r"\""
    body = re.sub(r'''\\.|"''', lambda m: escapes.get(m[0], m[0]), token[1:-1])
    value = json.loads('"' + body + '"')
    value.encode("utf-8")  # Reject unpaired surrogate escapes.
    return value


def _decode_grid(script: str) -> dict:
    tokens = (
        m[0] for m in _TOKEN.finditer(script) if not m[0].startswith(("//", "/*"))
    )

    def parse(token):
        if token in ("{", "["):
            end = "}" if token == "{" else "]"
            items = []
            current = next(tokens)
            while current != end:
                if token == "{":
                    if current.startswith(("'", '"')):
                        key = _string(current)
                    elif re.fullmatch(r"[a-zA-Z_$][\w$]*|[0-9]+", current):
                        key = current
                    else:
                        raise ValueError("Invalid field key")
                    if next(tokens) != ":":
                        raise ValueError("Expected colon")
                    items.append((key, parse(next(tokens))))
                else:
                    items.append(parse(current))
                current = next(tokens)
                if current == end:
                    break
                if current != ",":
                    raise ValueError("Expected comma")
                current = next(tokens)
            return _unique_keys(items) if token == "{" else items
        if token.startswith(("'", '"')):
            return _string(token)
        if token in ("true", "false", "null") or token.isdecimal():
            return json.loads(token)
        raise ValueError("Unsupported grid value")

    return parse(next(tokens))


def _layout(grid: dict) -> dict[str, str]:
    # Like R, the first layout occurrence wins. Groups and hidden fields
    # go on rows unless the indicator itself is absent from the layout.
    layout: dict[str, str] = {}
    for name in ("left_columns", "top_columns", "groups", "filterObjectIds"):
        ids = grid.get(name, [] if name in ("groups", "filterObjectIds") else None)
        if not isinstance(ids, list):
            raise TypeError("Invalid layout")
        target = "columnObjectIds" if name == "top_columns" else "lineObjectIds"
        for key in ids:
            if type(key) not in (int, str):
                raise TypeError("Expected a field ID")
            layout.setdefault(_text(str(key)), target)
    layout.setdefault("0", "filterObjectIds")
    return layout


def _parse_page(code: str, html: str) -> Indicator:
    return _page_data(code, html)[0]


def _page_data(code: str, html: str) -> tuple[Indicator, tuple[str, str] | None]:
    page = _Page()
    try:
        page.feed(html)
        page.close()
        grid = page.grid()
        layout = _layout(grid)
        fields = []
        checked = set()
        for key, item in grid["filters"].items():
            title = _text(unescape(item["title"]))
            values = []
            for value_id, value in item["values"].items():
                values.append((_text(value_id), _text(unescape(value["title"]))))
                if str(value.get("checked")).lower() == "true":
                    checked.add((key, value_id))
            if not values:
                raise MetadataError(
                    f"Indicator {code}, metadata: no choices for {title!r}. Try later."
                )
            fields.append(
                Field(
                    _text(key), title, layout.get(key, "lineObjectIds"), tuple(values)
                )
            )
        if list(grid["filters"]["0"]["values"]) != [code]:
            raise MetadataError(
                f"Indicator {code}, metadata: page identifies a different indicator."
            )
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        StopIteration,
        RecursionError,
    ):
        raise MetadataError(
            f"Indicator {code}, metadata: cannot read Fedstat filters. The page may have changed or be unavailable."
        ) from None
    return Indicator(
        code,
        page.updated(),
        # Keep the canonical field order for existing selections and requests.
        tuple(sorted(fields, key=lambda f: f.id)),
        frozenset(checked),
        tuple(field.title for field in fields),
    ), page.token()


def indicator(
    indicator_id: int | str, *, http: _http.HttpOptions | None = None
) -> Indicator:
    """Load an indicator's filter metadata from its Fedstat page (normally one GET).

    A temporary failure can trigger one more GET within a six-minute budget.

    Print the returned :class:`Indicator` to see its title, update date,
    filter counts, sample values and a ready-to-edit ``filters`` dictionary.
    All subsequent operations on the object (``filters``, ``defaults``,
    ``values``, ``select``, ``plan``) work offline.

    Parameters
    ----------
    indicator_id
        Numeric indicator code from the Fedstat page URL, e.g. ``31074``.
    http
        Optional :class:`HttpOptions`.

    Examples
    --------
    >>> ind = fedstatru.indicator(31074)  # doctest: +SKIP
    >>> print(ind)  # doctest: +SKIP
    >>> print(ind.values("Период"))  # doctest: +SKIP
    >>> print(ind.plan(ind.defaults))  # doctest: +SKIP
    """
    code = _indicator_id(indicator_id)
    try:
        with (
            operation_events("indicator", code) as report,
            _http.client(http) as session,
        ):
            deadline = time.monotonic() + 360
            page, _ = _retry(
                lambda: _get_page(session, code, deadline=deadline, progress=report),
                2,
                deadline,
                report,
                can_split=False,
            )
            return page
    except ServiceError as exc:
        raise exc._with_message(
            f"Indicator {code}, metadata: {exc}", ServiceError
        ) from exc


def _indicator_id(indicator_id: int | str) -> str:
    if isinstance(indicator_id, bool) or not isinstance(indicator_id, (int, str)):
        raise TypeError("Expected an indicator ID from the Fedstat page address")
    code = str(indicator_id).strip()
    if not code.isascii() or not code.isdecimal():
        raise ValueError("Expected a numeric indicator ID, e.g. 31074.")
    return code


def _get_page(session, code: str, *, deadline=None, progress=None):
    url = "https://www.fedstat.ru/indicator/" + quote(code, safe="")
    response = _http.request(session, "GET", url, deadline=deadline, progress=progress)
    if response.status_code != 200:
        _http.reject(response.status_code, response.retry_after)
    try:
        html = response.content.decode("utf-8")
    except UnicodeDecodeError:
        raise MetadataError(
            f"Indicator {code}, metadata: expected UTF-8 HTML."
        ) from None
    return _page_data(code, html)
