"""Fedstat indicator names and organizational group membership."""

from html.parser import HTMLParser
from importlib.resources import files

import polars as pl

from . import _http
from ._checkpoint import operation_events
from .errors import MetadataError, ServiceError

_SNAPSHOT = "catalog-2026-12-18.parquet"
_SCHEMA = {
    "department": pl.String,
    "group": pl.String,
    "id": pl.String,
    "title": pl.String,
    "hidden": pl.Boolean,
}


def _organizations(http: _http.HttpOptions | None, report):
    try:
        with _http.client(http) as client:
            response = _http.request(
                client, "GET", "https://www.fedstat.ru/organizations/", progress=report
            )
        if response.status_code != 200:
            _http.reject(response.status_code, response.retry_after)
        return response.content.decode("utf-8")
    except ServiceError as exc:
        raise exc._with_message(f"Catalog refresh failed. {exc}", ServiceError) from exc
    except UnicodeDecodeError:
        raise MetadataError("Expected UTF-8 on the organizations page.") from None


class _Organizations(HTMLParser):
    """Read only the public indicator tree and retain its first two headings."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.headings = [""]
        self.name = None
        self.href = None
        self.rows = []
        self.hidden = 0
        self.seen_tree = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if not self.stack:
            if tag == "div" and attrs.get("id") == "orgsTree":
                if self.seen_tree:
                    raise MetadataError("Duplicate Fedstat organizations tree.")
                self.seen_tree = True
                self.stack.append("root")
            return
        classes = set((attrs.get("class") or "").split())
        if tag == "div":
            if "ved_child" in classes:
                self.stack.append("children")
                self.headings.append("")
            elif {"ved_item", "group", "i_actual"} <= classes:
                self.stack.append("active")
            else:
                if "ved_item" in classes:
                    self.headings[-1] = ""
                self.stack.append("")
        elif tag == "a" and self.stack[-1] == "active":
            self.href = attrs.get("href")
            if not self.href:
                raise MetadataError("Missing indicator link in the organizations tree.")
        elif (
            tag == "span"
            and "i_name" in classes
            and (self.href is not None or classes & {"org", "ci"})
        ):
            self.name = []

    def handle_data(self, data):
        if self.name is not None:
            self.name.append(data)

    def handle_endtag(self, tag):
        if not self.stack:
            return
        if tag == "div":
            item = self.stack.pop()
            if item == "active" and len(self.headings) >= 3:
                raise MetadataError(
                    "Missing indicator title in the organizations tree."
                )
            if item == "children":
                self.headings.pop()
        elif tag == "a":
            self.href = None
        elif tag == "span" and self.name is not None:
            text = "".join(self.name)
            self.name = None
            if self.href is None:
                self.headings[-1] = text
            elif len(self.headings) >= 3:
                # Direct links and deeper subgroups share the same first two headings.
                department, group = self.headings[:2]
                if not all(s.strip() for s in (department, group, text)):
                    raise MetadataError("Missing name in the organizations tree.")
                hidden = self.href == "#"
                if hidden:
                    self.hidden += 1
                    code = f"#{self.hidden}"
                else:
                    code = self.href.removeprefix("/indicator/")
                    if not code.isdecimal():
                        raise MetadataError(
                            "Unexpected indicator link in the organizations tree."
                        )
                self.rows.append((department, group, code, text, hidden))
                self.stack[self.stack.index("active")] = "parsed"


def _parse_catalog(html: str) -> pl.DataFrame:
    tree = _Organizations()
    tree.feed(html)
    tree.close()
    if tree.stack or not tree.rows:
        raise MetadataError("Missing or incomplete Fedstat organizations tree.")
    frame = pl.DataFrame(tree.rows, schema=_SCHEMA, orient="row")
    return frame.unique(subset=["department", "group", "id"], maintain_order=True)


def catalog(
    query: str | None = None,
    *,
    include_hidden: bool = False,
    refresh: bool = False,
    http: _http.HttpOptions | None = None,
) -> pl.DataFrame:
    """Return the Fedstat indicator catalog as a Polars DataFrame.

    Reads the bundled snapshot (dated 2026-12-18) offline unless
    ``refresh=True``. Columns are ``department``, ``group``, ``id``, ``title``
    and ``hidden``. An indicator can appear in several organizational groups,
    so ``id`` may repeat.

    Parameters
    ----------
    query
        Optional case-insensitive text filter matched literally against
        ``title`` (or an exact match on ``id``).
    include_hidden
        False by default, omitting un-downloadable placeholder entries
        (``"#1"``, ...). Set True to include every row in the organizations tree.
    refresh
        Download the live organizations tree from Fedstat (one GET request).
    http
        Optional :class:`HttpOptions` for timeouts, proxies or TLS settings.

    Examples
    --------
    >>> fedstatru.catalog("потребительских цен").select("id", "title").unique()  # doctest: +SKIP
    """
    if not isinstance(refresh, bool):
        raise TypeError("refresh must be a bool")
    if not isinstance(include_hidden, bool):
        raise TypeError("include_hidden must be a bool")
    if query is not None:
        if not isinstance(query, str):
            raise TypeError("query must be a string or None")
        needle = " ".join(query.split()).casefold()
        if not needle:
            raise ValueError("query must be a nonempty string")
    else:
        needle = None
    if refresh:
        with operation_events("catalog") as report:
            frame = _parse_catalog(_organizations(http, report))
    else:
        path = files("fedstatru").joinpath("data", _SNAPSHOT)
        frame = pl.read_parquet(path.read_bytes())
        if frame.is_empty() or frame.schema != _SCHEMA:
            raise MetadataError("Invalid packaged indicator catalog.")
    if not include_hidden:
        frame = frame.filter(~pl.col("hidden"))
    if needle is not None:
        normalized_title = (
            pl.col("title")
            .str.replace_all(r"\s+", " ")
            .str.strip_chars()
            .str.to_lowercase()
        )
        frame = frame.filter(
            normalized_title.str.contains(needle, literal=True)
            | (pl.col("id") == query.strip())  # type: ignore[union-attr]
        )
    return frame
