"""Fedstat GenericData XML reader."""

from collections.abc import Iterator
from io import BytesIO
from os import PathLike
from typing import BinaryIO, Literal
from xml.etree import ElementTree as ET
from xml.parsers.expat import errors

import polars as pl

from .errors import FedstatError

# Only check the data subtree. An ignored child here could hide observations.
_DATA_CHILDREN = {
    "DataSet": {"Series"},
    "Series": {"SeriesKey", "Attributes", "Obs"},
    "Obs": {"Time", "ObsValue", "Attributes"},
    "SeriesKey": {"Value"},
    "Attributes": {"Value"},
}


class SDMXError(FedstatError):
    """An export could not be interpreted without losing data."""


class TruncatedExport(SDMXError):
    """Fedstat marked the export as truncated or its dataset was cut off."""


class _IncompleteHeader(SDMXError):
    """Unexpected EOF before the dataset."""


class _IncompleteData(TruncatedExport):
    """Unexpected EOF after the dataset began."""


def _events(xml: BinaryIO):
    saw_root = False
    saw_dataset = False
    try:
        for event, node in ET.iterparse(xml, events=("start", "end")):
            if event == "start":
                # Namespace URIs vary across Fedstat SDMX versions.
                node.tag = node.tag.rpartition("}")[2]
                saw_root = True
                if node.tag == "DataSet":
                    saw_dataset = True
            yield event, node
    except ET.ParseError as exc:
        if exc.code in (
            errors.codes[errors.XML_ERROR_NO_ELEMENTS],
            errors.codes[errors.XML_ERROR_UNCLOSED_TOKEN],
            errors.codes[errors.XML_ERROR_PARTIAL_CHAR],
            errors.codes[errors.XML_ERROR_UNCLOSED_CDATA_SECTION],
        ):
            if not saw_root:
                # A cutoff can interrupt the opening tag and its namespace declarations.
                xml.seek(0)
                prefix = xml.read(512).lstrip(b"\xef\xbb\xbf \t\r\n")
                if not prefix.startswith((b"<?xml", b"<GenericData")):
                    raise
            error = _IncompleteData if saw_dataset else _IncompleteHeader
            raise error("Export ended unexpectedly with incomplete SDMX XML.") from exc
        raise


def read_sdmx(
    source: bytes | str | PathLike[str],
    *,
    values: Literal["numeric", "raw"] = "numeric",
    indicator_id: int | str | None = None,
) -> pl.DataFrame:
    """Read a Fedstat GenericData SDMX XML file or byte buffer offline.

    Columns follow the standard order: classification labels, paired ``_code``
    strings (preserving leading zeros), ``Time``, ``PERIOD``, ``EI`` when
    present, other attributes sorted by name, and ``ObsValue`` last.

    ``ObsValue`` becomes ``Float64`` and blanks become null; text note markers
    (such as ``"..."``) raise :exc:`SDMXError`, so pass ``values="raw"`` to
    keep Fedstat's exact strings. Pass ``indicator_id`` to verify that the
    file belongs to that indicator.
    """
    if values not in ("numeric", "raw"):
        raise ValueError('values must be "numeric" or "raw"')
    return _read(source, indicator_id, values)[0]


def _read(source, indicator_id, values) -> tuple[pl.DataFrame, dict[str, str]]:
    """Retain the code-list titles for validation against website labels."""
    name = "XML bytes" if isinstance(source, bytes) else str(source)
    with BytesIO(source) if isinstance(source, bytes) else open(source, "rb") as xml:
        try:
            frame, titles, codes = _parse(xml, indicator_id)
            if values == "numeric":
                frame = _numeric_values(frame)
            elif values == "dictionary":
                # A list can include many codes absent from the sample rows.
                frame = pl.DataFrame(
                    [
                        (field, titles[field], key, label)
                        for field, labels in codes.items()
                        for key, label in labels.items()
                    ],
                    schema=dict.fromkeys(
                        ("column", "title", "code", "label"),
                        pl.String,
                    ),
                    orient="row",
                )
            return frame, titles
        except (ET.ParseError, LookupError, ValueError) as exc:
            raise SDMXError(f"{name}: invalid or incomplete SDMX XML ({exc})") from exc
        except SDMXError as exc:
            raise type(exc)(f"{name}: {exc}") from exc


def _required(node: ET.Element, attribute: str) -> str:
    value = node.get(attribute)
    if value is None or not value.strip():
        raise SDMXError(f"Missing {attribute} on {node.tag}")
    return value


def _code_list(node: ET.Element) -> tuple[str, str, dict[str, str]]:
    field = _required(node, "id")
    if field in ("Time", "ObsValue"):
        raise SDMXError(f"CodeList {field} conflicts with an observation field")
    title = node.findtext("Name")
    if not title or not title.strip():
        raise SDMXError(f"Missing Name for CodeList {field}")
    labels = {}
    for code in node.findall("Code"):
        key = _required(code, "value")
        label = code.findtext("Description")
        if not label or not label.strip():
            raise SDMXError(f"Missing description for {field} code {key!r}")
        if key in labels:
            raise SDMXError(f"Duplicate code {key!r} in {field}")
        labels[key] = label
    return field, title, labels


def _concepts(node: ET.Element, group: str) -> dict[str, str]:
    result = {}
    for item in node.findall(f"{group}/Value"):
        field = _required(item, "concept")
        if field in result or field in ("Time", "ObsValue"):
            raise SDMXError(f"Conflicting {group} concept {field!r}")
        if "value" not in item.attrib:
            raise SDMXError(f"Missing value for {field}")
        result[field] = item.attrib["value"]
    return result


def _series_rows(
    series: ET.Element, codes: dict[str, dict[str, str]]
) -> Iterator[dict[str, str]]:
    key = _concepts(series, "SeriesKey")
    if key.keys() != codes.keys():
        raise SDMXError(f"SeriesKey {list(key)} does not match CodeLists {list(codes)}")
    attributes = _concepts(series, "Attributes")
    if key.keys() & attributes.keys():
        raise SDMXError("Series attributes conflict with SeriesKey")
    for field, value in key.items():
        if value not in codes[field]:
            raise SDMXError(f"Unknown {field} code {value!r}")
    for obs in series.iterfind("Obs"):
        times = obs.findall("Time")
        values = obs.findall("ObsValue")
        time = times[0].text if len(times) == 1 else None
        if not time or not time.strip():
            raise SDMXError("Expected one nonempty Time per observation")
        if len(values) != 1 or "value" not in values[0].attrib:
            raise SDMXError("Expected one ObsValue with a value per observation")
        extra = _concepts(obs, "Attributes")
        if extra.keys() & (key.keys() | attributes.keys()):
            raise SDMXError("Observation attributes conflict with series fields")
        yield {
            **key,
            **attributes,
            **extra,
            "Time": time,
            "ObsValue": values[0].attrib["value"],
        }


def _parse(
    xml: BinaryIO, indicator_id: int | str | None
) -> tuple[pl.DataFrame, dict[str, str], dict[str, dict[str, str]]]:
    codes = {}
    titles = {}
    rows: list[dict[str, str]] = []
    stack: list[ET.Element] = []
    indicator = None
    datasets = observations = 0
    for event, node in _events(xml):
        if event == "start":
            if not stack and node.tag != "GenericData":
                raise SDMXError("Expected a GenericData document")
            if len(stack) >= 2 and stack[1].tag == "DataSet":
                parent = stack[-1].tag
                if node.tag not in _DATA_CHILDREN.get(parent, ()):
                    raise SDMXError(f"Unexpected {node.tag} in {parent}")
            stack.append(node)
            continue

        stack.pop()
        if node.tag == "Indicator":
            if len(stack) != 2 or stack[-1].tag not in ("Header", "Description"):
                raise SDMXError("Expected Indicator inside Header or Description")
            if indicator is not None:
                raise SDMXError("Multiple indicators in one export")
            indicator = _required(node, "id")
            if indicator_id is not None and indicator != str(indicator_id):
                raise SDMXError(f"Expected indicator {indicator_id}, got {indicator}")
        elif node.tag == "Truncated":
            flag = (node.text or "").strip().lower()
            if flag in ("true", "1"):
                raise TruncatedExport("Export truncated by Fedstat. Request less data.")
            if flag not in ("false", "0"):
                raise SDMXError("Invalid Truncated flag")
        elif node.tag == "CodeList":
            if len(stack) != 2 or stack[-1].tag != "CodeLists":
                raise SDMXError("Expected CodeList inside CodeLists")
            if datasets:
                raise SDMXError("Expected CodeLists before DataSet")
            field, title, labels = _code_list(node)
            if field in codes:
                raise SDMXError(f"Duplicate CodeList {field}")
            codes[field] = labels
            titles[field] = title
            stack[-1].remove(node)
        elif node.tag == "Obs":
            observations += 1
        elif node.tag == "Series":
            if len(stack) != 2 or stack[-1].tag != "DataSet":
                raise SDMXError("Expected Series inside DataSet")
            rows.extend(_series_rows(node, codes))
            stack[-1].remove(node)
        elif node.tag == "DataSet":
            if len(stack) != 1:
                raise SDMXError("Expected DataSet directly under GenericData")
            datasets += 1

    if datasets != 1:
        raise SDMXError(f"Expected one DataSet, found {datasets}")
    if indicator is None:
        raise SDMXError("Missing Indicator ID")
    if len(rows) != observations:
        raise SDMXError(f"Read {len(rows)} of {observations} observations")

    return _table(rows, codes, indicator), titles, codes


def _table(
    rows: list[dict[str, str]], codes: dict[str, dict[str, str]], indicator: str
) -> pl.DataFrame:
    columns = (
        sorted({name for row in rows for name in row}) if rows else [*codes, "ObsValue"]
    )
    renamed = {field: f"{field}_code" for field in codes}
    if set(renamed.values()).intersection(columns):
        raise SDMXError("Generated code column conflicts with an export field")
    frame = pl.from_dicts(rows, schema=dict.fromkeys(columns, pl.String))
    if rows and frame.drop("ObsValue").is_duplicated().any():
        raise SDMXError(f"Duplicate observation keys for indicator {indicator}")
    labels = [
        pl.col(renamed[field])
        .replace_strict(mapping, return_dtype=pl.String)
        .alias(field)
        for field, mapping in codes.items()
    ]
    result = frame.rename(renamed).select(*labels, pl.all())
    return result.select(_result_columns(result.columns))


def _result_columns(columns: list[str]) -> list[str]:
    """Keep classification order from the export, even when codes arrive sorted."""
    remaining = set(columns)
    remaining.remove("ObsValue")
    common = [name for name in ("Time", "PERIOD", "EI") if name in remaining]
    remaining.difference_update(common)
    labels = [
        name for name in columns if name in remaining and f"{name}_code" in remaining
    ]
    codes = [f"{name}_code" for name in labels]
    first = list(dict.fromkeys(labels + codes + common))
    return first + sorted(remaining.difference(first)) + ["ObsValue"]


def _numeric_expr() -> pl.Expr:
    text = pl.col("ObsValue").str.strip_chars().str.replace_all(",", ".", literal=True)
    return text.cast(pl.Float64, strict=False)


def _numeric_values(frame: pl.DataFrame) -> pl.DataFrame:
    raw = frame["ObsValue"]
    numbers = frame.select(_numeric_expr()).to_series()
    nonblank = raw.str.strip_chars() != ""
    invalid = nonblank & (numbers.is_null() | ~numbers.is_finite())
    if invalid.any():
        examples = raw.filter(invalid).unique(maintain_order=True).head(5).to_list()
        raise SDMXError(
            f'Invalid ObsValue {examples!r}. Use values="raw" to keep text.'
        )
    return frame.with_columns(numbers)
