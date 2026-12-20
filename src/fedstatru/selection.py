"""Resolve filter labels once and persist only the selected website metadata."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from difflib import get_close_matches
from html import unescape
from math import prod
from pathlib import Path

import polars as pl

from ._partition import DEFAULT_PART_SIZE, Plan, check_part_size, plan
from .errors import CheckpointError, InvalidSelection

_LAYOUTS = ("lineObjectIds", "columnObjectIds", "filterObjectIds")

FilterChoice = (
    str
    | int
    | list[str]
    | list[int]
    | list[str | int]
    | tuple[str, ...]
    | tuple[int, ...]
    | tuple[str | int, ...]
    | dict[str, str]
)
Filters = Mapping[str, FilterChoice]


def _unique_keys(pairs):
    # Both the website and saved JSON use object keys for IDs.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in filter definitions")
    return result


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string")
    return value


def _normalize(label: str) -> str:
    return " ".join(unescape(label).casefold().split())


def prepare_filters(filters: Filters) -> dict:
    """Copy choices, storing integer years as strings and wildcards as '*'."""
    if not isinstance(filters, Mapping):
        raise InvalidSelection("Pass a dictionary of filter labels, e.g. ind.defaults")
    result: dict[str, FilterChoice] = {}
    names: dict[str, str] = {}
    for title, choice in filters.items():
        if not isinstance(title, str) or not (name := _normalize(title)):
            raise InvalidSelection(f"Expected a nonempty filter name, got {title!r}.")
        if name in names:
            raise InvalidSelection(f"Repeated filter {names[name]!r} as {title!r}.")
        names[name] = title
        if isinstance(choice, dict):
            if not choice or not all(
                isinstance(key, str)
                and key.isascii()
                and key.isdecimal()
                and isinstance(label, str)
                and _normalize(label)
                for key, label in choice.items()
            ):
                raise InvalidSelection(
                    f"For {title!r}, map website value IDs (digit strings) to nonempty labels."
                )
            result[title] = choice.copy()
            continue
        labels = list(choice) if isinstance(choice, (list, tuple)) else [choice]
        if name == "год":
            labels = [str(x) if type(x) is int else x for x in labels]
        if "*" in _labels(title, labels):
            result[title] = "*"
        else:
            result[title] = (
                list(labels) if isinstance(choice, (list, tuple)) else labels[0]
            )
    return result


def _labels(title, choice):
    """Keep the caller's spelling for diagnostics, match by normalized label."""
    labels = list(choice) if isinstance(choice, (list, tuple)) else [choice]
    if not labels:
        raise InvalidSelection(f"Choose one or more labels for {title!r}, got [].")
    normalized = {}
    for label in labels:
        if not isinstance(label, str) or not (name := _normalize(label)):
            if _normalize(title) == "year" and type(label) is int:
                raise InvalidSelection(
                    "Use string labels for 'Year'. For integer years, use the website name 'Год', e.g. {'Год': 2024}."
                )
            raise InvalidSelection(
                f"Choose nonempty string labels for {title!r}, got {label!r}. "
                "Only 'Год' accepts integers."
            )
        normalized[name] = label
    if "*" in normalized and len(normalized) > 1:
        raise InvalidSelection(f"Use '*' alone for {title!r}, got {labels!r}.")
    return normalized


def request_key(request: dict):
    """Compare v1 requests without modifying the frozen selection or its order."""
    if "selection" in request:
        saved = Selection._from_dict(request["selection"])
        ids = {f.id: {key for key, _ in f.values} for f in saved.fields}
        return "selection", saved.indicator_id, ids
    choices = prepare_filters(request["filters"])
    for title, choice in choices.items():
        # Older v1 clients treated padded and entity-encoded stars as literal labels.
        if choice == "*" and request["filters"][title] not in ("*", ["*"]):
            raise CheckpointError(
                f"Ambiguous legacy wildcard for {title!r}. Use a new directory.",
                reason="mismatch",
            )
    labels = {
        _normalize(k): (
            {(key, _normalize(label)) for key, label in v.items()}
            if isinstance(v, dict)
            else set(_labels(k, v))
        )
        for k, v in choices.items()
    }
    return "filters", request["indicator_id"], labels


def _suggest(query, titles):
    """Rank normalized substrings before spelling matches, returning original text."""
    if not isinstance(query, str) or not query.strip():
        return []
    key = _normalize(query)
    options = {_normalize(title): title for title in titles if title != "*"}
    matches = sorted(
        (s for s in options if key in s), key=lambda s: (not s.startswith(key), len(s))
    )[:3]
    if len(matches) < 3:
        others = (s for s in options if s not in matches)
        matches.extend(get_close_matches(key, others, n=3 - len(matches)))
    return [options[s] for s in matches]


@dataclass(frozen=True)
class Field:
    id: str
    title: str
    layout: str
    values: tuple[tuple[str, str], ...]  # (website ID, label) pairs

    def resolve(self, choice) -> "Field":
        if isinstance(choice, dict):
            offered = dict(self.values)
            for key, label in choice.items():
                if key not in offered or _normalize(offered[key]) != _normalize(label):
                    raise InvalidSelection(
                        f"Value ID {key!r} does not match {label!r} in {self.title!r}.\n"
                        f"  Next: check ind.values({self.title!r}) for the current IDs and labels."
                    )
            return replace(self, values=tuple(v for v in self.values if v[0] in choice))
        labels = _labels(self.title, choice)
        if "*" in labels:
            return self

        examples = ", ".join(repr(title) for _, title in self.values[:3])
        by_label: dict[str, list[str]] = {}
        for key, title in self.values:
            by_label.setdefault(_normalize(title), []).append(key)
        selected = set()
        for name, label in labels.items():
            matches = by_label.get(name, [])
            if len(matches) > 1:
                raise InvalidSelection(
                    f"Ambiguous value {label!r} for {self.title!r}. "
                    f"Matching website IDs: {matches}.\n"
                    f"  Next: use ind.defaults for the website selection, or map each chosen "
                    f"ID to its label from ind.values({self.title!r})."
                )
            if not matches:
                suggestions = _suggest(label, (title for _, title in self.values))
                hint = (
                    f"Closest labels: {suggestions}"
                    if suggestions
                    else f"Examples: {examples}"
                )
                raise InvalidSelection(
                    f"Unknown value {label!r} for {self.title!r}.\n"
                    f"  {hint}\n"
                    f"  Next: list choices with ind.values({self.title!r})."
                )
            selected.add(matches[0])
        return replace(self, values=tuple(v for v in self.values if v[0] in selected))


@dataclass(frozen=True)
class Selection:
    """Filters frozen to exact Fedstat website IDs, created by :meth:`Indicator.select`.

    Pass a ``Selection`` to :func:`fetch`, :func:`download`, :func:`codes` or
    :func:`export_excel` instead of an indicator ID and ``filters``. Save it
    as readable JSON with :meth:`save` and reload it offline with
    :meth:`Selection.load`.
    """

    indicator_id: str
    fields: tuple[Field, ...]

    @property
    def combinations(self) -> int:
        """Total Cartesian filter combinations in this selection."""
        return prod(len(field.values) for field in self.fields)

    @property
    def filters(self) -> pl.DataFrame:
        """Selected filter values as a Polars DataFrame (offline).

        Columns: ``field_id``, ``field``, ``value_id`` and ``label``.
        Excludes the internal indicator field.
        """
        return pl.DataFrame(
            [
                (f.id, f.title, key, label)
                for f in self.fields
                if f.id != "0"
                for key, label in f.values
            ],
            schema=["field_id", "field", "value_id", "label"],
            orient="row",
        )

    def plan(
        self,
        *,
        part_size: int = DEFAULT_PART_SIZE,
        preview_first: bool = False,
    ) -> Plan:
        """Estimate initial parts and pacing waits for this selection offline."""
        check_part_size(part_size)
        return plan(self, part_size, preview_first)

    def __repr__(self) -> str:
        count = self.combinations
        filters = sum(1 for f in self.fields if f.id != "0")
        return (
            f"Fedstat {self.indicator_id}: selection · {filters} "
            f"filter{'s' if filters != 1 else ''}"
            f" · {count:,} combination{'s' if count != 1 else ''}"
        )

    def _to_dict(self) -> dict:
        return {
            "version": 1,
            "indicator_id": self.indicator_id,
            "fields": {
                field.id: {
                    "title": field.title,
                    "layout": field.layout,
                    "values": dict(field.values),
                }
                for field in self.fields
            },
        }

    def save(self, path: str | Path) -> Path:
        """Write this selection to readable UTF-8 JSON (no cookies, tokens or HTTP settings)."""
        target = Path(path)
        target.write_text(
            json.dumps(self._to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "Selection":
        """Read a selection saved with ``save``, offline, exactly as it was saved."""
        try:
            data = json.loads(
                Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
            )
            return cls._from_dict(data)
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            raise InvalidSelection(
                f"Invalid selection file {path}. Check the saved fields and version."
            ) from exc

    @classmethod
    def _from_dict(cls, data: dict) -> "Selection":
        if not isinstance(data, dict) or data.keys() != {
            "version",
            "indicator_id",
            "fields",
        }:
            raise ValueError("Expected version, indicator_id and fields")
        if type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("Unsupported selection version")
        code = _text(data["indicator_id"])
        fields = []
        for key, item in data["fields"].items():
            if item.keys() != {"title", "layout", "values"} or not item["values"]:
                raise ValueError(f"Invalid field {key!r}")
            if item["layout"] not in _LAYOUTS:
                raise ValueError(f"Invalid layout for {key!r}")
            values = tuple((_text(k), _text(v)) for k, v in item["values"].items())
            fields.append(
                Field(_text(key), _text(item["title"]), item["layout"], values)
            )
        if list(data["fields"]["0"]["values"]) != [code]:
            raise ValueError("Indicator ID mismatch")
        return cls(code, tuple(fields))


def resolve(
    indicator_id: str,
    fields: tuple[Field, ...],
    filters: Mapping,
    page_order: tuple[str, ...],
) -> Selection:
    def field_error(message, title):
        titles = [f.title for f in fields if f.id != "0"]
        first = _suggest(title, titles)
        available = first + [t for t in titles if t not in first]
        if _normalize(title) == "year" and "Год" in titles:
            message += ". Use the website's Russian name 'Год'"
        return InvalidSelection(
            f"{message}.\n  Available filters: {available}\n  Next: inspect ind.filters for all choices."
        )

    names = {}
    for field in fields:
        name = _normalize(field.title)
        if name in names:
            raise field_error(f"Ambiguous filter name {field.title!r}", field.title)
        names[name] = field

    choices = {}
    for title, choice in filters.items():
        matched = names.get(_normalize(title))
        if matched is None:
            raise field_error(f"Unknown filter {title!r}", title)
        choices[matched.id] = choice

    missing = {}
    for field in fields:
        if field.id in choices or len(field.values) == 1:
            continue
        key, label = field.values[0]
        name = _normalize(label)
        ambiguous = name == "*" or any(
            _normalize(v) == name for _, v in field.values[1:]
        )
        missing[field.title] = {key: label} if ambiguous else label
    if missing:
        missing = {
            title: missing[title] for title in page_order if title in missing
        } | missing
        raise InvalidSelection(
            f"Missing required filters. Example choices: {missing!r}. "
            "Use '*' for all listed values of a filter."
        )

    selected = []
    for field in fields:
        if field.id in choices:
            selected.append(field.resolve(choices[field.id]))
        else:
            selected.append(field)
    return Selection(indicator_id, tuple(selected))
