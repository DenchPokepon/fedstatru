"""Plan and partition selections without materializing their Cartesian product."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

from .errors import FedstatError, InvalidSelection

if TYPE_CHECKING:
    from .selection import Selection

DEFAULT_PART_SIZE = 50_000
MAX_PART_SIZE = 100_000
MAX_EXCEL_LARGE_SIZE = 250_000
MAX_FETCH_PARTS = 20
DEFAULT_MAX_PARTS = 200


def format_wait(seconds: int) -> str:
    """Keep long waits readable without rounding down or losing precision."""
    days, seconds = divmod(seconds, 86_400)
    hours, seconds = divmod(seconds, 3_600)
    minutes, seconds = divmod(seconds, 60)
    units = ((days, "d"), (hours, "h"), (minutes, "min"), (seconds, "s"))
    return " ".join(f"{n:,} {unit}" for n, unit in units if n) or "0 s"


def minimum_wait(parts: int, preview_first: bool, *, final_check: bool) -> int:
    # Discovery to first POST, between POSTs, then the final metadata check.
    if not parts:
        return 0
    heavy = parts * (2 if preview_first else 1)
    return 2 + 30 * (heavy - 1) + (2 if final_check else 0)


def typical_wait(parts: int, preview_first: bool, *, final_check: bool) -> int:
    # Midpoint pacing: 3.5 s for light GETs and 45 s between heavy POSTs.
    if not parts:
        return 0
    heavy = parts * (2 if preview_first else 1)
    return math.ceil(3.5 + 45 * (heavy - 1) + (3.5 if final_check else 0))


@dataclass(frozen=True)
class Plan:
    """Offline cost estimate for a selection, excluding server time and retries.

    Attributes
    ----------
    combinations
        Total Cartesian filter combinations.
    initial_parts
        Initial export count before any adaptive splits after failures.
    min_wait_seconds
        Lower-bound pacing time (30 s heavy / 2 s light).
    typical_wait_seconds
        Expected midpoint pacing time (45 s heavy / 3.5 s light).
    part_size
        Planned maximum combinations per part.
    preview_first
        Whether the plan includes a paced Apply preview request before each export.
    """

    combinations: int
    initial_parts: int
    min_wait_seconds: int
    typical_wait_seconds: int
    part_size: int = DEFAULT_PART_SIZE
    preview_first: bool = False

    def _summary(self) -> str:
        unit = "part" if self.initial_parts == 1 else "parts"
        combination = "combination" if self.combinations == 1 else "combinations"
        return (
            f"{self.combinations:,} {combination} · {self.initial_parts:,} initial "
            f"{unit} (part_size={self.part_size:,})"
        )

    def __str__(self) -> str:
        lines = [
            self._summary(),
            (
                f"Pacing: at least {format_wait(self.min_wait_seconds)}, "
                f"typically ~{format_wait(self.typical_wait_seconds)} "
                "(before server response time and retries)"
            ),
        ]
        if self.preview_first:
            lines.append("Includes one Apply preview POST before each export.")
        if self.initial_parts > MAX_FETCH_PARTS:
            lines.append(
                f"fetch(): too large (limit is {MAX_FETCH_PARTS} parts including splits) — "
                "narrow filters or use download()."
            )
        if self.initial_parts > DEFAULT_MAX_PARTS:
            lines.append(
                f"download(): exceeds default max_parts={DEFAULT_MAX_PARTS} — "
                "narrow filters, or review this plan and raise max_parts with headroom for splits."
            )
        return "\n".join(lines)

    __repr__ = __str__


def check_part_size(part_size: int) -> None:
    if type(part_size) is not int or part_size < 1:
        raise ValueError("part_size must be a positive integer")
    if part_size > MAX_PART_SIZE:
        raise InvalidSelection(
            f"part_size cannot exceed {MAX_PART_SIZE:,} combinations. "
            "Large selections are split automatically into smaller parts."
        )


def check_excel_limit(allow_large_requests: bool) -> int:
    if not isinstance(allow_large_requests, bool):
        raise TypeError("allow_large_requests must be a bool")
    return MAX_EXCEL_LARGE_SIZE if allow_large_requests else MAX_PART_SIZE


def combinations(selection: Selection) -> int:
    count = prod(len(field.values) for field in selection.fields)
    if not selection.fields or not count:
        raise InvalidSelection("Every filter needs at least one value.")
    return count


def check_size(
    selection: Selection, limit: int, *, warn_above_default: bool = True
) -> int:
    count = combinations(selection)
    if count > limit:
        raise InvalidSelection(
            f"{count:,} combinations exceed the single-export limit of {limit:,}."
        )
    if warn_above_default and count > DEFAULT_PART_SIZE:
        warnings.warn(
            f"Exporting {count:,} combinations is heavy for Fedstat.", stacklevel=3
        )
    return count


def suggested_part_size(first: int, second: int) -> int:
    """Round half the smaller failed export down to R's 1, 2, 5 scale."""
    half = min(first, second) // 2
    step = 10 ** (len(str(half)) - 1)
    return max(size for size in (step, 2 * step, 5 * step) if size <= half)


def _group_count(size: int, other: int, limit: int) -> int:
    capacity = max(1, limit // other)
    return (size + capacity - 1) // capacity


def plan(selection: Selection, part_size: int, preview_first: bool) -> Plan:
    if not isinstance(preview_first, bool):
        raise TypeError("preview_first must be a bool")
    total = remaining = combinations(selection)
    parts = 1
    for size in sorted((len(f.values) for f in selection.fields), reverse=True):
        if remaining <= part_size:
            break
        # If even one value is too big, all children have that same size.
        # Otherwise every group fits, and the next iteration stops.
        remaining //= size
        parts *= _group_count(size, remaining, part_size)
    final_check = parts > 1
    return Plan(
        combinations=total,
        initial_parts=parts,
        min_wait_seconds=minimum_wait(parts, preview_first, final_check=final_check),
        typical_wait_seconds=typical_wait(
            parts, preview_first, final_check=final_check
        ),
        part_size=part_size,
        preview_first=preview_first,
    )


def split(parent: Selection, limit: int | None = None) -> tuple[Selection, ...]:
    """Partition the largest field by sorted ID. Without a limit, bisect it."""
    index = min(
        range(len(parent.fields)),
        key=lambda i: (-len(parent.fields[i].values), parent.fields[i].id),
    )
    field = parent.fields[index]
    size = len(field.values)
    if size < 2:
        return ()
    groups = (
        2 if limit is None else _group_count(size, combinations(parent) // size, limit)
    )
    if groups < 2:
        return ()
    values = sorted(field.values)
    children = []
    start = 0
    for i in range(1, groups + 1):
        # Same contiguous boundaries as R's floor(position * groups / size).
        end = (i * size + groups - 1) // groups
        fields = list(parent.fields)
        fields[index] = replace(field, values=tuple(values[start:end]))
        children.append(replace(parent, fields=tuple(fields)))
        start = end
    return tuple(children)


def verify_split(parent: Selection, children: tuple[Selection, ...]) -> None:
    """Prove exact coverage locally without enumerating combinations."""
    if len(children) < 2 or any(len(c.fields) != len(parent.fields) for c in children):
        raise FedstatError(
            "A split requires at least two children with the same fields."
        )
    changed = [
        i for i, field in enumerate(parent.fields) if field != children[0].fields[i]
    ]
    if len(changed) != 1:
        raise FedstatError("A split must change exactly one field.")
    index = changed[0]
    original = parent.fields[index]
    remaining = dict(original.values)
    for child in children:
        values = child.fields[index].values
        restored = list(child.fields)
        restored[index] = replace(restored[index], values=original.values)
        if not values or replace(child, fields=tuple(restored)) != parent:
            raise FedstatError("Empty split or changed sibling field.")
        for key, label in values:
            if remaining.pop(key, None) != label:
                raise FedstatError(
                    f"Overlapping or unexpected value in {original.title!r}."
                )
    if remaining:
        raise FedstatError(f"Split omitted values of {original.title!r}.")
