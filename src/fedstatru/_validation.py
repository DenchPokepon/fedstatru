"""Verify observation keys and labels across the parts of a selection."""

from collections.abc import Callable, Iterable

import polars as pl

from ._checkpoint import Checkpoint
from .errors import MetadataChanged
from .sdmx import SDMXError, _numeric_values, _result_columns


class SchemaMismatch(SDMXError):
    """Nonempty parts cannot be combined without changing their columns."""


class _PartSchema:
    """Keep only the first nonempty part's ID and unordered column types."""

    def __init__(self):
        self.reference = None
        self.columns = {}

    def check(self, part_id: str, frame: pl.DataFrame) -> None:
        if frame.is_empty():
            return
        current = dict(frame.schema)
        if self.reference is None:
            self.reference = part_id
            self.columns = current
            return
        expected = self.columns
        if current == expected:
            return
        shared = expected.keys() & current.keys()
        changed = {name for name in shared if expected[name] != current[name]}
        differences = []
        for kind, names in (
            ("missing", expected.keys() - current.keys()),
            ("extra", current.keys() - expected.keys()),
            ("changed types", changed),
        ):
            if names:
                differences.append(f"{kind} {sorted(names)}")
        raise SchemaMismatch(
            f"Inconsistent schemas. Part {part_id} differs from reference part "
            f"{self.reference}: {', '.join(differences)}. Report the indicator ID "
            "and diagnostic log after inspecting it. If practical, narrow the "
            "selection to one export."
        )


def _validate(job: Checkpoint, *, numeric=False, only=None, progress=None) -> int:
    """Read verified parts one by one and reopen only possible conflicts."""
    parts = {key: part for key, part in job.leaves() if only is None or key in only}

    def read(key):
        return job.read_part(key, parts[key], progress=progress)

    return _validate_parts(parts, read, numeric=numeric)


def _fingerprints(keys: pl.DataFrame) -> pl.Series:
    return keys.hash_rows()


def _matching_rows(hashes: pl.Series, candidates: pl.Series) -> pl.Series:
    """Keep UInt64 values in Polars, including values above signed Int64."""
    positions = pl.select(pl.lit(candidates).search_sorted(pl.lit(hashes))).to_series()
    return candidates.gather(positions.clip(upper_bound=len(candidates) - 1)) == hashes


def _check_repeats(hashes, columns, read):
    ordered = pl.concat(list(hashes.values()), rechunk=False).sort()
    repeats = ordered[1:] == ordered[:-1]
    if not repeats.any():
        return
    candidates = ordered[1:].filter(repeats)
    del ordered, repeats

    # Compare only keys sharing a fingerprint. Keep full tuples for at most
    # one part, even if a whole export was inadvertently returned twice.
    previous = {}
    for key, vector in hashes.items():
        mask = _matching_rows(vector, candidates)
        if not mask.any():
            continue
        seen = set()
        for row in read(key).select(columns).filter(mask).iter_rows():
            if row in seen:
                raise SDMXError(f"Duplicate observation keys within part {key}.")
            seen.add(row)
        current = vector.filter(mask).sort()
        for other, prior in previous.items():
            overlap = _matching_rows(prior, current)
            if overlap.any() and any(
                row in seen
                for row in read(other).select(columns).filter(overlap).iter_rows()
            ):
                raise SDMXError(
                    f"Duplicate observation keys in parts {other} and {key}."
                )
        previous[key] = vector


def _validate_parts(
    parts: Iterable[str], read: Callable[[str], pl.DataFrame], *, numeric=False
) -> int:
    schema = _PartSchema()
    columns: list[str] = []
    labels: dict[str, dict[str | None, str | None]] = {}
    hashes = {}
    rows = 0
    for part_id in parts:
        frame = read(part_id)
        if frame.is_empty():
            continue
        schema.check(part_id, frame)
        if numeric:
            # Downstream projections and filters may skip invalid values.
            _numeric_values(frame)
        if not columns:
            labels = {
                name: {} for name in schema.columns if f"{name}_code" in schema.columns
            }
            columns = [
                name
                for name in schema.columns
                if name != "ObsValue" and name not in labels
            ]
        for name, mapping in labels.items():
            code = f"{name}_code"
            for key, value in frame.select(code, name).unique().iter_rows():
                if mapping.setdefault(key, value) != value:
                    raise MetadataChanged(f"Conflicting labels for {code}.")
        rows += frame.height
        if not columns:
            raise SDMXError(f"Missing observation keys in part {part_id}.")
        hashes[part_id] = _fingerprints(frame.select(columns))
        del frame
    if rows >= 2:
        _check_repeats(hashes, columns, read)
    return rows


def _combine(job: Checkpoint) -> pl.DataFrame:
    """Keep verified frames in memory only for fetch() and collect()."""
    frames = {key: job.read_part(key, part) for key, part in job.leaves()}
    frame = _combine_frames(frames)
    return frame.select(_result_columns(frame.columns))


def _empty_result() -> pl.DataFrame:
    return pl.DataFrame(schema={"Time": pl.String, "ObsValue": pl.String})


def _combine_frames(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    if not _validate_parts(frames, frames.__getitem__):
        return _empty_result()
    nonempty = [frame for frame in frames.values() if not frame.is_empty()]
    if len(nonempty) == 1:
        return nonempty[0]
    columns = nonempty[0].columns
    return pl.concat([frame.select(columns) for frame in nonempty])
