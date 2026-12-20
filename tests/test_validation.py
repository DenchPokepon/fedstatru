"""Exact observation keys under real and deliberately colliding fingerprints."""

from collections import Counter
from itertools import product
from random import Random

import polars as pl
import pytest

import fedstatru
from fedstatru import _validation
from fedstatru._validation import _combine_frames, _validate_parts

HIGH = 2**64 - 1
KEYS = ["area_code", "Time", "PERIOD", "EI", "note"]


def collision(keys):
    return pl.Series([HIGH] * keys.height, dtype=pl.UInt64)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("duplicate", [None, "same", "distant"])
def test_matches_tuple_reference_with_reordered_chunked_inputs(
    monkeypatch, force, duplicate
):
    if force:
        monkeypatch.setattr(_validation, "_fingerprints", collision)
    rows = list(
        product(
            ["01", "1", "2"],
            ["2023", "2024"],
            ["январь", "февраль"],
            ["рубль", "процент"],
            [None, "None", "", "null"],
        )
    )
    Random(31074).shuffle(rows)
    if duplicate:
        rows.insert(1 if duplicate == "same" else len(rows), rows[0])
    frame = pl.DataFrame(
        rows, schema=dict.fromkeys(KEYS, pl.String), orient="row"
    ).with_columns(
        area=pl.col("area_code"), ObsValue=pl.int_range(0, pl.len()).cast(pl.String)
    )
    first = pl.concat([frame.head(7), frame.slice(7, 17)], rechunk=False)
    assert first.n_chunks() > 1
    parts = {
        "1.1": first,
        "1.2": frame[24:48],
        "1.3": frame.clear(),
        "1.4": frame[48:].select(frame.columns[::-1]),
    }
    reference = Counter(
        row for part in parts.values() for row in part.select(KEYS).iter_rows()
    )
    if max(reference.values()) == 1:
        assert _combine_frames(parts).height == len(reference)
    else:
        message = r"within part 1\.1" if duplicate == "same" else r"parts 1\.1 and 1\.4"
        with pytest.raises(fedstatru.SDMXError, match=message):
            _combine_frames(parts)


def test_only_candidate_parts_are_reread(monkeypatch):
    parts = {
        str(i): pl.DataFrame({"Time": [str(i)], "ObsValue": ["1"]}) for i in range(6)
    }
    calls = Counter()

    def read(key):
        calls[key] += 1
        return parts[key]

    def fingerprint(keys):
        value = [0, HIGH, 2**63, 2**63 + 1, HIGH, 1][int(keys.item())]
        return pl.Series([value], dtype=pl.UInt64)

    monkeypatch.setattr(_validation, "_fingerprints", fingerprint)
    assert _validate_parts(parts, read) == 6
    assert {key for key, count in calls.items() if count > 1} == {"1", "4"}


def test_unsigned_candidate_search_matches_exact_membership():
    rng = Random(37089)
    values = [0, 2**63 - 1, 2**63, 2**63 + 1, HIGH] + [
        rng.getrandbits(64) for _ in range(500)
    ]
    hashes = pl.Series(values, dtype=pl.UInt64)
    for selected in ([0], [HIGH], [2**63, 2**63], values[1::3]):
        candidates = pl.Series(sorted(selected), dtype=pl.UInt64)
        expected = set(selected)
        assert _validation._matching_rows(hashes, candidates).to_list() == [
            n in expected for n in values
        ]
