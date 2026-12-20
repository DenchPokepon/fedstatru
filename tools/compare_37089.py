"""Compare the saved R baseline offline. FEDSTAT_LIVE=1 also runs one fetch."""

import json
import os
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

import fedstatru
from fedstatru.sdmx import _numeric_values

OUT = Path(".tmp/37089")


def compare(frame: pl.DataFrame, mode: str) -> None:
    data = json.loads((OUT / f"{mode}.json").read_text(encoding="utf-8"))
    dtype = pl.Float64 if mode == "numeric" else pl.String
    expected = pl.DataFrame(data, schema_overrides={"ObsValue": dtype})
    assert set(frame.columns) == set(expected.columns)
    expected = expected.select(frame.columns)
    keys = sorted(c for c in data if c != "ObsValue" and f"{c}_code" not in data)
    assert_frame_equal(frame.sort(keys), expected.sort(keys), check_exact=True)
    print(mode, "matches R", frame.sort(keys).select(*keys, "ObsValue").rows())


if __name__ == "__main__":
    for mode in ("raw", "numeric"):
        compare(
            fedstatru.read_sdmx(OUT / "baseline.xml", values=mode, indicator_id=37089),
            mode,
        )
    if os.getenv("FEDSTAT_LIVE") == "1":
        filters = json.loads((OUT / "filters.json").read_text(encoding="utf-8"))
        raw = fedstatru.fetch(
            37089,
            filters,
            values="raw",
            part_size=2,
            http=fedstatru.HttpOptions(timeout=90),
            time_limit=300,
            progress=True,
        )
        compare(raw, "raw")
        compare(_numeric_values(raw), "numeric")
