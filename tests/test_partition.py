from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from itertools import product
from math import prod
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qsl

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import fedstatru
from fedstatru import _export, _http
from fedstatru._checkpoint import Checkpoint
from fedstatru._export import PartialExport, RefreshRequired, SmallerExport, form
from fedstatru._partition import (
    combinations,
    plan,
    split,
    suggested_part_size,
    verify_split,
)
from fedstatru._recovery import DEFAULT_RECOVERY_PAUSES, _Recovery, _retry
from fedstatru._validation import _combine_frames, _validate_parts
from fedstatru.fetch import _read_parts
from fedstatru.indicator import _parse_page
from fedstatru.selection import Field

FIXTURES = Path(__file__).parent / "fixtures"
PAGE = _parse_page("31074", (FIXTURES / "indicator.html").read_text(encoding="utf-8"))
ROOT = PAGE.select({"Area": "*", "Year": "*"})
DATA = fedstatru.read_sdmx(FIXTURES / "generic.xml", values="raw")


def _combine(frames):
    return _combine_frames({str(i): frame for i, frame in enumerate(frames)})


def grid(*sizes):
    fields = [ROOT.fields[0]]
    for i, size in enumerate(sizes, 1):
        values = tuple((str(j), f"value {j}") for j in reversed(range(size)))
        fields.append(Field(str(i), f"field {i}", "lineObjectIds", values))
    return fedstatru.Selection("31074", tuple(fields))


def keys(part):
    return product(*(dict(field.values) for field in part.fields))


@pytest.mark.parametrize("failure", ["504", "read_timeout"])
@pytest.mark.parametrize("persistent", [False, True])
def test_export_timeout_guard_stops_subdivision(monkeypatch, failure, persistent):
    sizes, waits = [], []
    recovery = _Recovery(DEFAULT_RECOVERY_PAUSES if persistent else ())
    monkeypatch.setattr(_http, "pause", lambda seconds, *_: waits.append(seconds))

    def timeout(*args, **kwargs):
        raise _http.ReadTimeout("timed out")

    monkeypatch.setattr(_http, "request", timeout)

    def read(part):
        def attempt():
            sizes.append(combinations(part))
            if failure == "504":
                return _export._check_response(
                    _http.Payload(504, "text/plain", b""), is_export=True
                )
            return _export.export(
                None,
                part,
                PAGE,
                ("name", "fixture-token"),
                preview_first=False,
                deadline=deadline,
                progress=False,
            )

        deadline = monotonic() + 600
        return _retry(attempt, 2, deadline, False, recovery=recovery)

    with pytest.raises(fedstatru.ServiceError) as error:
        _read_parts(grid(256), 256, read, persistent=persistent)
    assert type(error.value) is fedstatru.ServiceError
    assert sizes == [256, 256, 128, 128, 64, 64] + ([64] * 3 if persistent else [])
    assert recovery.failures == len(sizes)
    assert all(1 <= wait <= 2 for wait in waits[:3])
    assert waits[3:] == ([60, 120, 240] if persistent else [])


def test_explicit_size_limit_bypasses_timeout_guard():
    recovery = _Recovery(DEFAULT_RECOVERY_PAUSES, failures=6)

    def too_large():
        _export._check_response(_http.Payload(413, "text/plain", b""), is_export=True)

    with pytest.raises(SmallerExport, match="413"):
        _retry(too_large, 2, monotonic() + 1, False, recovery=recovery)
    assert recovery.pauses == 0


def assert_forms(part):
    expected = Counter(f"{f.id}_{key}" for f in part.fields for key, _ in f.values)
    for token in (None, ("downloadToken", "fixture-token")):
        pairs = parse_qsl(form(part, token).decode())
        ids = Counter(value for name, value in pairs if name == "selectedFilterIds")
        assert ids == expected
        assert Counter((k, v) for k, v in pairs if k.endswith("ObjectIds")) == Counter(
            (f.layout, f.id) for f in part.fields
        )


def test_plan_offline_including_first_and_last_waits():
    filters = {"Area": "*", "Year": "*"}
    assert PAGE.plan(filters) == fedstatru.Plan(4, 1, 2, 4, 50_000, False)
    assert PAGE.plan(filters, part_size=2) == fedstatru.Plan(4, 2, 34, 52, 2, False)
    assert PAGE.plan(filters, part_size=2, preview_first=True) == fedstatru.Plan(
        4, 2, 94, 142, 2, True
    )
    rendered = str(PAGE.plan(filters, part_size=2))
    assert "at least 34 s, typically ~52 s" in rendered
    assert "part_size=2" in rendered
    with pytest.raises(fedstatru.InvalidSelection, match="100,000"):
        PAGE.plan(filters, part_size=100_001)
    with pytest.raises(ValueError, match="part_size"):
        PAGE.plan(filters, part_size=0)


@pytest.mark.parametrize("saved", [False, True])
@pytest.mark.parametrize(
    "preview, seconds, typical, duration",
    [
        (False, 331_474, 497_212, "3 d 20 h 4 min 34 s"),
        (True, 662_974, 994_462, "7 d 16 h 9 min 34 s"),
    ],
)
def test_31074_wildcard_refused_before_checkpoint_or_post(
    tmp_path, monkeypatch, saved, preview, seconds, typical, duration
):
    fields = grid(25, 16, 119, 9, 1_105).fields
    page = replace(PAGE, _fields=fields)
    filters = {field.title: "*" for field in fields[1:]}
    estimate = page.plan(filters, preview_first=preview)
    assert estimate == fedstatru.Plan(
        473_382_000, 11_050, seconds, typical, 50_000, preview
    )
    assert duration in str(estimate)
    assert "fetch(): too large" in str(estimate)
    assert "download(): exceeds default max_parts=200" in str(estimate)
    args = (31074, filters)
    if saved:
        path = tmp_path / "selection.json"
        page.select(filters).save(path)
        args = (fedstatru.Selection.load(path),)

    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(
        import_module("fedstatru.fetch"),
        "_get_page",
        lambda *a, **kw: (page, ("k", "v")),
    )
    monkeypatch.setattr(
        _http, "request", lambda *a, **kw: pytest.fail("Unexpected POST")
    )
    directory = tmp_path / "job"
    with pytest.raises(fedstatru.InvalidSelection) as error:
        fedstatru.download(*args, directory=directory, preview_first=preview)
    for detail in (
        "473,382,000 combinations",
        "11,050 initial parts",
        duration,
        "max_parts=200",
        "max_parts=11050",
        "headroom",
        "Narrow",
    ):
        assert detail in str(error.value)
    assert not (directory / "manifest.json").exists()
    assert not list(directory.glob("*.parquet"))


@pytest.mark.parametrize("count", [20, 21, 200, 201])
def test_initial_limits_and_explicit_download_opt_in(count, tmp_path, monkeypatch):
    page = replace(PAGE, _fields=grid(count).fields)
    filters = {"field 1": "*"}
    estimate = page.plan(filters, part_size=1)
    assert ("fetch(): too large" in str(estimate)) == (count > 20)
    assert ("download(): exceeds default max_parts=200" in str(estimate)) == (
        count > 200
    )
    if count == 200:
        assert "1 h 39 min 34 s" in str(estimate)
        assert "2 h 29 min 22 s" in str(estimate)

    engine = import_module("fedstatru.fetch")
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", lambda *a, **kw: (page, ("k", "v")))

    # Stop at the first allowed export, without writing hundreds of parts.
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(engine, "export", stop)
    with pytest.raises(
        fedstatru.InvalidSelection if count > 20 else KeyboardInterrupt
    ) as result:
        fedstatru.fetch(31074, filters, part_size=1)
    if count > 20:
        assert not result.value.retryable
        assert str(estimate).splitlines()[0] in str(result.value)
        assert "fetch()" in str(result.value)
    if count > 200:
        with pytest.raises(fedstatru.InvalidSelection, match="max_parts=200"):
            fedstatru.download(
                31074,
                filters,
                directory=tmp_path,
                part_size=1,
            )
        assert not (tmp_path / "manifest.json").exists()
    options = {"max_parts": count} if count > 200 else {}
    with pytest.raises(KeyboardInterrupt):
        fedstatru.download(31074, filters, directory=tmp_path, part_size=1, **options)


@pytest.mark.parametrize("limit", [20, 200])
@pytest.mark.parametrize("overflow", [False, True])
def test_transient_split_counts_empty_and_pending_leaves(
    limit, overflow, tmp_path, monkeypatch
):
    initial = limit if overflow else limit - 1
    page = replace(PAGE, _fields=grid(2 * initial).fields)
    engine = import_module("fedstatru.fetch")
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    monkeypatch.setattr(engine, "_get_page", lambda *a, **kw: (page, ("k", "v")))
    calls = []

    def read(session, part, *args, **kwargs):
        calls.append(combinations(part))
        if len(calls) == 1:
            return DATA.clear()
        if len(calls) > 3:
            raise KeyboardInterrupt
        raise _export.ExportTimeout("gateway", http_status=504)

    monkeypatch.setattr(engine, "export", read)
    args = (31074, {"field 1": "*"})
    with pytest.raises(
        fedstatru.ServiceError if overflow else KeyboardInterrupt
    ) as caught:
        if limit == 20:
            fedstatru.fetch(*args, part_size=2)
        else:
            fedstatru.download(*args, part_size=2, directory=tmp_path)
    if overflow:
        assert calls == [2, 2, 2]
        assert caught.value.retryable and caught.value.http_status == 504
        assert f"{limit + 1} parts" in str(caught.value)
        if limit == 20:
            assert "starts fresh" in str(caught.value) and "download(" in str(
                caught.value
            )
    else:
        assert calls == [2, 2, 2, 1]
    if limit == 200:
        parts = Checkpoint.open(tmp_path).parts
        assert parts["1.1"]["rows"] == 0
        assert parts["1.2"]["status"] == ("pending" if overflow else "split")


def test_excessive_part_count_rejected_before_first_export():
    root = grid(*([100] * 12))
    estimate = plan(root, 1, False)
    assert estimate.combinations == estimate.initial_parts == 10**24
    with pytest.raises(fedstatru.InvalidSelection, match="download"):
        _read_parts(root, 1, lambda part: pytest.fail("unexpected export"))


@pytest.mark.parametrize(
    "preview, budget, elapsed, expected",
    [(False, 600, 0, 727), (False, 730, 3, 727), (True, 1491, 0, 1492)],
)
def test_fetch_checks_remaining_pacing_before_any_post(
    preview, budget, elapsed, expected, monkeypatch
):
    page = replace(PAGE, _fields=grid(17).fields)
    assert page.plan({"field 1": "*"}, part_size=1).min_wait_seconds == 484
    assert page.plan({"field 1": "*"}, part_size=1).typical_wait_seconds == 727
    engine = import_module("fedstatru.fetch")
    now = 100

    def discover(*args, **kwargs):
        nonlocal now
        now += elapsed
        return page, ("k", "v")

    monkeypatch.setattr(engine.time, "monotonic", lambda: now)
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", discover)
    monkeypatch.setattr(engine, "export", lambda *a, **kw: pytest.fail("POST"))
    with pytest.raises(fedstatru.InvalidSelection) as error:
        fedstatru.fetch(
            31074,
            {"field 1": "*"},
            part_size=1,
            time_limit=budget,
            preview_first=preview,
        )
    assert not error.value.retryable
    for text in (
        "17 parts",
        f"{expected} s",
        f"{budget - elapsed}.0 s remaining",
        "time_limit",
        'directory="data/my-job"',
    ):
        assert text in str(error.value)


@pytest.mark.parametrize("parts, budget", [(1, 4), (17, 1496)])
def test_fetch_exempts_single_part_and_counts_discovery_once(
    parts, budget, monkeypatch
):
    page = replace(PAGE, _fields=grid(parts).fields)
    engine = import_module("fedstatru.fetch")
    now = 100

    def discover(*args, **kwargs):
        nonlocal now
        now += 3
        return page, ("k", "v")

    def stop(*args, **kwargs):
        raise fedstatru.TimeLimitExceeded("actual timeout")

    monkeypatch.setattr(engine.time, "monotonic", lambda: now)
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(engine, "_get_page", discover)
    monkeypatch.setattr(engine, "export", stop)
    with pytest.raises(fedstatru.TimeLimitExceeded, match="actual timeout") as error:
        fedstatru.fetch(
            31074, {"field 1": "*"}, part_size=1, time_limit=budget, preview_first=True
        )
    assert error.value.retryable


@pytest.mark.parametrize("initial", [19, 20])
def test_fetch_limit_counts_adaptive_and_saved_empty_parts(initial, tmp_path):
    attempts = 0
    root = grid(initial * 2)
    job = Checkpoint.start(tmp_path, {"selection": root._to_dict()}, root, None, 2)

    def read(part):
        nonlocal attempts
        attempts += 1
        if attempts == initial:
            raise SmallerExport("HTTP 413")
        return DATA.clear()

    if initial == 19:
        _read_parts(root, 2, read, checkpoint=job)
        assert attempts == 21
        assert len(list(job.leaves())) == 20
    else:
        with pytest.raises(
            fedstatru.InvalidSelection, match="21 parts.*download"
        ) as error:
            _read_parts(root, 2, read, checkpoint=job)
        assert not error.value.retryable
        assert attempts == 20
        assert Checkpoint.open(tmp_path).parts["1.20"] == {"status": "pending"}


@pytest.mark.parametrize(
    ("sizes", "limit"),
    [((1,), 1), ((5, 3), 7), ((7, 4, 2), 5), ((5, 3, 2), 1), ((3, 3), 4), ((13, 2), 7)],
)
def test_planned_forms_cover_every_combination_once_even_for_empty_parts(sizes, limit):
    root = grid(*sizes)
    actual = Counter()

    def inspect(part):
        assert 0 < combinations(part) <= limit
        assert_forms(part)
        actual.update(keys(part))
        return DATA.clear()

    frames = _read_parts(root, limit, inspect, persistent=True)
    assert len(frames) == plan(root, limit, False).initial_parts
    assert actual == Counter(keys(root))
    assert len(actual) == prod(sizes)
    assert_frame_equal(_combine(frames), DATA.clear().select("Time", "ObsValue"))


@pytest.mark.parametrize(
    "first, second, expected",
    [
        (50_000, 32_000, 10_000),
        (156, 84, 20),
        (3, 2, 1),
        (39, 90, 10),
        (40, 90, 20),
        (99, 120, 20),
        (100, 100, 50),
        (200, 201, 100),
    ],
)
def test_r_smaller_part_suggestion(first, second, expected):
    assert suggested_part_size(first, second) == expected


def test_balanced_r_boundaries_and_stable_ties():
    parts = split(grid(10, 2), 6)
    assert [list(dict(p.fields[1].values)) for p in parts] == [
        ["0", "1", "2"],
        ["3", "4"],
        ["5", "6", "7"],
        ["8", "9"],
    ]
    assert [list(dict(p.fields[1].values)) for p in split(grid(3, 3))] == [
        ["0", "1"],
        ["2"],
    ]
    assert split(grid(1, 1)) == ()


def test_manifest_v1_replays_exact_child_ids_and_boundaries(tmp_path):
    # Tie 10 vs 2 and deliberately unsorted IDs distinguish lexical from numeric order.
    values = tuple((key, key) for key in ("2", "10", "4", "3", "1"))
    fields = tuple(Field(k, k, "lineObjectIds", values) for k in ("2", "10"))
    root = fedstatru.Selection("31074", (ROOT.fields[0], *fields))
    job = Checkpoint.start(tmp_path, {"selection": root._to_dict()}, root, None, 10)
    job.record_split("1", 10, 3)
    job.record_split("1.1", None, 2)
    saved = Checkpoint.open(tmp_path)
    assert saved.data["version"] == 1
    assert [
        (key, *[list(dict(f.values)) for f in part.fields[1:]])
        for key, part in saved.leaves()
    ] == [
        ("1.1.1", ["1", "10", "2"], ["1", "10"]),
        ("1.1.2", ["3", "4"], ["1", "10"]),
        ("1.2", ["2", "10", "4", "3", "1"], ["2", "3"]),
        ("1.3", ["2", "10", "4", "3", "1"], ["4"]),
    ]


def test_runtime_split_proof_rejects_overlap_omission_and_sibling_change():
    root = grid(5, 2)
    first, second, last = split(root, 4)
    for bad in [
        (first, first, last),
        (first, second),
        (first, second, replace(last, fields=last.fields[:-1])),
    ]:
        with pytest.raises(fedstatru.FedstatError):
            verify_split(root, bad)
    changed = replace(last.fields[-1], values=last.fields[-1].values[:1])
    with pytest.raises(fedstatru.FedstatError, match="sibling"):
        verify_split(
            root, (first, second, replace(last, fields=(*last.fields[:-1], changed)))
        )


def test_recursively_split_failed_child_keeps_sibling_and_empty_combinations():
    xml = (FIXTURES / "generic.xml").read_bytes().replace(b"false", b"true")
    visited = []
    covered = Counter()

    def inspect(part):
        assert_forms(part)
        visited.append(combinations(part))
        if len(visited) == 1:
            return fedstatru.read_sdmx(xml, values="raw")
        if len(visited) == 2:
            raise SmallerExport("timeout")
        covered.update(keys(part))
        return DATA.clear()

    frames = _read_parts(ROOT, 4, inspect)
    assert visited == [4, 2, 1, 1, 2]
    assert len(frames) == 3
    assert covered == Counter(keys(ROOT))


def test_late_failure_raises_without_returning_partial_data():
    visited = []

    def inspect(part):
        visited.append(part)
        if len(visited) > 1:
            raise fedstatru.ServiceError("outage")
        return DATA.head(1)

    with pytest.raises(fedstatru.ServiceError, match="Part 1.2.*outage"):
        _read_parts(ROOT, 2, inspect)
    assert len(visited) == 2


def test_indivisible_truncation_stops():
    def fail(part):
        raise fedstatru.TruncatedExport("truncated")

    with pytest.raises(fedstatru.TruncatedExport, match="cannot split"):
        _read_parts(grid(1), 1, fail)


def test_cut_off_dataset_and_malformed_data_are_distinct():
    xml = (FIXTURES / "generic.xml").read_bytes()
    with pytest.raises(fedstatru.TruncatedExport, match="incomplete"):
        fedstatru.read_sdmx(xml[:-10])
    for invalid in (
        xml.split(b"<DataSet>")[0],
        xml.replace(b"</DataSet>", b"</Error>"),
    ):
        with pytest.raises(fedstatru.SDMXError) as exc:
            fedstatru.read_sdmx(invalid)
        assert not isinstance(exc.value, fedstatru.TruncatedExport)


@pytest.mark.parametrize(
    "failure",
    [
        _http.TemporaryFailure,
        _http.ReadTimeout,
        _http.InterruptedTransfer,
        RefreshRequired,
        PartialExport,
    ],
)
def test_only_repeated_partial_export_justifies_split_after_retries(
    failure, monkeypatch
):
    waits = []
    monkeypatch.setattr(_http, "pause", lambda seconds, *args: waits.append(seconds))

    def fail():
        raise failure("failure")

    with pytest.raises(fedstatru.ServiceError) as error:
        _retry(fail, 2, monotonic() + 10, False)
    assert len(waits) == 1
    assert isinstance(error.value, SmallerExport) == (failure is PartialExport)


def test_sparse_parts_reorder_columns_and_ignore_empty_schema():
    empty = pl.DataFrame(schema={"ObsValue": pl.String})
    parts = [empty, DATA.head(1), DATA.tail(1).select(DATA.columns[::-1]), empty]
    assert_frame_equal(_combine(parts), DATA)
    assert_frame_equal(
        _combine([empty, DATA.clear()]), DATA.clear().select("Time", "ObsValue")
    )


def test_inconsistent_nonempty_schemas_and_labels_are_rejected():
    with pytest.raises(fedstatru.SDMXError, match="schemas"):
        _combine([DATA.head(1), DATA.tail(1).drop("Time")])
    with pytest.raises(fedstatru.MetadataChanged, match="labels"):
        _combine([DATA.head(1), DATA.tail(1).with_columns(AREA=pl.lit("Other"))])


def test_duplicate_keys_ignore_values_but_keep_period():
    first = DATA.head(1).with_columns(PERIOD=pl.lit("Q1"))
    changed_value = first.with_columns(ObsValue=pl.lit("different"))
    with pytest.raises(fedstatru.SDMXError, match="Duplicate"):
        _combine([first, changed_value])
    assert (
        _combine([first, changed_value.with_columns(PERIOD=pl.lit("Q2"))]).height == 2
    )


def test_keys_remain_exact_across_parts_with_different_string_dictionaries():
    first = DATA.head(1)
    second = first.with_columns(AREA_code=pl.lit("1"), AREA=pl.lit("Other"))
    third = first.with_columns(AREA_code=pl.lit("01"), AREA=pl.lit("Third"))
    assert _combine([first, second, third]).height == 3
    with pytest.raises(fedstatru.SDMXError, match="Duplicate"):
        _combine([first, pl.concat([third, second, first])])


def test_conflicting_labels_within_one_part_are_rejected():
    frame = DATA.with_columns(AREA=pl.Series(["First", None], dtype=pl.String))
    with pytest.raises(fedstatru.MetadataChanged, match="labels"):
        _combine([frame])


@pytest.mark.filterwarnings("error")
def test_validation_across_many_parquet_sized_chunks():
    def part(i):
        return pl.DataFrame(
            {"Time": [str(i)] * 50_000, "ObsValue": ["0"] * 50_000}
        ).with_columns(area=pl.int_range(i * 50_000, (i + 1) * 50_000).cast(pl.String))

    assert _validate_parts(range(10), part) == 500_000
