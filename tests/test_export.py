from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qsl

import polars as pl
import pytest

import fedstatru
from fedstatru import _export, _http, _partition, sdmx
from fedstatru.indicator import _page_data, _parse_page

FIXTURES = Path(__file__).parent / "fixtures"
HTML = (FIXTURES / "indicator.html").read_text(encoding="utf-8")
PAGE = _parse_page("31074", HTML)
SELECTED = PAGE.select({"Year": "2024", "Area": "*"})


@pytest.fixture(autouse=True)
def no_live_requests(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Offline checks must not open a Fedstat session")

    monkeypatch.setattr(_http, "client", deny)


def test_token_scope_form_encoding_and_repeated_keys():
    page, token = _page_data("31074", HTML)
    assert token == ("downloadToken", "fixture-token")
    assert token[1] not in repr(page)
    assert _page_data("31074", HTML.replace("downloadTokenHolder", "other"))[1] is None
    body = _export.form(SELECTED, ("downloadToken", "one&two=three"))
    assert body.startswith(
        b"title=Example%20indicator&struts.token.name=downloadToken"
        b"&downloadToken=one%26two%3Dthree&id=31074&"
    )
    pairs = [
        ("lineObjectIds", "0"),
        ("columnObjectIds", "1"),
        ("lineObjectIds", "2"),
        ("selectedFilterIds", "0_31074"),
        ("selectedFilterIds", "1_2024"),
        ("selectedFilterIds", "2_1"),
        ("selectedFilterIds", "2_2"),
    ]
    assert parse_qsl(body.decode())[4:] == pairs
    assert parse_qsl(_export.form(SELECTED).decode()) == pairs
    hidden = _parse_page(
        "31074", HTML.replace("filterObjectIds: [0]", "filterObjectIds: []")
    )
    selection = hidden.select({"Year": "2024", "Area": "*"})
    assert b"filterObjectIds=0" in _export.form(selection, token)
    assert parse_qsl(_export.form(selection).decode()) == pairs


def test_bind_ids_without_expanding_or_repairing_a_frozen_selection():
    more = HTML.replace(
        "2: {title: 'Second'}", "2: {title: 'Second'}, 3: {title: 'Third'}"
    )
    assert _export.bind(SELECTED, _parse_page("31074", more), frozen=True) == SELECTED
    renamed = _parse_page("31074", more.replace("First", "Renamed"))
    current = _export.bind(SELECTED, renamed, frozen=False)
    assert current.fields[2].values == (("1", "Renamed"), ("2", "Second"))
    with pytest.raises(fedstatru.MetadataChanged, match="Labels"):
        _export.bind(SELECTED, renamed, frozen=True)
    with pytest.raises(fedstatru.MetadataChanged, match="Labels"):
        _export.bind(
            SELECTED, _parse_page("31074", HTML.replace("Year", "Years")), frozen=True
        )


@pytest.mark.parametrize("frozen", [False, True])
def test_missing_id_or_changed_field_set_never_shrinks(frozen):
    missing = _parse_page("31074", HTML.replace(", 2: {title: 'Second'}", ""))
    with pytest.raises(fedstatru.MetadataChanged, match="Area"):
        _export.bind(SELECTED, missing, frozen=frozen)
    incomplete = replace(SELECTED, fields=SELECTED.fields[:-1])
    with pytest.raises(fedstatru.MetadataChanged, match="field set"):
        _export.bind(incomplete, PAGE, frozen=frozen)


def test_bind_allows_page_date_changes_when_ids_and_labels_match():
    later = replace(PAGE, updated=date(2026, 12, 18))
    assert _export.bind(SELECTED, later, frozen=True) == SELECTED
    assert _export.bind(SELECTED, PAGE, frozen=True) == SELECTED


def test_guard_counts_full_product_before_preview_or_export():
    assert _partition.check_size(SELECTED, 2) == 2
    with pytest.raises(fedstatru.InvalidSelection, match="single-export"):
        _partition.check_size(SELECTED, 1)
    with pytest.raises(fedstatru.InvalidSelection, match="100,000"):
        fedstatru.fetch(SELECTED, part_size=100_001)
    fields = tuple(
        replace(f, values=tuple((str(i), str(i)) for i in range(n)))
        for f, n in zip(SELECTED.fields, (1, 250, 201))
    )
    large = replace(SELECTED, fields=fields)
    with pytest.raises(fedstatru.InvalidSelection, match="50,250"):
        _partition.check_size(large, 50_000)
    with pytest.warns(UserWarning, match="heavy"):
        assert _partition.check_size(large, 100_000) == 50_250


@pytest.mark.parametrize(
    "content",
    [
        b"{}",
        b'{"results":[]}',
        b'{"results":[], "__count":false}',
        b'{"results":null,"__count":0}',
        b'{"results":[],"__count":0,"error":"failed"}',
        b'{"results":[],"__count":1}',
        b'{"results":[1],"__count":0}',
        b'{"results":[],"__count":1,"__count":0}',
    ],
)
def test_ambiguous_preview_never_confirms_empty(content):
    with pytest.raises(fedstatru.ServiceError, match="preview"):
        _export.preview_empty(content)


def test_only_explicit_zero_establishes_empty():
    assert _export.preview_empty(b'{"results":[],"__count":0}')
    assert _export.preview_empty(b'{"__count":"0","results":[]}')
    assert not _export.preview_empty(b'{"results":[{}],"__count":1}')


def test_rejected_token_access_refusal_and_outages_are_distinct():
    with pytest.raises(_export.RefreshRequired, match="token") as error:
        _export._check_response(
            _http.Payload(200, "text/html", b"<html>CSRF private</html>")
        )
    assert "private" not in str(error.value)
    with pytest.raises(fedstatru.ServiceError, match="refused") as error:
        _http.reject(403)
    assert type(error.value) is fedstatru.ServiceError
    for status in (429, 503, 504):
        with pytest.raises(_http.TemporaryFailure):
            _http.reject(status)


def test_actual_export_labels_are_checked_without_equating_website_ids_and_codes():
    frame, titles = sdmx._read(FIXTURES / "generic.xml", "31074", "raw")
    assert frame["AREA_code"][0] == "001"
    _export._check_labels(frame, titles, PAGE.select(PAGE.defaults), PAGE)
    other = PAGE.select({"Year": "*", "Area": "Second"})
    with pytest.raises(fedstatru.MetadataChanged, match="Area"):
        _export._check_labels(frame, titles, other, PAGE)
    russian = _parse_page("31074", HTML.replace("Year", "Год"))
    with pytest.raises(fedstatru.MetadataChanged, match="Год"):
        _export._check_labels(frame, titles, russian.select(russian.defaults), russian)


def test_sparse_and_nonstandard_years_are_not_guessed():
    page = _parse_page("31074", HTML.replace("Year", "Год"))
    selection = page.select({"Год": "*", "Area": "First"})
    report = Mock()
    frame = pl.DataFrame({"Time": [" 2024 "]})
    for data in (frame.clear(), frame):
        _export._check_labels(data, {}, selection, page, report)
    report.assert_not_called()
    _export._check_labels(
        pl.DataFrame({"Time": ["2024-Q1"]}), {}, selection, page, report
    )
    report.assert_called_once_with("inconclusive_labels", fields=1)
    report.reset_mock()
    fiscal = _parse_page(
        "31074", HTML.replace("Year", "Год").replace("'2024'", "'2023/24'")
    )
    _export._check_labels(frame, {}, fiscal.select(fiscal.defaults), fiscal, report)
    report.assert_called_once_with("inconclusive_labels", fields=1)


@pytest.mark.parametrize(
    "column, title", [("PERIOD", "Период"), ("EI", "Единица измерения")]
)
def test_known_unselected_attributes_still_fail(column, title):
    page = _parse_page("31074", HTML.replace("Year", "Год").replace("Area", title))
    frame = pl.DataFrame({"Time": ["2024"], column: ["Second"]})
    with pytest.raises(fedstatru.MetadataChanged, match=title):
        _export._check_labels(frame, {}, page.select(page.defaults), page)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"part_size": 0},
        {"max_attempts": True},
        {"time_limit": float("inf")},
        {"time_limit": -1},
        {"values": "string"},
        {"preview_first": 1},
        {"filters": {}},
    ],
)
def test_invalid_options_fail_before_http(kwargs):
    with pytest.raises((ValueError, TypeError)):
        fedstatru.fetch(SELECTED, **kwargs)
    with pytest.raises(TypeError, match="Selection"):
        fedstatru.fetch(PAGE)
