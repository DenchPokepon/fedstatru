from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from urllib.parse import parse_qs

import polars as pl
import pytest

import fedstatru
from fedstatru import _http, _single, sdmx
from fedstatru._partition import combinations
from fedstatru.indicator import _page_data

FIXTURES = Path(__file__).parent / "fixtures"
HTML = (FIXTURES / "indicator.html").read_text(encoding="utf-8")
PAGE, TOKEN = _page_data("31074", HTML)
XML = (FIXTURES / "generic.xml").read_bytes()
XLS = (FIXTURES / "fedstat-37089.xls").read_bytes()


def test_dictionary_includes_unobserved_codes_and_keeps_strings():
    xml = XML.replace(
        b"</structure:CodeList>",
        b'<structure:Code value="009">'
        b"<structure:Description>Ninth</structure:Description></structure:Code>"
        b"</structure:CodeList>",
    )
    codes, _ = sdmx._read(xml.replace(b"123,4", b"..."), "31074", "dictionary")
    assert codes.columns == ["column", "title", "code", "label"]
    assert codes.dtypes == [pl.String] * 4
    assert codes.rows() == [
        ("AREA", "Area", "001", "First"),
        ("AREA", "Area", "009", "Ninth"),
    ]
    with pytest.raises(fedstatru.SDMXError, match="indicator"):
        sdmx._read(xml, "37089", "dictionary")
    with pytest.raises(fedstatru.TruncatedExport):
        sdmx._read(xml.replace(b"false", b"true"), "31074", "dictionary")


def large_page(n, m):
    fields = [PAGE._fields[0]]
    checked = set()
    for field, count in zip(PAGE._fields[1:], (n, m)):
        values = tuple((str(i), str(i)) for i in range(count))
        fields.append(replace(field, values=values))
        checked.update((field.id, key) for key, _ in values)
    return replace(PAGE, _fields=tuple(fields), _checked=frozenset(checked))


def test_samples_start_with_checked_ids_and_bound_every_candidate():
    html = HTML.replace("title: 'Second'", "title: 'Second', checked: true")
    page, _ = _page_data("31074", html)
    assert next(_single._samples(page, 5)) == page.select(
        {"Year": "2024", "Area": "Second"}
    )
    samples = list(_single._samples(large_page(101, 81), 5))
    assert [len(f.values) for f in samples[0].fields] == [1, 51, 81]
    assert 1 < len(samples) <= 5
    assert all(0 < combinations(s) <= 5000 for s in samples)
    assert len(samples) == len(set(samples))


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(_http, "client", lambda options: nullcontext())
    monkeypatch.setattr(_single, "_get_page", lambda *a, **kw: (PAGE, TOKEN))
    monkeypatch.setattr(
        _http, "request", lambda *a, **kw: pytest.fail("Unexpected HTTP")
    )


@pytest.mark.parametrize("excel", [False, True])
def test_oversized_explicit_selection_fails_before_any_post(
    local, monkeypatch, tmp_path, excel
):
    page = large_page(101, 1000 if excel else 50)
    monkeypatch.setattr(_single, "_get_page", lambda *a, **kw: (page, TOKEN))
    selected = page.select({"Year": "*", "Area": "*"})
    if excel:
        with pytest.raises(fedstatru.InvalidSelection, match="download"):
            fedstatru.export_excel(
                selected, path=tmp_path / "large.xls", preview_first=True
            )
    else:
        with pytest.raises(fedstatru.InvalidSelection, match="5,000"):
            fedstatru.codes(selected, preview_first=True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("excel", [False, True])
def test_local_validation_after_last_transfer_can_finish(
    local, monkeypatch, tmp_path, excel
):
    def received(*args, **kwargs):
        def unexpected(*args):
            pytest.fail("deadline checked after last transfer")

        monkeypatch.setattr(_http, "remaining", unexpected)
        return _http.Payload(200, "", XLS if excel else XML)

    monkeypatch.setattr(_single, "request_file", received)
    if excel:
        path = tmp_path / "data.xls"
        assert (
            fedstatru.export_excel(31074, PAGE.defaults, path=path).read_bytes() == XLS
        )
    else:
        assert fedstatru.codes(31074).height == 1


def test_dictionary_only_chooses_another_sample_in_auto_mode(local, monkeypatch):
    sizes = []

    def sample(session, selection, *args, **kwargs):
        sizes.append(combinations(selection))
        return _http.Payload(200, "", XML) if sizes[-1] == 4 else None

    monkeypatch.setattr(_single, "request_file", sample)
    assert fedstatru.codes(31074).rows() == [("AREA", "Area", "001", "First")]
    assert sizes == [1, 4]
    sizes.clear()
    with pytest.raises(fedstatru.ServiceError, match="No data"):
        fedstatru.codes(31074, PAGE.defaults)
    assert sizes == [1]


def test_dictionary_retries_count_toward_total_sample_limit(local, monkeypatch):
    samples = []

    def attempt(session, selection, *args, **kwargs):
        samples.append(selection)
        if len(samples) == 1:
            raise _http.TemporaryFailure("interrupted")

    monkeypatch.setattr(_single, "request_file", attempt)
    monkeypatch.setattr(_http, "pause", lambda *args: None)
    with pytest.raises(fedstatru.ServiceError, match="No data"):
        fedstatru.codes(31074, max_attempts=2)
    assert samples == [PAGE.select(PAGE.defaults)] * 2


def test_excel_saves_one_native_file_unchanged(local, monkeypatch, tmp_path):
    target = tmp_path / "nested" / "selection.xls"
    calls = []

    def transfer(session, method, url, **kwargs):
        calls.append((method, url, kwargs["content"]))
        return _http.Payload(200, "application/vnd.ms-excel", XLS)

    monkeypatch.setattr(_http, "request", transfer)
    selected = PAGE.select(PAGE.defaults)
    assert fedstatru.export_excel(selected, path=target) == target
    assert len(calls) == 1
    method, url, body = calls[0]
    assert method == "POST" and url.endswith("downloadData.do?format=excel")
    assert b"selectedFilterIds=1_2024" in body
    assert target.read_bytes() == XLS


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"<html>error</html>",
        XML,
        bytes.fromhex("d0cf11e0a1b11ae1") + bytes(4096),
        XLS[:-1],
        XLS[:-512],
        XLS.replace("Workbook".encode("utf-16-le"), bytes(16)),
        XLS.replace(bytes.fromhex("0908100000061000"), bytes(8)),
        # Damage only Данные, leaving the Паспорт worksheet intact.
        XLS.replace(bytes.fromhex("0908100000061000"), bytes(8), 1),
        # Shift the first BOUNDSHEET pointer by one byte, keeping both headers.
        XLS.replace(
            bytes.fromhex("8500140045150000"), bytes.fromhex("8500140046150000"), 1
        ),
    ],
    ids=[
        "empty",
        "html",
        "xml",
        "signature-only",
        "truncated",
        "missing-fat",
        "no-workbook",
        "no-sheet",
        "damaged-data-sheet",
        "misdirected-boundsheet",
    ],
)
def test_invalid_workbook_does_not_replace_target(
    local, monkeypatch, tmp_path, content
):
    target = tmp_path / "existing.xls"
    target.write_bytes(b"keep")
    monkeypatch.setattr(
        _single, "request_file", lambda *a, **kw: _http.Payload(200, "", content)
    )
    with pytest.raises(fedstatru.ServiceError, match="workbook"):
        fedstatru.export_excel(31074, PAGE.defaults, path=target)
    assert target.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [target]


def test_excel_placements_survive_renewal_and_only_affect_excel(
    local, monkeypatch, tmp_path
):
    selected = PAGE.select(PAGE.defaults)
    placements = {"0": "columnObjectIds", "1": "lineObjectIds", "2": "filterObjectIds"}
    moved = replace(
        selected,
        fields=tuple(replace(f, layout=placements[f.id]) for f in selected.fields),
    )
    target = tmp_path / "moved.xls"
    calls = []

    def post(session, method, url, **kw):
        calls.append(parse_qs(kw["content"].decode()))
        if "dataGrid" in url:
            return _http.Payload(200, "application/json", b'{"results":[{}]}')
        if len(calls) == 2:
            return _http.Payload(403, "text/html", b"Invalid token")
        if "excel" in url:
            return _http.Payload(200, "application/vnd.ms-excel", XLS)
        return _http.Payload(200, "text/xml", XML)

    monkeypatch.setattr(_http, "request", post)
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    monkeypatch.setattr(
        _single,
        "_get_page",
        lambda *a, **kw: (PAGE, ("key", "renewed")) if calls else (PAGE, TOKEN),
    )
    fedstatru.export_excel(moved, path=target, preview_first=True)
    assert len(calls) == 4 and target.read_bytes() == XLS
    assert calls[0] == calls[2]
    assert calls[0]["lineObjectIds"] == ["1", "2"]
    assert calls[0]["columnObjectIds"] == ["0"] and "filterObjectIds" not in calls[0]
    for body in calls[1::2]:
        assert all(body[layout] == [key] for key, layout in placements.items())
    assert calls[1]["downloadToken"] == [TOKEN[1]] and calls[3]["key"] == ["renewed"]
    fedstatru.codes(moved)
    fedstatru.export_excel(31074, PAGE.defaults, path=target)
    for body in calls[4:]:
        assert body["lineObjectIds"] == ["0", "2"]
        assert body["columnObjectIds"] == ["1"]
        assert "filterObjectIds" not in body
    assert all(
        body["selectedFilterIds"] == ["0_31074", "1_2024", "2_1"] for body in calls
    )


@pytest.mark.parametrize("index", [0, 1])
def test_invalid_excel_layout_fails_before_apply(local, tmp_path, index):
    selection = PAGE.select(PAGE.defaults)
    fields = list(selection.fields)
    fields[index] = replace(fields[index], layout="selectedFilterIds")
    with pytest.raises(fedstatru.InvalidSelection, match="layout"):
        fedstatru.export_excel(
            replace(selection, fields=tuple(fields)),
            path=tmp_path / "test.xls",
            preview_first=True,
        )


@pytest.mark.parametrize("excel", [True, False])
def test_repeated_ambiguous_single_export_never_splits(
    local, monkeypatch, tmp_path, excel
):
    calls = []

    def post(*a, **kw):
        calls.append(kw["content"])
        return _http.Payload(200, "text/html", b"<html>")

    monkeypatch.setattr(_http, "request", post)
    monkeypatch.setattr(_http, "pause", lambda *_: None)
    selection = PAGE.select({"Year": "*", "Area": "*"})
    with pytest.raises(fedstatru.ServiceError, match="HTML"):
        if excel:
            fedstatru.export_excel(selection, path=tmp_path / "test.xls")
        else:
            fedstatru.codes(selection)
    assert len(calls) == 2 and calls[0] == calls[1]


@pytest.mark.parametrize("limit", [5000, 100000, 250000])
def test_saved_single_boundary_preflight(limit, monkeypatch, tmp_path):
    import warnings
    from unittest.mock import Mock

    path = tmp_path / "sample.xls"

    def invoke(selection):
        if limit == 5000:
            return fedstatru.codes(selection)
        return fedstatru.export_excel(
            selection, path=path, allow_large_requests=limit > 100000
        )

    get = Mock(side_effect=AssertionError("Unexpected GET"))
    monkeypatch.setattr(_single, "_get_page", get)
    monkeypatch.setattr(_http, "client", lambda *a: nullcontext())
    with pytest.raises(fedstatru.InvalidSelection, match="single-export"):
        invoke(
            large_page(limit // 100 + 1, 100).select({"Area": "*", "Year": "*"})
            if limit != 5000
            else large_page(3, 1667).select({"Area": "*", "Year": "*"})
        )
    get.assert_not_called()
    page = large_page(limit // 100, 100)
    monkeypatch.setattr(_single, "_get_page", lambda *a, **k: (page, TOKEN))
    post = Mock(
        return_value=_http.Payload(
            200, "application/octet-stream", XML if limit == 5000 else XLS
        )
    )
    monkeypatch.setattr(_single, "request_file", post)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        invoke(page.select({"Area": "*", "Year": "*"}))
    assert sum("heavy for Fedstat" in str(w.message) for w in caught) == int(
        limit > 50000
    )
    assert post.call_count == 1
