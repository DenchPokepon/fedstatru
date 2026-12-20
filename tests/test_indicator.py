import ast
import inspect
import json
from datetime import date
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import get_type_hints
from urllib.parse import parse_qsl

import polars as pl
import pytest

import fedstatru
from fedstatru._export import form
from fedstatru.indicator import _Page, _parse_page

HTML = (Path(__file__).parent / "fixtures/indicator.html").read_text(encoding="utf-8")


def test_package_version_and_public_errors():
    assert fedstatru.__version__ == version("fedstatru")
    for error in [
        fedstatru.CheckpointError,
        fedstatru.InvalidSelection,
        fedstatru.ServiceError,
        fedstatru.TimeLimitExceeded,
        fedstatru.MetadataChanged,
        fedstatru.MetadataError,
        fedstatru.SDMXError,
        fedstatru.TruncatedExport,
    ]:
        assert issubclass(error, fedstatru.FedstatError)
        assert error.__name__ in fedstatru.__all__


def test_shortened_field_lists_every_name_with_substring_first():
    html = HTML.replace("Area", "Классификатор территорий (ОКАТО)").replace(
        "left_columns: [2]", "left_columns: [2,3,4,5]"
    )
    html = html.replace(
        "filters: {",
        """filters: {
    3: {title: 'Период', values: {1: {title: 'год'}}},
    4: {title: 'Отрасль', values: {1: {title: 'все'}}},
    5: {title: 'Единица измерения', values: {1: {title: 'рубль'}}},""",
    )
    ind = _parse_page("58701", html.replace("31074", "58701"))
    with pytest.raises(fedstatru.InvalidSelection) as error:
        ind.select({"окато": "*"})
    message = str(error.value)
    assert "Available filters: ['Классификатор территорий (ОКАТО)'" in message
    assert all(f.title in message for f in ind._fields if f.id != "0")
    assert "Показатель" not in message


@pytest.mark.parametrize("query", [" ПрИмоР ", "Примоский край"])
def test_unknown_labels_suggest_russian_matches_without_selecting(query):
    html = HTML.replace("First", "Москва").replace("Second", "Хабаровский край")
    html = html.replace(
        "1: {title: 'Москва'",
        """3: {title: 'Камчатский край'},
        4: {title: 'Краснодарский край'}, 5: {title: 'Приморский край'}, 1: {title: 'Москва'""",
    )
    ind = _parse_page("31074", html)
    with pytest.raises(
        fedstatru.InvalidSelection, match=r"Closest labels: \['Приморский край'"
    ):
        ind.select({"Year": "*", "Area": ["Москва", query]})


def test_integer_years_resolve_to_string_ids_and_preserve_classifier_zeros():
    ind = _parse_page("31074", HTML.replace("Year", "Год").replace("First", "001"))
    assert ind.select({"Год": 2024, "Area": "001"}) == ind.select(ind.defaults)
    filters = {" год ": (2024, 2025), "Area": "001"}
    assert ind.plan(filters).combinations == 2
    assert ind.select(filters) == ind.select({"Год": "*", "Area": "001"})
    assert filters[" год "] == (2024, 2025)


@pytest.mark.parametrize(
    "field, choice",
    [
        ("Год", True),
        ("Год", [2024, False]),
        ("Год", 2024.0),
        ("Area", 1),
        ("Area", [1]),
        ("Year", 2024),
    ],
)
def test_integer_exception_is_limited_to_year_labels(field, choice):
    html = HTML if field == "Year" else HTML.replace("Year", "Год")
    ind = _parse_page("31074", html.replace("First", "1"))
    with pytest.raises(fedstatru.InvalidSelection, match="string labels"):
        ind.select({**ind.defaults, field: choice})


def test_r_fixture_and_default_example():
    ind = _parse_page("31074", HTML)
    assert ind.title == "Example indicator"
    assert ind.updated is None
    assert ind.filters.columns == ["field_id", "field", "value_id", "label", "default"]
    assert ind.filters.dtypes == [
        pl.String,
        pl.String,
        pl.String,
        pl.String,
        pl.Boolean,
    ]
    assert ind.filters.rows() == [
        ("1", "Year", "2024", "2024", False),
        ("1", "Year", "2025", "2025", False),
        ("2", "Area", "1", "First", False),
        ("2", "Area", "2", "Second", False),
    ]
    assert ind.values(" area ").rows() == [
        ("1", "First", False),
        ("2", "Second", False),
    ]
    assert ind.values("Area", "SEC").rows() == [("2", "Second", False)]
    with pytest.raises(fedstatru.InvalidSelection, match="Available filters"):
        ind.values("Missing")
    with pytest.raises(ValueError, match="nonempty"):
        ind.values("Area", "   ")
    assert ind.defaults == {"Year": "2024", "Area": "First"}
    printed = str(ind)
    assert "Updated: unavailable" in printed
    assert "Example indicator" in printed
    pasted = printed[printed.index("filters = ") + len("filters = ") :]
    assert ast.literal_eval(pasted) == ind.defaults
    assert repr(ind) == str(ind)
    sel = ind.select(ind.defaults)
    assert sel.fields[0].values == (("31074", "Example indicator"),)
    assert sel.combinations == 1
    assert sel.filters.columns == ["field_id", "field", "value_id", "label"]
    assert sel.filters.rows() == [
        ("1", "Year", "2024", "2024"),
        ("2", "Area", "1", "First"),
    ]


def test_grid_escapes_types_and_order():
    page = _Page()
    page.feed(
        HTML.replace("left_columns: [2]", "left_columns: []")
        .replace("groups: []", 'groups: [2, /* group */ "1",]')
        .replace(
            "filterObjectIds: [0]",
            r"""filterObjectIds: [0], // hidden
            extra: {20: 'Край "А" \'Б\' \\ // /* ,} \u0410 \ud83d\ude00',
                    '02': "\"Зона\" \\ \uD83D\uDE00", flags: [true, false, null,],},""",
        )
    )
    grid = page.grid()
    assert grid["groups"] == [2, "1"]
    assert list(grid["extra"].items()) == [
        ("20", """Край "А" 'Б' \\ // /* ,} А 😀"""),
        ("02", '"Зона" \\ 😀'),
        ("flags", [True, False, None]),
    ]


@pytest.mark.parametrize(
    "value",
    [
        "[1 2]",
        "[,]",
        "[1,,]",
        "1/*comment*/2",
        "{a: 1 b: 2}",
        "{1: true, '1': false}",
        r"{a: {title: 1, '\u0074itle': 2}}",
        "undefined",
        "someFunction()",
        "'a' + 'b'",
        "'",
        r"'\x61'",
        r"'\u123'",
        r"'\ud800'",
        r'"\udc00"',
        "/* unfinished",
    ],
)
def test_reject_unsupported_grid_syntax_even_in_unused_fields(value):
    page = HTML.replace("groups: []", f"groups: [], secret: {value}")
    with pytest.raises(fedstatru.MetadataError, match="cannot read") as error:
        _parse_page("31074", page)
    assert "secret" not in str(error.value)
    assert "fixture-token" not in str(error.value)


def test_truncated_grid_after_layout():
    with pytest.raises(fedstatru.MetadataError, match="cannot read"):
        _parse_page("31074", HTML.split("});")[0] + "</script>")


def test_checked_defaults_and_layout_without_indicator():
    page = HTML.replace("filterObjectIds: [0]", "filterObjectIds: []")
    page = page.replace("title: '2025'", "title: '2025', checked: true")
    page = page.replace("title: 'First'", "title: 'First', checked: 'TRUE'")
    page = page.replace("title: 'Second'", "title: 'Second', checked: true")
    ind = _parse_page("31074", page)
    assert ind.defaults == {"Year": "2025", "Area": "*"}
    assert ind.select(ind.defaults).fields[0].layout == "filterObjectIds"


@pytest.mark.parametrize("checked", ["", ", checked: true"])
@pytest.mark.parametrize("star", ["*", " * ", "&nbsp;*"])
def test_literal_star_default_maps_exact_id(checked, star):
    html = HTML.replace("title: 'First'", f"title: '{star}'" + checked)
    ind = _parse_page("31074", html)
    expected_label = "*" if star == "*" else ("\xa0*" if star == "&nbsp;*" else " * ")
    assert ind.defaults == {"Year": "2024", "Area": {"1": expected_label}}
    assert ast.literal_eval(str(ind).split("filters = ")[1]) == ind.defaults
    assert ind.select(ind.defaults).fields[2].values == (("1", expected_label),)
    assert len(ind.select({"Area": "*", "Year": "2024"}).fields[2].values) == 2
    assert ind.select({"Area": " * ", "Year": "2024"}) == ind.select(
        {"Area": ["&#42;", "*"], "Year": "2024"}
    )


@pytest.mark.parametrize(
    ("stamp", "expected"),
    [
        ("29.02.2024", date(2024, 2, 29)),
        ("29.02.2025", None),
        ("unknown", None),
    ],
)
def test_update_from_labeled_page_text(stamp, expected):
    fragment = f"<div>Последнее&nbsp;обновление данных:</div><span>{stamp}</span>"
    page = HTML.replace("<body>", "<body>01.12.2020" + fragment)
    assert _parse_page("31074", page).updated == expected


def test_date_after_script_ignores_script_text():
    page = HTML.replace("unrelated script", "Последнее обновление данных: 01.01.2000")
    page = page.replace("</body>", "Последнее обновление данных: 02.03.2025</body>")
    assert _parse_page("31074", page).updated == date(2025, 3, 2)


def test_normalize_html_entities_case_and_whitespace_and_select_singletons():
    page = HTML.replace("First", "Зона&nbsp;&quot;А&quot;").replace(
        ", 2025: {title: '2025'}", ""
    )
    ind = _parse_page("31074", page)
    assert list(ind.defaults) == ["Area"]
    selection = ind.select({" aReA ": [' зона   "а" ', "SECOND"]})
    assert selection.fields[1].values == (("2024", "2024"),)
    assert selection.fields[2].values == (("1", 'Зона\xa0"А"'), ("2", "Second"))
    assert ind.select({"Area": "Зона &quot;А&quot;"}) == ind.select(ind.defaults)


def test_frozen_wildcard_and_fresh_resolution(tmp_path):
    filters = {"Year": "2024", "Area": "*"}
    saved = _parse_page("31074", HTML).select(filters)
    path = tmp_path / "area.json"
    assert saved.save(path) == path
    text = path.read_text(encoding="utf-8")
    assert (
        "fixture-token" not in text and "downloadToken" not in text and "*" not in text
    )
    assert json.loads(text)["version"] == 1
    expanded = HTML.replace(
        "2: {title: 'Second'}", "2: {title: 'Second'}, 3: {title: 'Third'}"
    )
    fresh = _parse_page("31074", expanded).select(filters)
    loaded = fedstatru.Selection.load(path)
    assert loaded == saved
    assert (
        repr(loaded)
        == str(saved)
        == "Fedstat 31074: selection · 2 filters · 2 combinations"
    )
    single = _parse_page("31074", HTML).select({"Year": "2024", "Area": "First"})
    assert repr(single) == "Fedstat 31074: selection · 2 filters · 1 combination"
    assert loaded.fields[2].values == (("1", "First"), ("2", "Second"))
    assert fresh.fields[2].values == (*loaded.fields[2].values, ("3", "Third"))


@pytest.mark.parametrize(
    ("filters", "error"),
    [
        ({"Year": "2024"}, "Missing.*Area"),
        ({"Year": "*", "Place": "*"}, "Unknown filter.*Place"),
        ({"Year": ["2024", "typo"], "Area": "*"}, r"(?s)typo.*Year.*2024"),
        ({"Year": "*", "Area": ["*", "First"]}, "alone.*Area"),
        ({"Year": "*", "Area": []}, "labels.*Area"),
        ({"Year": "*", "year ": "*", "Area": "*"}, "Repeated.*Year"),
        ({"Year": "*", "Area": "*", "Показатель": "Other"}, "Unknown.*Показатель"),
    ],
)
def test_reject_invalid_selections(filters, error):
    with pytest.raises(fedstatru.InvalidSelection, match=error):
        _parse_page("31074", HTML).select(filters)


def test_58701_defaults_keep_only_checked_ids_when_labels_repeat(tmp_path):
    html = HTML.replace("31074", "58701").replace(
        "2: {title: 'Area'", "57940: {title: 'ОКВЭД2'"
    )
    html = html.replace(
        "1: {title: 'First'}, 2: {title: 'Second'}",
        """
        1692872: {title: 'Энергия'}, 1692750: {title: 'Энергия', checked: true},
        1692330: {title: 'ОБРАЗОВАНИЕ', checked: true}, 1692371: {title: ' образование '},
        1692933: {title: 'Всего', checked: true}""",
    )
    ind = _parse_page("58701", html)
    with pytest.raises(fedstatru.InvalidSelection) as error:
        ind.select({})
    assert "'ОКВЭД2': {'1692872': 'Энергия'}" in str(error.value)
    defaults = json.loads(json.dumps(ind.defaults))
    assert defaults["ОКВЭД2"] == {
        "1692750": "Энергия",
        "1692330": "ОБРАЗОВАНИЕ",
        "1692933": "Всего",
    }
    assert ast.literal_eval(str(ind).split("filters = ")[1]) == defaults
    assert ind.plan(defaults).combinations == 3
    selection = ind.select(defaults)
    selection.save(tmp_path / "selection.json")
    saved = fedstatru.Selection.load(tmp_path / "selection.json")
    assert saved == selection
    assert saved.plan() == ind.plan(defaults)
    pairs = parse_qsl(form(saved, ("test", "offline")).decode())
    assert [
        v for k, v in pairs if k == "selectedFilterIds" and v.startswith("57940_")
    ] == ["57940_1692330", "57940_1692750", "57940_1692933"]
    with pytest.raises(fedstatru.InvalidSelection, match="Ambiguous.*1692330.*1692371"):
        ind.select({**defaults, "ОКВЭД2": "образование"})
    for wrong in ({"1692330": "Энергия"}, {"999": "ОБРАЗОВАНИЕ"}):
        with pytest.raises(fedstatru.InvalidSelection, match="does not match"):
            ind.select({**defaults, "ОКВЭД2": wrong})


def test_ambiguous_fields_and_values():
    with pytest.raises(fedstatru.InvalidSelection, match="Ambiguous filter"):
        _parse_page("31074", HTML.replace("Area", " year ")).select({"Year": "*"})
    with pytest.raises(fedstatru.InvalidSelection, match="Ambiguous value"):
        _parse_page("31074", HTML.replace("Second", "FIRST")).select(
            {"Year": "*", "Area": "First"}
        )


@pytest.mark.parametrize(
    "page",
    [
        "<html>Unavailable</html>",
        HTML + HTML,
        HTML.replace("31074", "37089"),
        HTML.replace("left_columns: [2]", "left_columns: [{id: 2}]"),
        HTML.replace("2: {title: 'Second'}", "1: {title: 'Second'}"),
        HTML.replace("1: {title: 'First'}, 2: {title: 'Second'}", ""),
    ],
)
def test_reject_inconsistent_metadata(page):
    with pytest.raises(fedstatru.MetadataError, match="31074") as error:
        _parse_page("31074", page)
    assert "fixture-token" not in str(error.value)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ('"version": 1', '"version": 2'),
        ('"version": 1', '"version": true'),
        ('"31074":', '"37089":'),
        ('"1": "First"', '"1": "First", "1": "Other"'),
        ('"lineObjectIds"', '"unknown"'),
    ],
)
def test_reject_damaged_or_unsupported_files(tmp_path, before, after):
    path = tmp_path / "saved.json"
    ind = _parse_page("31074", HTML)
    ind.select(ind.defaults).save(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace(before, after), encoding="utf-8"
    )
    with pytest.raises(fedstatru.InvalidSelection, match="saved.json"):
        fedstatru.Selection.load(path)


def test_public_type_hints_and_marker():
    assert files(fedstatru).joinpath("py.typed").is_file()
    for name in fedstatru.__all__:
        item = getattr(fedstatru, name)
        if inspect.isfunction(item):
            hints = get_type_hints(item)
            assert "return" in hints
            assert inspect.signature(item).parameters.keys() <= hints.keys()
    for method in (fedstatru.Selection.plan, fedstatru.Indicator.plan):
        assert get_type_hints(method)["return"] is fedstatru.Plan


def test_missing_filters_in_page_order_with_pasteable_examples():
    html = (
        HTML.replace("1: {title: 'Year'", "99: {title: 'Year'")
        .replace(
            "filters: {", "filters: {4: {title: 'Unit', values: {1: {title: 'kg'}}},"
        )
        .replace("<body>", "<body>Последнее обновление данных: 18.12.2026")
    )
    ind = _parse_page("31074", html)
    assert "Updated: 2026-12-18" in str(ind)
    assert ast.literal_eval(str(ind).split("filters = ")[1]) == ind.defaults
    with pytest.raises(fedstatru.InvalidSelection) as caught:
        ind.plan({})
    message = str(caught.value)
    assert "{'Year': '2024', 'Area': 'First'}" in message
    assert "Unit" not in message and "Показатель" not in message and "'*'" in message
    assert ind.select({" year ": "2024", "Area": "First"}) == ind.select(ind.defaults)


@pytest.mark.parametrize("preview", [True, False])
def test_loaded_selection_plan_is_offline(tmp_path, monkeypatch, preview):
    def forbid(*args, **kwargs):
        pytest.fail("Unexpected HTTP")

    monkeypatch.setattr(fedstatru._http, "client", forbid)
    ind = _parse_page("31074", HTML)
    filters = {"Year": "*", "Area": "*"}
    selection = ind.select(filters)
    path = tmp_path / "saved.json"
    selection.save(path)
    loaded = fedstatru.Selection.load(path)
    assert loaded.plan() == ind.plan(filters)
    for size in (1, 2, 100_000):
        options = {
            "part_size": size,
            "preview_first": preview,
        }
        assert (
            loaded.plan(**options)
            == selection.plan(**options)
            == ind.plan(filters, **options)
        )
    for invalid in (
        {"part_size": 0},
        {"part_size": 100_001},
        {"preview_first": 1},
    ):
        with pytest.raises((ValueError, TypeError)) as expected:
            ind.plan(filters, **invalid)
        with pytest.raises(type(expected.value)) as caught:
            loaded.plan(**invalid)
        assert str(expected.value) == str(caught.value)
