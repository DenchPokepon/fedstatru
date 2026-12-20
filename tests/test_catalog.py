from pathlib import Path

import polars as pl
import pytest

import fedstatru
from fedstatru import _catalog, _http

TREE = (Path(__file__).parent / "fixtures/organizations.html").read_text(
    encoding="utf-8"
)
DIRECT = (Path(__file__).parent / "fixtures/organizations-direct.html").read_text(
    encoding="utf-8"
)


def test_offline_catalog_covers_dated_organizations_tree(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError("Offline catalog opened an HTTP client")

    monkeypatch.setattr(_http, "client", forbid)
    visible = fedstatru.catalog()
    assert visible.columns == ["department", "group", "id", "title", "hidden"]
    assert visible.dtypes == [pl.String] * 4 + [pl.Boolean]
    assert visible.shape == (7706, 5)
    assert visible["hidden"].sum() == 0
    assert visible["id"].str.contains(r"^\d+$").all()
    assert visible["id"].n_unique() == 7051
    assert visible.select("id", "title").unique().height == 7051
    assert {"59006", "59034"}.issubset(visible["id"])
    assert visible.select("department", "group", "id").is_duplicated().any() is False
    cpi = visible.filter(pl.col("id") == "31074")
    assert cpi.height == 3 and "Цены и тарифы" in cpi["group"]
    assert cpi["title"].unique().to_list() == [
        "Индексы потребительских цен на товары и услуги"
    ]
    assert visible.filter(pl.col("id") == "37089")["group"].to_list() == [
        "Система национальных счетов"
    ]

    data = fedstatru.catalog(include_hidden=True)
    assert data.shape == (7858, 5) and data["hidden"].sum() == 152
    assert data.null_count().row(0) == (0, 0, 0, 0, 0)
    hidden = data.filter(pl.col("hidden"))
    assert hidden["id"].to_list() == [f"#{i}" for i in range(1, 153)]


def test_catalog_query_matches_literal_title_or_exact_id():
    cpi = fedstatru.catalog("ПОТРЕБИТЕЛЬСКИХ   ЦЕН")
    assert "31074" in cpi["id"].to_list()
    assert cpi["hidden"].sum() == 0
    exact = fedstatru.catalog("31074")
    assert exact["id"].unique().to_list() == ["31074"]
    assert exact.height == 3
    hidden_match = fedstatru.catalog("#1", include_hidden=True)
    assert hidden_match["id"].to_list() == ["#1"]
    assert fedstatru.catalog("#1").is_empty()
    # Regex metacharacters are matched literally without error.
    assert fedstatru.catalog("(ОКАТО").height >= 0
    with pytest.raises(ValueError, match="nonempty"):
        fedstatru.catalog("   ")
    with pytest.raises(TypeError, match="query"):
        fedstatru.catalog(31074)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="include_hidden"):
        fedstatru.catalog(include_hidden="yes")  # type: ignore[arg-type]


def test_direct_group_links_include_visible_and_hidden_indicators():
    data = _catalog._parse_catalog(DIRECT)
    assert data.select("id", "title", "hidden").rows() == [
        ("59006", "Динамика валового регионального продукта на душу населения", False),
        (
            "59034",
            "Динамика реальной среднемесячной начисленной заработной платы",
            False,
        ),
        ("#1", "Коэффициент напряженности на рынке труда", True),
    ]
    assert data["group"].str.starts_with("Показатели для оценки эффективности").all()
    assert data["department"].unique().to_list() == [
        "Федеральная служба государственной статистики"
    ]


def test_missing_direct_indicator_title_fails_even_with_other_rows():
    damaged = DIRECT.replace('class="i_name"', 'class="missing"', 1)
    with pytest.raises(fedstatru.MetadataError, match="Missing indicator title"):
        _catalog._parse_catalog(damaged)


def test_refresh_reads_current_entries_only_and_preserves_snapshot(monkeypatch):
    snapshot = fedstatru.catalog(include_hidden=True)
    calls = []

    def local_tree(options, report):
        calls.append(options)
        return TREE

    monkeypatch.setattr(_catalog, "_organizations", local_tree)
    opts = fedstatru.HttpOptions(timeout=25)
    live = fedstatru.catalog(include_hidden=True, refresh=True, http=opts)
    assert calls == [opts]
    assert live.select("id", "hidden").rows() == [("37429", False), ("#1", True)]
    assert live["group"].unique().to_list() == [
        "Стратегические направления деятельности Росстата"
    ]
    assert live["department"].unique().to_list() == [
        "Федеральная служба государственной статистики"
    ]
    assert fedstatru.catalog(include_hidden=True).equals(snapshot)


@pytest.mark.parametrize(
    "html",
    [
        "<html>Unavailable</html>",
        TREE[:-35],
        TREE + TREE,
        TREE.replace("/indicator/37429", "/invalid"),
    ],
)
def test_missing_or_incomplete_tree_fails(html):
    with pytest.raises(fedstatru.MetadataError):
        _catalog._parse_catalog(html)
