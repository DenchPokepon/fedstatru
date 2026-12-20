from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import fedstatru

FIXTURES = Path(__file__).parent / "fixtures"
PRIMORYE = FIXTURES / "fedstat-37089.xml"
GENERIC = (FIXTURES / "generic.xml").read_bytes()


def test_37089_matches_r():
    raw = pl.DataFrame(
        {
            "s_OKATO": ["Приморский край"] * 2,
            "EI": ["миллион рублей"] * 2,
            "ObsValue": ["211765", "312597,6"],
            "PERIOD": ["значение показателя за год"] * 2,
            "Time": ["2010", "2011"],
            "s_OKATO_code": ["05000000000"] * 2,
        }
    )
    columns = ["s_OKATO", "s_OKATO_code", "Time", "PERIOD", "EI", "ObsValue"]
    assert set(raw.columns) == set(columns)
    raw = raw.select(columns)
    assert_frame_equal(fedstatru.read_sdmx(PRIMORYE, values="raw"), raw)
    numbers = raw.with_columns(pl.Series("ObsValue", [211765.0, 312597.6]))
    assert_frame_equal(fedstatru.read_sdmx(str(PRIMORYE), indicator_id=37089), numbers)


def test_multiple_observations_and_namespace_prefixes():
    xml = GENERIC.replace(b"generic:", b"g:").replace(b"xmlns:generic=", b"xmlns:g=")
    raw = pl.DataFrame(
        {
            "AREA": ["First", "First"],
            "AREA_code": ["001", "001"],
            "Time": ["2024", "2025"],
            "ObsValue": ["123,4", "125.0"],
        }
    )
    assert_frame_equal(fedstatru.read_sdmx(xml, values="raw"), raw)
    numbers = raw.with_columns(pl.Series("ObsValue", [123.4, 125.0]))
    assert_frame_equal(fedstatru.read_sdmx(GENERIC, indicator_id="31074"), numbers)


def test_attributes_are_part_of_the_key():
    xml = GENERIC.replace(b"2025", b"2024").replace(
        b"</generic:Obs>",
        b'<generic:Attributes><generic:Value concept="PERIOD" value="Q1"/>'
        b"</generic:Attributes></generic:Obs>",
        1,
    )
    assert fedstatru.read_sdmx(xml)["PERIOD"].to_list() == ["Q1", None]
    with pytest.raises(fedstatru.SDMXError, match="Duplicate observation"):
        fedstatru.read_sdmx(GENERIC.replace(b"2025", b"2024"))


def test_codes_are_scoped_to_their_classification():
    xml = GENERIC.replace(
        b"</CodeLists>",
        b'<structure:CodeList id="CATEGORY"><structure:Name>Category</structure:Name>'
        b'<structure:Code value="001"><structure:Description>Other</structure:Description>'
        b"</structure:Code></structure:CodeList></CodeLists>",
    ).replace(
        b"</generic:SeriesKey>",
        b'<generic:Value concept="CATEGORY" value="001"/></generic:SeriesKey>',
    )
    frame = fedstatru.read_sdmx(xml)
    assert frame.columns == [
        "AREA",
        "CATEGORY",
        "AREA_code",
        "CATEGORY_code",
        "Time",
        "ObsValue",
    ]
    assert (
        frame.select("AREA", "CATEGORY", "AREA_code", "CATEGORY_code").rows()
        == [("First", "Other", "001", "001")] * 2
    )


def test_attribute_order_and_unpaired_code_names():
    xml = GENERIC.replace(
        b"</generic:Obs>",
        b'<generic:Attributes><generic:Value concept="Z" value="z"/>'
        b'<generic:Value concept="EI" value="units"/>'
        b'<generic:Value concept="A_code" value="001"/>'
        b"</generic:Attributes></generic:Obs>",
        1,
    )
    for mode in ("numeric", "raw"):
        frame = fedstatru.read_sdmx(xml, values=mode)
        assert frame.columns == [
            "AREA",
            "AREA_code",
            "Time",
            "EI",
            "A_code",
            "Z",
            "ObsValue",
        ]
        assert frame["A_code"].to_list() == ["001", None]


def test_empty_dataset_preserves_dictionary_schema():
    xml = GENERIC.split(b"<DataSet>")[0] + b"<DataSet/></GenericData>"
    for mode, dtype in [("numeric", pl.Float64), ("raw", pl.String)]:
        frame = fedstatru.read_sdmx(xml, values=mode)
        assert frame.is_empty()
        assert frame.schema == {
            "AREA": pl.String,
            "AREA_code": pl.String,
            "ObsValue": dtype,
        }


@pytest.mark.parametrize("blank", [b"", b"   "])
def test_blanks_and_scientific_notation(blank):
    xml = GENERIC.replace(b"123,4", blank).replace(b"125.0", b" -2,5e+3 ")
    assert fedstatru.read_sdmx(xml, values="raw")["ObsValue"].to_list() == [
        blank.decode(),
        " -2,5e+3 ",
    ]
    assert fedstatru.read_sdmx(xml)["ObsValue"].to_list() == [None, -2500.0]


@pytest.mark.parametrize("marker", ["...", "NaN", "-Inf", "1e999", "1.2,3", "1_000"])
def test_invalid_values_are_recoverable_as_text(marker):
    xml = GENERIC.replace(b"123,4", marker.encode())
    with pytest.raises(fedstatru.SDMXError, match='ObsValue.*values="raw"') as error:
        fedstatru.read_sdmx(xml)
    assert marker in str(error.value)
    assert fedstatru.read_sdmx(xml, values="raw")["ObsValue"][0] == marker


def test_unknown_values_mode():
    with pytest.raises(ValueError, match="numeric.*raw"):
        fedstatru.read_sdmx(GENERIC, values="text")


@pytest.mark.parametrize("flag", [b" TRUE ", b"1"])
def test_explicit_truncation(flag):
    with pytest.raises(fedstatru.TruncatedExport, match="truncated"):
        fedstatru.read_sdmx(GENERIC.replace(b"false", flag), values="raw")


def test_wrong_indicator_names_path_and_ids():
    with pytest.raises(fedstatru.SDMXError, match="fedstat-37089.xml.*31074.*37089"):
        fedstatru.read_sdmx(PRIMORYE, indicator_id=31074)


@pytest.mark.parametrize(
    ("xml", "reason"),
    [
        (b"<html/>", "GenericData"),
        (GENERIC[:-10], "incomplete"),
        (GENERIC.replace(b"UTF-8", b"utf-7"), "invalid"),
        (GENERIC.replace(b"false", b"unknown"), "Truncated"),
        (GENERIC.replace(b"<DataSet>", b"<DataSet/><DataSet>"), "one DataSet"),
        (GENERIC.split(b"<DataSet>")[0] + b"</GenericData>", "DataSet"),
        (GENERIC.replace(b'<Indicator id="31074"/>', b""), "Indicator"),
        (GENERIC.replace(b'concept="AREA"', b'concept="OTHER"'), "SeriesKey"),
        (GENERIC.replace(b'CodeList id="AREA"', b'CodeList id="ObsValue"'), "conflict"),
        (
            GENERIC.replace(b'Code value="001"', b'Code value="002"'),
            "Unknown AREA code",
        ),
        (
            GENERIC.replace(
                b"</structure:CodeList>",
                b'<structure:Code value="001">'
                b"<structure:Description>Other</structure:Description></structure:Code>"
                b"</structure:CodeList>",
            ),
            "Duplicate code",
        ),
        (
            GENERIC.replace(b"</DataSet>", b"<generic:Obs/></DataSet>"),
            "Unexpected Obs in DataSet",
        ),
        (
            GENERIC.replace(b"<generic:Obs>", b"", 1).replace(
                b"</generic:Obs>", b"", 1
            ),
            "Unexpected Time in Series",
        ),
        (
            GENERIC.split(b"<DataSet>")[0]
            + b"<DataSet><Error>try later</Error></DataSet></GenericData>",
            "Unexpected Error in DataSet",
        ),
        (GENERIC.replace(b'<generic:ObsValue value="123,4"/>', b""), "ObsValue"),
        (GENERIC.replace(b"2024", b""), "Time"),
    ],
)
def test_invalid_exports(xml, reason):
    with pytest.raises(fedstatru.SDMXError, match=reason):
        fedstatru.read_sdmx(xml, values="raw")
