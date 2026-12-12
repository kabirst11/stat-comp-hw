from dataframe.dataframe_core import *
from dataframe.dataframe_pipeline import *


def make_df():
    return DataFrame(
        columns=[
            ["Pittsburgh", "Philly", "Erie", "Pittsburgh"],
            [72, 76, 68, 80],
            ["PA", "PA", "PA", "PA"]
        ],
        colnames={
            "city": 0,
            "temp": 1,
            "state": 2
        },
        schema=[
            DataType.STRING,
            DataType.INT64,
            DataType.STRING
        ],
        dims=(3, 4)
    )


def test_select():
    df = make_df()

    result = (
        df
        >> select("city", "temp")
    ).execute()

    assert result.colnames == {
        "city": 0,
        "temp": 1
    }

    assert result.dims == (2, 4)


def test_exclude():
    df = make_df()

    result = (
        df
        >> exclude("state")
    ).execute()

    assert "state" not in result.colnames
    assert result.dims == (2, 4)


def test_keep():
    df = make_df()

    result = (
        df
        >> keep(
            lambda row: row["temp"] >= 72
        )
    ).execute()

    assert get_col(
        result,
        "city"
    ) == [
        "Pittsburgh",
        "Philly",
        "Pittsburgh"
    ]


def test_remove():
    df = make_df()

    result = (
        df
        >> remove(
            lambda row: row["temp"] < 72
        )
    ).execute()

    assert result.dims == (3, 3)


def test_derive():
    df = make_df()

    result = (
        df
        >> derive(
            "temp_f",
            lambda row: row["temp"] * 9 / 5 + 32
        )
    ).execute()

    assert get_col(
        result,
        "temp_f"
    ) == [
        161.6,
        168.8,
        154.4,
        176.0
    ]


def test_map_column():
    df = make_df()

    result = (
        df
        >> map_col(
            "city",
            lambda x: x.upper()
        )
    ).execute()

    assert get_col(
        result,
        "city"
    )[0] == "PITTSBURGH"


def test_sort():
    df = make_df()

    result = (
        df
        >> sort_rows(
            "temp",
            descending=True
        )
    ).execute()

    assert get_col(
        result,
        "temp"
    ) == [
        80,
        76,
        72,
        68
    ]


def test_rename():
    df = make_df()

    result = (
        df
        >> rename_columns(
            temp="temperature"
        )
    ).execute()

    assert "temperature" in result.colnames
    assert "temp" not in result.colnames


def test_multiple_operations():
    df = make_df()

    result = (
        df
        >> keep(
            lambda row: row["temp"] >= 72
        )
        >> select(
            "city",
            "temp"
        )
        >> derive(
            "hot",
            lambda row: row["temp"] >= 75
        )
    ).execute()

    assert result.dims == (3, 3)

    assert get_col(
        result,
        "hot"
    ) == [
        False,
        True,
        True
    ]


def test_group_by_and_aggregate():
    df = make_df()

    result = (
        df
        >> group_by("city")
        >> aggregate(
            average_temp=(
                "temp",
                lambda values: sum(values) / len(values)
            ),
            count=(
                "temp",
                len
            )
        )
    ).execute()

    assert result.dims == (3, 3)

    assert "average_temp" in result.colnames
    assert "count" in result.colnames