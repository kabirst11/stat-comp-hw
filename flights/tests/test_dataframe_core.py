from dataframe.dataframe_core import *


# ------------ testing -----------------------

df = DataFrame(
    columns=[
        ["Pittsburgh", "Philly", "Erie"],
        [72, 76, 68]
    ],
    colnames={
        "city": 0,
        "temp": 1
    },
    schema=[
        DataType.STRING,
        DataType.INT64
    ],
    dims=(2, 3)
)


assert dims(df) == (2, 3)

assert colnames(df) == ["city", "temp"]

assert col_idxs(df, ["temp"]) == [1]

assert col_name(df, 0) == "city"

assert get_col(df, "temp") == [72, 76, 68]

assert get_value(df, "city", 1) == "Philly"

assert validate(df) == True

assert get_value(df, "temp", 2) == 68

assert col_idxs(df, ["city"]) == [0]

assert col_name(df, 1) == "temp"


# rename column

df2 = rename_col(
    df,
    "temp",
    "temperature"
)

assert "temperature" in df2.colnames

assert "temp" not in df2.colnames


# slice rows

df3 = slice_rows(
    df,
    0,
    2
)

assert df3.dims == (2, 2)

assert get_col(
    df3,
    "city"
) == [
    "Pittsburgh",
    "Philly"
]


# set value

df4 = set_value(
    df,
    "temp",
    0,
    99
)

assert get_value(
    df4,
    "temp",
    0
) == 99


# original dataframe should stay unchanged

assert get_value(
    df,
    "temp",
    0
) == 72


# another row slice

df5 = slice_rows(
    df,
    1,
    3
)

assert df5.dims == (2, 2)

assert get_col(
    df5,
    "city"
) == [
    "Philly",
    "Erie"
]


# reset dataframe for later tests

df = DataFrame(
    columns=[
        ["Pittsburgh", "Philly", "Erie"],
        [72, 76, 68]
    ],
    colnames={
        "city": 0,
        "temp": 1
    },
    schema=[
        DataType.STRING,
        DataType.INT64
    ],
    dims=(2, 3)
)


# delete column

df6 = delete_col(
    df,
    "temp"
)

assert df.dims == (2, 3)

assert "temp" in df.colnames

assert df6.dims == (1, 3)

assert df6.colnames == {
    "city": 0
}

assert df6.columns == [
    [
        "Pittsburgh",
        "Philly",
        "Erie"
    ]
]


# guess types

assert guess_type(
    ["1", "2", "3"]
) == DataType.INT64


assert guess_type(
    ["1.5", "2.7"]
) == DataType.FLOAT64


assert guess_type(
    ["hello", "world"]
) == DataType.STRING


assert guess_type(
    ["true", "false"]
) == DataType.BOOLEAN


# fill_col

column, dtype = fill_col(
    5,
    3
)

assert column == [
    5,
    5,
    5
]

assert dtype == DataType.INT64


# set_col: replace

df7 = set_col(
    df,
    "temp",
    [1, 2, 3]
)

assert get_col(
    df7,
    "temp"
) == [
    1,
    2,
    3
]


# set_col: add

df8 = set_col(
    df,
    "delay",
    [10, 20, 30]
)

assert get_col(
    df8,
    "delay"
) == [
    10,
    20,
    30
]

assert df8.dims == (3, 3)


# change type

df9 = change_col_type(
    df,
    "temp",
    DataType.FLOAT64
)

assert get_col(
    df9,
    "temp"
) == [
    72.0,
    76.0,
    68.0
]

assert df9.schema[1] == DataType.FLOAT64


# csv reading

def test_read_csv(tmp_path):
    test_file = tmp_path / "test.csv"

    test_file.write_text(
        "name,age,score\n"
        "Alice,20,95.5\n"
        "Bob,21,88.0\n"
    )

    df_csv = read_csv(
        test_file
    )

    assert df_csv.dims == (3, 2)

    assert colnames(
        df_csv
    ) == [
        "name",
        "age",
        "score"
    ]

    assert df_csv.schema == [
        DataType.STRING,
        DataType.INT64,
        DataType.FLOAT64
    ]

    assert get_value(
        df_csv,
        "age",
        0
    ) == 20

    assert get_value(
        df_csv,
        "score",
        1
    ) == 88.0