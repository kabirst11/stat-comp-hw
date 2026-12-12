from enum import StrEnum, auto
import polars as pl

class DataType(StrEnum):
    STRING = auto()
    INT64 = auto()
    FLOAT64 = auto()
    BOOLEAN = auto()

from dataclasses import dataclass

@dataclass
class DataFrame:
    columns: list[list]
    colnames: dict[str, int]
    schema: list[DataType | None]
    dims: tuple[int, int]

def dims(df):
    return df.dims

def colnames(df):
    return list(df.colnames.keys())

def col_idxs(df, names):
    return [df.colnames[name] for name in names]

def col_name(df, idx):
    for name, index in df.colnames.items():
        if index == idx:
            return name

def fill_col(value, length, dtype=None):
    column = [value] * length

    if dtype is None:
        if isinstance(value, str):
            dtype = DataType.STRING
        elif isinstance(value, bool):
            dtype = DataType.BOOLEAN
        elif isinstance(value, int):
            dtype = DataType.INT64
        elif isinstance(value, float):
            dtype = DataType.FLOAT64
    return column, dtype

def validate(df):
    expected_length = len(df.columns[0])
    for column in df.columns:
        if len(column) != expected_length:
            return False
    return True

def get_col(df, name):
    idx = df.colnames[name]
    return df.columns[idx]

def get_value(df, col, row_idx):
    if isinstance(col, str):
        col_idx = df.colnames[col]
    else:
        col_idx = col

    return df.columns[col_idx][row_idx]

def set_value(df, col, row_idx, value):
    if isinstance(col, str):
        col_idx = df.colnames[col]
    else:
        col_idx = col

    expected_type = df.schema[col_idx]

    if expected_type == DataType.INT64 and not isinstance(value, int):
        raise TypeError("Expected an integer")

    elif expected_type == DataType.FLOAT64 and not isinstance(value, (int, float)):
        raise TypeError("Expected a number")

    elif expected_type == DataType.STRING and not isinstance(value, str):
        raise TypeError("Expected a string")

    elif expected_type == DataType.BOOLEAN and not isinstance(value, bool):
        raise TypeError("Expected a boolean")

    new_columns = df.columns.copy()
    new_columns[col_idx] = df.columns[col_idx].copy()
    new_columns[col_idx][row_idx] = value

    return DataFrame(
        columns=new_columns,
        colnames=df.colnames.copy(),
        schema=df.schema.copy(),
        dims=df.dims
    )

def rename_col(df, old_name, new_name):
    idx = df.colnames[old_name]
    del df.colnames[old_name]
    df.colnames[new_name] = idx

    return df

def delete_col(df, name):
    idx = df.colnames[name]

    new_columns = df.columns.copy()
    new_schema = df.schema.copy()
    new_colnames = df.colnames.copy()

    del new_columns[idx]
    del new_schema[idx]
    del new_colnames[name]

    for col_name, col_idx in new_colnames.items():
        if col_idx > idx:
            new_colnames[col_name] -= 1

    return DataFrame(
        columns=new_columns,
        colnames=new_colnames,
        schema=new_schema,
        dims=(df.dims[0] - 1, df.dims[1])
    )

def slice_rows(df, start, end):
    new_columns = []

    for column in df.columns:
        new_columns.append(column[start:end])

    new_nrows = end - start

    return DataFrame(
        columns=new_columns,
        colnames=df.colnames.copy(),
        schema=df.schema.copy(),
        dims=(df.dims[0], new_nrows)
    )

def change_col_type(df, name, new_type):
    idx = df.colnames[name]

    new_columns = df.columns.copy()
    new_schema = df.schema.copy()
    new_colnames = df.colnames.copy()

    old_values = df.columns[idx]

    if new_type == DataType.STRING:
        new_values = [str(x) for x in old_values]

    elif new_type == DataType.INT64:
        new_values = [int(x) for x in old_values]

    elif new_type == DataType.FLOAT64:
        new_values = [float(x) for x in old_values]

    elif new_type == DataType.BOOLEAN:
        new_values = [str(x).lower() == "true" for x in old_values]

    new_columns[idx] = new_values
    new_schema[idx] = new_type

    return DataFrame(
        columns=new_columns,
        colnames=new_colnames,
        schema=new_schema,
        dims=df.dims
    )

def set_col(df, name, values):
    if not isinstance(values, list):
        values = [values] * df.dims[1]

    if len(values) != df.dims[1]:
        raise ValueError("Wrong column length")

    new_columns = df.columns.copy()
    new_colnames = df.colnames.copy()
    new_schema = df.schema.copy()

    if name in new_colnames:
        idx = new_colnames[name]
        new_columns[idx] = values
    else:
        new_idx = len(new_columns)
        new_columns.append(values)
        new_colnames[name] = new_idx
        new_schema.append(None)

    return DataFrame(
        columns=new_columns,
        colnames=new_colnames,
        schema=new_schema,
        dims=(len(new_columns), df.dims[1])
    )

def rename_col(df, old_name, new_name):
    new_colnames = df.colnames.copy()

    idx = new_colnames[old_name]
    del new_colnames[old_name]
    new_colnames[new_name] = idx

    return DataFrame(
        columns=df.columns,
        colnames=new_colnames,
        schema=df.schema,
        dims=df.dims
    )

def guess_type(values):
    try:
        [int(x) for x in values]
        return DataType.INT64
    except ValueError:
        pass

    try:
        [float(x) for x in values]
        return DataType.FLOAT64
    except ValueError:
        pass

    lowered = [x.lower() for x in values]
    if all(x in ["true", "false"] for x in lowered):
        return DataType.BOOLEAN

    return DataType.STRING

import polars as pl

def convert_values(values, dtype):
    if dtype == DataType.INT64:
        return [int(x) for x in values]

    elif dtype == DataType.FLOAT64:
        return [float(x) for x in values]

    elif dtype == DataType.BOOLEAN:
        return [x.lower() == "true" for x in values]

    else:
        return values


def read_csv(path, skip_rows=0, has_header=True):
    raw = pl.read_csv(
    path,
    infer_schema=False,
    skip_rows=skip_rows,
    has_header=has_header
    )

    columns = []
    schema = []
    colnames = {}

    for i, name in enumerate(raw.columns):
        values = raw[name].to_list()

        dtype = guess_type(values)
        values = convert_values(values, dtype)

        columns.append(values)
        schema.append(dtype)
        colnames[name] = i

    return DataFrame(
        columns=columns,
        colnames=colnames,
        schema=schema,
        dims=(len(columns), raw.height)
    )

