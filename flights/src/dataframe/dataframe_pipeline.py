from dataclasses import dataclass
from typing import Callable

from .dataframe_core import (
    DataFrame,
    DataType,
    get_col,
    set_col
)

# ---------------- TASK 3: DATAFRAME PIPELINES ----------------

from dataclasses import dataclass
from typing import Callable


@dataclass
class Operation:
    name: str
    args: tuple
    kwargs: dict

    def __rrshift__(self, other):
        if isinstance(other, DataFrame):
            return DataFramePipeline(other, [self])

        return NotImplemented


class DataFramePipeline:
    def __init__(self, data, operations=None):
        self.data = data

        if operations is None:
            operations = []

        self.operations = operations


    def __rshift__(self, operation):
        if not isinstance(operation, Operation):
            return NotImplemented

        return DataFramePipeline(
            self.data,
            self.operations + [operation]
        )


    def execute(self):
        result = self.data

        # grouping is stored while the pipeline is running
        groups = None

        for operation in self.operations:

            if operation.name == "select":
                result = _execute_select(
                    result,
                    operation.args
                )

            elif operation.name == "exclude":
                result = _execute_exclude(
                    result,
                    operation.args
                )

            elif operation.name == "keep":
                result = _execute_keep(
                    result,
                    operation.args[0]
                )

            elif operation.name == "remove":
                result = _execute_remove(
                    result,
                    operation.args[0]
                )

            elif operation.name == "derive":
                result = _execute_derive(
                    result,
                    operation.args[0],
                    operation.args[1]
                )

            elif operation.name == "map_col":
                result = _execute_map(
                    result,
                    operation.args[0],
                    operation.args[1]
                )

            elif operation.name == "sort_rows":
                result = _execute_sort(
                    result,
                    operation.args,
                    operation.kwargs.get("descending", False)
                )

            elif operation.name == "rename_columns":
                result = _execute_rename(
                    result,
                    operation.kwargs
                )

            elif operation.name == "group_by":
                groups = operation.args

            elif operation.name == "aggregate":
                result = _execute_aggregate(
                    result,
                    groups,
                    operation.kwargs
                )

        return result



# ---------------- PIPELINE OPERATIONS ----------------


def select(*names):
    return Operation(
        name="select",
        args=names,
        kwargs={}
    )


def exclude(*names):
    return Operation(
        name="exclude",
        args=names,
        kwargs={}
    )


def keep(condition):
    return Operation(
        name="keep",
        args=(condition,),
        kwargs={}
    )


def remove(condition):
    return Operation(
        name="remove",
        args=(condition,),
        kwargs={}
    )


def derive(name, function):
    return Operation(
        name="derive",
        args=(name, function),
        kwargs={}
    )


def map_col(name, function):
    return Operation(
        name="map_col",
        args=(name, function),
        kwargs={}
    )


def sort_rows(*names, descending=False):
    return Operation(
        name="sort_rows",
        args=names,
        kwargs={"descending": descending}
    )


def rename_columns(**renames):
    return Operation(
        name="rename_columns",
        args=(),
        kwargs=renames
    )


def group_by(*names):
    return Operation(
        name="group_by",
        args=names,
        kwargs={}
    )


def aggregate(**aggregations):
    return Operation(
        name="aggregate",
        args=(),
        kwargs=aggregations
    )


# ---------------- EXECUTION HELPERS ----------------


def _make_row(df, row_idx):

    row = {}

    for name, col_idx in df.colnames.items():
        row[name] = df.columns[col_idx][row_idx]

    return row


def _take_rows(df, indices):

    new_columns = []

    for column in df.columns:
        new_column = []

        for i in indices:
            new_column.append(column[i])

        new_columns.append(new_column)

    return DataFrame(
        columns=new_columns,
        colnames=df.colnames.copy(),
        schema=df.schema.copy(),
        dims=(df.dims[0], len(indices))
    )


def _execute_select(df, names):

    new_columns = []
    new_schema = []
    new_colnames = {}

    for i, name in enumerate(names):

        old_idx = df.colnames[name]

        new_columns.append(
            df.columns[old_idx]
        )

        new_schema.append(
            df.schema[old_idx]
        )

        new_colnames[name] = i

    return DataFrame(
        columns=new_columns,
        colnames=new_colnames,
        schema=new_schema,
        dims=(len(new_columns), df.dims[1])
    )


def _execute_exclude(df, names):

    keep_names = []

    for name in df.colnames:

        if name not in names:
            keep_names.append(name)

    return _execute_select(
        df,
        keep_names
    )


def _execute_keep(df, condition):

    indices = []

    for i in range(df.dims[1]):

        row = _make_row(df, i)

        if condition(row):
            indices.append(i)

    return _take_rows(
        df,
        indices
    )


def _execute_remove(df, condition):

    indices = []

    for i in range(df.dims[1]):

        row = _make_row(df, i)

        if not condition(row):
            indices.append(i)

    return _take_rows(
        df,
        indices
    )


def _execute_derive(df, name, function):

    new_values = []

    for i in range(df.dims[1]):

        row = _make_row(df, i)

        value = function(row)

        new_values.append(value)

    return set_col(
        df,
        name,
        new_values
    )


def _execute_map(df, name, function):

    old_values = get_col(
        df,
        name
    )

    new_values = []

    for value in old_values:

        new_values.append(
            function(value)
        )

    return set_col(
        df,
        name,
        new_values
    )


def _execute_sort(df, names, descending=False):

    indices = list(
        range(df.dims[1])
    )

    def sort_key(row_idx):

        values = []

        for name in names:

            col_idx = df.colnames[name]

            values.append(
                df.columns[col_idx][row_idx]
            )

        return tuple(values)


    indices.sort(
        key=sort_key,
        reverse=descending
    )

    return _take_rows(
        df,
        indices
    )


def _execute_rename(df, renames):

    new_colnames = {}

    for old_name, idx in df.colnames.items():

        if old_name in renames:
            new_name = renames[old_name]

        else:
            new_name = old_name

        new_colnames[new_name] = idx


    return DataFrame(
        columns=df.columns,
        colnames=new_colnames,
        schema=df.schema,
        dims=df.dims
    )


def _execute_aggregate(df, groups, aggregations):

    if groups is None:
        raise ValueError(
            "aggregate must come after group_by"
        )

    grouped_rows = {}

    for i in range(df.dims[1]):

        key_values = []

        for name in groups:

            col_idx = df.colnames[name]

            key_values.append(
                df.columns[col_idx][i]
            )

        key = tuple(key_values)

        if key not in grouped_rows:
            grouped_rows[key] = []

        grouped_rows[key].append(i)


    output_names = list(groups) + list(aggregations.keys())

    output_columns = []

    for _ in output_names:
        output_columns.append([])


    for key, row_indices in grouped_rows.items():

        # add group values
        for i, value in enumerate(key):
            output_columns[i].append(value)


        # calculate aggregations
        for agg_num, (new_name, agg_info) in enumerate(
            aggregations.items()
        ):

            column_name, function = agg_info

            col_idx = df.colnames[column_name]

            values = []

            for row_idx in row_indices:

                values.append(
                    df.columns[col_idx][row_idx]
                )

            result = function(values)

            output_columns[
                len(groups) + agg_num
            ].append(result)


    new_colnames = {}

    for i, name in enumerate(output_names):
        new_colnames[name] = i


    return DataFrame(
        columns=output_columns,
        colnames=new_colnames,
        schema=[None] * len(output_columns),
        dims=(
            len(output_columns),
            len(grouped_rows)
        )
    )


def execute(pipeline):
    return pipeline.execute()

