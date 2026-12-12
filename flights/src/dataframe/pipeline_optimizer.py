# ---------------- TASK 4: PIPELINE OPTIMIZATION ----------------

from concurrent.futures import ThreadPoolExecutor
import time

from .dataframe_core import (
    DataFrame,
    DataType,
    set_col
)

from .dataframe_pipeline import (
    Operation,
    DataFramePipeline,
    _execute_select,
    _execute_exclude,
    _execute_keep,
    _execute_remove,
    _execute_derive,
    _execute_map,
    _execute_sort,
    _execute_rename,
    _execute_aggregate
)

# ---------------- TYPED DERIVE ----------------


def typed_derive(
    name,
    input_types,
    function,
    output_type
):
    return Operation(
        name="typed_derive",
        args=(
            name,
            input_types,
            function,
            output_type
        ),
        kwargs={}
    )


# ---------------- TYPE CHECKING ----------------


def check_type(actual_type, expected_type):

    # If the schema is unknown,
    # there is nothing to check.
    if actual_type is None:
        return True

    return actual_type == expected_type


def validate_pipeline(pipeline):

    schema = pipeline.data.schema.copy()
    colnames = pipeline.data.colnames.copy()

    for operation in pipeline.operations:

        # Check select columns exist

        if operation.name == "select":

            for name in operation.args:

                if name not in colnames:
                    raise ValueError(
                        f"Column {name} does not exist"
                    )


        # Check exclude columns exist

        elif operation.name == "exclude":

            for name in operation.args:

                if name not in colnames:
                    raise ValueError(
                        f"Column {name} does not exist"
                    )


        # Check map column exists

        elif operation.name == "map_col":

            name = operation.args[0]

            if name not in colnames:
                raise ValueError(
                    f"Column {name} does not exist"
                )


        # Check grouping columns exist

        elif operation.name == "group_by":

            for name in operation.args:

                if name not in colnames:
                    raise ValueError(
                        f"Column {name} does not exist"
                    )


        # More detailed checking for typed derive

        elif operation.name == "typed_derive":

            new_name = operation.args[0]
            input_types = operation.args[1]
            output_type = operation.args[3]

            for column_name, expected_type in input_types.items():

                if column_name not in colnames:
                    raise ValueError(
                        f"Column {column_name} does not exist"
                    )

                idx = colnames[column_name]

                actual_type = schema[idx]

                if not check_type(
                    actual_type,
                    expected_type
                ):
                    raise TypeError(
                        f"{column_name} has type "
                        f"{actual_type}, expected "
                        f"{expected_type}"
                    )


            # Add derived column to the temporary schema

            if new_name in colnames:

                idx = colnames[new_name]

                schema[idx] = output_type

            else:

                colnames[new_name] = len(schema)

                schema.append(
                    output_type
                )

    return True


# ---------------- PARALLELIZATION ----------------


def can_run_together(operations):

    output_names = []

    for operation in operations:

        output_names.append(
            operation.args[0]
        )


    for operation in operations:

        input_types = operation.args[1]

        for column_name in input_types:

            if column_name in output_names:
                return False

    return True


def optimize_pipeline(pipeline):

    validate_pipeline(pipeline)

    new_operations = []

    i = 0

    while i < len(pipeline.operations):

        operation = pipeline.operations[i]


        if operation.name == "typed_derive":

            group = [operation]

            j = i + 1


            # Find consecutive derive operations

            while j < len(pipeline.operations):

                next_operation = pipeline.operations[j]

                if next_operation.name != "typed_derive":
                    break

                test_group = group + [
                    next_operation
                ]


                # Only group derives that do not
                # depend on each other

                if can_run_together(test_group):

                    group.append(
                        next_operation
                    )

                    j += 1

                else:
                    break


            if len(group) > 1:

                parallel_operation = Operation(
                    name="parallel_derive",
                    args=(group,),
                    kwargs={}
                )

                new_operations.append(
                    parallel_operation
                )

            else:

                new_operations.append(
                    operation
                )


            i = j

        else:

            new_operations.append(
                operation
            )

            i += 1


    return DataFramePipeline(
        pipeline.data,
        new_operations
    )


# ---------------- DERIVE HELPERS ----------------


def make_row(df, row_idx):

    row = {}

    for name, column_idx in df.colnames.items():

        row[name] = df.columns[
            column_idx
        ][row_idx]

    return row


def calculate_derived_column(
    df,
    operation
):

    name = operation.args[0]
    function = operation.args[2]
    output_type = operation.args[3]

    values = []

    for i in range(df.dims[1]):

        row = make_row(
            df,
            i
        )

        value = function(
            row
        )

        values.append(
            value
        )

    return (
        name,
        values,
        output_type
    )


def set_typed_column(
    df,
    name,
    values,
    dtype
):

    result = set_col(
        df,
        name,
        values
    )

    new_schema = result.schema.copy()

    idx = result.colnames[name]

    new_schema[idx] = dtype


    return DataFrame(
        columns=result.columns,
        colnames=result.colnames,
        schema=new_schema,
        dims=result.dims
    )


# ---------------- EXECUTION ----------------


def execute_pipeline(pipeline):

    # Check the pipeline before doing
    # any real computation

    validate_pipeline(
        pipeline
    )


    result = pipeline.data

    groups = None


    for operation in pipeline.operations:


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
                operation.kwargs.get(
                    "descending",
                    False
                )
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


        # Normal typed derive

        elif operation.name == "typed_derive":

            name, values, dtype = (
                calculate_derived_column(
                    result,
                    operation
                )
            )

            result = set_typed_column(
                result,
                name,
                values,
                dtype
            )


        # Multiple independent derives
        # can be calculated together

        elif operation.name == "parallel_derive":

            derive_operations = (
                operation.args[0]
            )


            with ThreadPoolExecutor() as executor:

                futures = []

                for derive_operation in derive_operations:

                    future = executor.submit(
                        calculate_derived_column,
                        result,
                        derive_operation
                    )

                    futures.append(
                        future
                    )


                calculated_columns = []

                for future in futures:

                    calculated_columns.append(
                        future.result()
                    )


            # Add each new column after
            # all computations finish

            for (
                name,
                values,
                dtype
            ) in calculated_columns:

                result = set_typed_column(
                    result,
                    name,
                    values,
                    dtype
                )


    return result


# ---------------- PIPELINE DESCRIPTION ----------------


def describe_pipeline(pipeline):

    descriptions = []

    for operation in pipeline.operations:

        if operation.name == "typed_derive":

            descriptions.append(
                "derive "
                + operation.args[0]
            )


        elif operation.name == "parallel_derive":

            names = []

            for derive_operation in operation.args[0]:

                names.append(
                    derive_operation.args[0]
                )

            descriptions.append(
                "parallel derive: "
                + ", ".join(names)
            )


        else:

            descriptions.append(
                operation.name
            )


    return descriptions

