import time
import pytest

from dataframe.dataframe_core import *
from dataframe.dataframe_pipeline import *
from dataframe.pipeline_optimizer import *


def make_df():
    return DataFrame(
        columns=[
            [
                "Pittsburgh",
                "Philly",
                "Erie",
                "Pittsburgh"
            ],
            [
                72,
                76,
                68,
                80
            ],
            [
                10,
                20,
                15,
                25
            ]
        ],
        colnames={
            "city": 0,
            "temp": 1,
            "delay": 2
        },
        schema=[
            DataType.STRING,
            DataType.INT64,
            DataType.INT64
        ],
        dims=(3, 4)
    )


def test_valid_type_check():
    df = make_df()

    pipeline = (
        df
        >> typed_derive(
            "double_temp",
            {
                "temp": DataType.INT64
            },
            lambda row: row["temp"] * 2,
            DataType.INT64
        )
    )

    assert validate_pipeline(
        pipeline
    ) == True


def test_typed_derive_result():
    df = make_df()

    pipeline = (
        df
        >> typed_derive(
            "double_temp",
            {
                "temp": DataType.INT64
            },
            lambda row: row["temp"] * 2,
            DataType.INT64
        )
    )

    result = execute_pipeline(
        pipeline
    )

    assert result.columns[
        result.colnames["double_temp"]
    ] == [
        144,
        152,
        136,
        160
    ]

    assert result.schema[
        result.colnames["double_temp"]
    ] == DataType.INT64


def test_bad_type_is_caught():
    df = make_df()

    pipeline = (
        df
        >> typed_derive(
            "bad_column",
            {
                "city": DataType.INT64
            },
            lambda row: row["city"] * 2,
            DataType.INT64
        )
    )

    with pytest.raises(TypeError):
        validate_pipeline(
            pipeline
        )


def test_missing_column_is_caught():
    df = make_df()

    pipeline = (
        df
        >> typed_derive(
            "new_column",
            {
                "missing": DataType.INT64
            },
            lambda row: 1,
            DataType.INT64
        )
    )

    with pytest.raises(ValueError):
        validate_pipeline(
            pipeline
        )


def make_parallel_pipeline():
    df = make_df()

    return (
        df

        >> typed_derive(
            "temp_squared",
            {
                "temp": DataType.INT64
            },
            lambda row: row["temp"] ** 2,
            DataType.INT64
        )

        >> typed_derive(
            "delay_squared",
            {
                "delay": DataType.INT64
            },
            lambda row: row["delay"] ** 2,
            DataType.INT64
        )
    )


def test_pipeline_before_optimization():
    pipeline = make_parallel_pipeline()

    assert describe_pipeline(
        pipeline
    ) == [
        "derive temp_squared",
        "derive delay_squared"
    ]


def test_pipeline_after_optimization():
    pipeline = make_parallel_pipeline()

    optimized = optimize_pipeline(
        pipeline
    )

    assert describe_pipeline(
        optimized
    ) == [
        "parallel derive: temp_squared, delay_squared"
    ]


def test_optimized_pipeline_same_result():
    pipeline = make_parallel_pipeline()

    optimized = optimize_pipeline(
        pipeline
    )

    normal_result = execute_pipeline(
        pipeline
    )

    optimized_result = execute_pipeline(
        optimized
    )

    assert normal_result.columns == (
        optimized_result.columns
    )

    assert normal_result.colnames == (
        optimized_result.colnames
    )


def test_parallel_derived_values():
    pipeline = make_parallel_pipeline()

    optimized = optimize_pipeline(
        pipeline
    )

    result = execute_pipeline(
        optimized
    )

    assert result.columns[
        result.colnames[
            "temp_squared"
        ]
    ] == [
        5184,
        5776,
        4624,
        6400
    ]

    assert result.columns[
        result.colnames[
            "delay_squared"
        ]
    ] == [
        100,
        400,
        225,
        625
    ]


def test_pipeline_timing():
    pipeline = make_parallel_pipeline()

    optimized = optimize_pipeline(
        pipeline
    )

    start = time.perf_counter()

    for i in range(100):
        execute_pipeline(
            pipeline
        )

    normal_time = (
        time.perf_counter()
        - start
    )


    start = time.perf_counter()

    for i in range(100):
        execute_pipeline(
            optimized
        )

    optimized_time = (
        time.perf_counter()
        - start
    )


    print(
        "Normal pipeline time:",
        normal_time
    )

    print(
        "Optimized pipeline time:",
        optimized_time
    )

    assert normal_time >= 0
    assert optimized_time >= 0

'''
For Subtask 4, I implemented two pipeline optimizations: type checking and parallelization. 
Type checking uses the schema from my DataFrame implementation to check column types before 
the pipeline is executed. I added a typed derive operation that records the columns and types 
required by the operation. The pipeline validator checks that the columns exist and that their 
types match the expected types. This allows some errors to be detected before executing the pipeline.
I also implemented a simple form of parallelization. The optimizer looks for consecutive derive 
operations that do not depend on one another. If their output columns are not inputs to another 
derive in the group, the optimizer combines them into a parallel derive operation. During execution, 
these calculations are submitted to a ThreadPoolExecutor, and their resulting columns are added to the 
DataFrame when they finish.
I tested type checking using valid types, an incorrect type, and a missing column. I tested parallelization
by creating two independent derived columns and comparing the normal pipeline with the optimized pipeline. 
Both pipelines produced the same result. I also timed repeated execution of both versions. 
For small computations, the parallel version is not necessarily faster because creating and managing threads 
introduces overhead, but the optimization could be more useful when individual derived calculations are more 
expensive.
'''
