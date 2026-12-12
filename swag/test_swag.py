import unittest
from itertools import count, islice
from operator import add, neg
from statistics import mean, pstdev

from swag import (
    AVERAGE,
    Agg,
    STANDARD_DEVIATION,
    Group,
    Monoid,
    make_stream,
    rolling_regression,
    swag,
    swag_annotated,
    swag_group,
    swag_stream,
)


ADDITION = Monoid(add, 0)
CONCATENATION = Monoid(add, "")
ADD_GROUP = Group(add, 0, neg)


class SwagTests(unittest.TestCase):
    def test_sequence_examples(self):
        self.assertEqual(swag(ADDITION, 3, [0, 10, 20, 30, 40, 50]), [30, 60, 90, 120])
        self.assertEqual(swag(CONCATENATION, 4, iter("abcdefgh")),
                         ["abcd", "bcde", "cdef", "defg", "efgh"])
        merge = Monoid(lambda left, right: left | right, {})
        values = [{"a": 10, "b": 1}, {"a": 3, "b": 2}, {"b": 4, "c": 0}, {}]
        self.assertEqual(swag(merge, 2, values),
                         [{"a": 3, "b": 2}, {"a": 3, "b": 4, "c": 0}, {"b": 4, "c": 0}])

    def test_stream_lookahead_and_exhaustion(self):
        stream = make_stream([None, 2])
        self.assertTrue(stream.is_active())
        self.assertTrue(stream.is_active())
        self.assertIsNone(next(stream))
        self.assertEqual(next(stream), 2)
        self.assertFalse(stream.is_active())
        with self.assertRaises(StopIteration):
            next(stream)
        self.assertFalse(stream.is_active())

    def test_stream_is_lazy(self):
        values = count()
        result = swag_stream(ADDITION, 3, make_stream(values))
        self.assertEqual(list(islice(result, 4)), [3, 6, 9, 12])
        self.assertEqual(next(values), 6)

    def test_window_boundaries(self):
        for run, algebra in (
            (swag, ADDITION), (swag_stream, ADDITION), (swag_group, ADD_GROUP)
        ):
            with self.subTest(function=run.__name__):
                self.assertEqual(list(run(algebra, 3, [])), [])
                self.assertEqual(list(run(algebra, 3, [1, 2])), [])
                self.assertEqual(list(run(algebra, 3, [1, 2, 3])), [6])
                self.assertEqual(list(run(algebra, 1, [1, 2, 3])), [1, 2, 3])
                for size in (0, -1):
                    with self.assertRaises(ValueError):
                        run(algebra, size, [])
                with self.assertRaises(TypeError):
                    run(algebra, 2.5, [])

    def test_annotated_statistics(self):
        values = [1, 4, 10, 2, 8]
        windows = [values[index:index + 3] for index in range(3)]
        self.assertEqual(list(swag_annotated(AVERAGE, 3, values)),
                         [mean(window) for window in windows])
        self.assertEqual(list(swag_annotated(AVERAGE, 1, [8])), [8.0])
        self.assertEqual(list(swag_annotated(STANDARD_DEVIATION, 1, [8])), [0.0])
        actual = list(swag_annotated(STANDARD_DEVIATION, 3, values))
        for observed, window in zip(actual, windows, strict=True):
            self.assertAlmostEqual(observed, pstdev(window))

    def test_rolling_regression(self):
        points = [(0, 1), (1, 3), (2, 5), (3, 9)]
        self.assertEqual(list(rolling_regression(3, make_stream(points))), [(2, 1), (3, -1 / 3)])
        self.assertEqual(list(rolling_regression(2, [(4, 1), (4, 2)])), [None])
        self.assertEqual(list(rolling_regression(1, [(4, 1)])), [None])

    def test_group_preserves_order(self):
        def compose(left, right):
            return tuple(left[index] for index in right)

        def inverse(permutation):
            return tuple(permutation.index(index) for index in range(3))

        group = Group(compose, (0, 1, 2), inverse)
        values = [(1, 0, 2), (0, 2, 1), (2, 0, 1), (2, 1, 0)]
        expected = [compose(left, right) for left, right in zip(values, values[1:])]
        self.assertEqual(list(swag_group(group, 2, make_stream(values))), expected)

    def test_operation_counts(self):
        for length in (120, 240, 480):
            for width in (1, 2, 10, length // 2, length):
                with self.subTest(length=length, width=width):
                    calls = 0

                    def combine(left, right):
                        nonlocal calls
                        calls += 1
                        return left + right

                    expected = [sum(range(i, i + width)) for i in range(length - width + 1)]
                    for run in (swag, swag_stream):
                        calls = 0
                        self.assertEqual(list(run(Monoid(combine, 0), width, range(length))),
                                         expected)
                        self.assertLessEqual(calls, 3 * length)

                    calls = 0
                    aggregate = Agg(combine, 0, lambda x: x, lambda total: total)
                    self.assertEqual(list(swag_annotated(aggregate, width, range(length))),
                                     expected)
                    self.assertLessEqual(calls, 3 * length)

                    calls = 0
                    self.assertEqual(list(swag_group(Group(combine, 0, neg),
                                                     width, range(length))), expected)
                    self.assertEqual(calls, 0 if width == 1 else 2 * length - width)


if __name__ == "__main__":
    unittest.main()
