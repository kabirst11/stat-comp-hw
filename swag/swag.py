from collections import deque
from dataclasses import dataclass
from math import sqrt
from typing import Callable, Generic, Iterable, Iterator, TypeVar


T = TypeVar("T")
S = TypeVar("S")
R = TypeVar("R")


@dataclass(frozen=True)
class Monoid(Generic[T]):
    mop: Callable[[T, T], T]
    munit: T


@dataclass(frozen=True)
class Group(Monoid[T]):
    inverse: Callable[[T], T]


@dataclass(frozen=True)
class Agg(Generic[T, S, R]):
    op: Callable[[S, S], S]
    init: S
    annotate: Callable[[T], S]
    finalize: Callable[[S], R]


class Stream(Iterator[T]):
    def __init__(self, source: Iterable[T]):
        self._source = iter(source)
        self._pending: deque[T] = deque()
        self._finished = False

    def __next__(self) -> T:
        if not self.is_active():
            raise StopIteration
        return self._pending.popleft()

    def is_active(self) -> bool:
        if not self._pending and not self._finished:
            try:
                self._pending.append(next(self._source))
            except StopIteration:
                self._finished = True
        return bool(self._pending)


def make_stream(source: Iterable[T]) -> Stream[T]:
    return Stream(source)


def basic(monoid: Monoid[T]) -> Agg[T, T, T]:
    return Agg(monoid.mop, monoid.munit, lambda value: value, lambda value: value)


def _check_window_size(wsize: int) -> None:
    if isinstance(wsize, bool) or not isinstance(wsize, int):
        raise TypeError("window size must be an integer")
    if wsize < 1:
        raise ValueError("window size must be positive")


def _monoid_windows(
    agg: Agg[T, S, R], wsize: int, source: Iterable[T]
) -> Iterator[R]:
    if wsize == 1:
        for value in source:
            yield agg.finalize(agg.annotate(value))
        return

    front: list[tuple[S, S]] = []
    back: list[tuple[S, S]] = []
    for value in source:
        if len(front) + len(back) == wsize:
            if not front:
                total = agg.init
                while back:
                    item, _ = back.pop()
                    total = agg.op(item, total)
                    front.append((item, total))
            front.pop()

        item = agg.annotate(value)
        back_total = agg.op(back[-1][1], item) if back else item
        back.append((item, back_total))

        if len(front) + len(back) == wsize:
            total = agg.op(front[-1][1], back_total) if front else back_total
            yield agg.finalize(total)


def swag(monoid: Monoid[T], wsize: int, source: Iterable[T]) -> list[T]:
    _check_window_size(wsize)
    return list(_monoid_windows(basic(monoid), wsize, source))


def swag_stream(monoid: Monoid[T], wsize: int, source: Iterable[T]) -> Stream[T]:
    _check_window_size(wsize)
    return make_stream(_monoid_windows(basic(monoid), wsize, source))


def swag_annotated(agg: Agg[T, S, R], wsize: int, source: Iterable[T]) -> Stream[R]:
    _check_window_size(wsize)
    return make_stream(_monoid_windows(agg, wsize, source))


def swag_group(group: Group[T], wsize: int, source: Iterable[T]) -> Stream[T]:
    _check_window_size(wsize)

    def windows() -> Iterator[T]:
        if wsize == 1:
            yield from source
            return

        window: deque[T] = deque()
        total = group.munit
        for value in source:
            if len(window) == wsize:
                total = group.mop(group.inverse(window.popleft()), total)
            total = group.mop(total, value)
            window.append(value)
            if len(window) == wsize:
                yield total

    return make_stream(windows())


def _combine_sums(left: tuple, right: tuple) -> tuple:
    return tuple(a + b for a, b in zip(left, right))


AVERAGE = Agg(
    _combine_sums,
    (0, 0.0),
    lambda x: (1, x),
    lambda stats: stats[1] / stats[0],
)


def _population_stddev(stats: tuple[int, float, float]) -> float:
    count, total, squares = stats
    mean = total / count
    return sqrt(max(0.0, squares / count - mean * mean))


STANDARD_DEVIATION = Agg(
    _combine_sums,
    (0, 0.0, 0.0),
    lambda x: (1, x, x * x),
    _population_stddev,
)


def _annotate_point(point: tuple[float, float]) -> tuple[int, float, float, float, float]:
    x, y = point
    return 1, x, y, x * x, x * y


def _regression_coefficients(
    stats: tuple[int, float, float, float, float],
) -> tuple[float, float] | None:
    count, sum_x, sum_y, sum_xx, sum_xy = stats
    denominator = count * sum_xx - sum_x * sum_x
    if count < 2 or denominator <= 0:
        return None
    slope = (count * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / count
    return slope, intercept


LINEAR_REGRESSION = Agg(
    _combine_sums,
    (0, 0.0, 0.0, 0.0, 0.0),
    _annotate_point,
    _regression_coefficients,
)


def rolling_regression(
    wsize: int, points: Iterable[tuple[float, float]]
) -> Stream[tuple[float, float] | None]:
    """Yield (slope, intercept), or None if the coefficients are undefined."""
    return swag_annotated(LINEAR_REGRESSION, wsize, points)
