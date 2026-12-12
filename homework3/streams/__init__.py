from collections import deque
from contextlib import closing
from dataclasses import dataclass


class Stream:
    def __init__(self, make):
        self.make = make

    def __iter__(self):
        yield from self.make()

    def __repr__(self):
        return 'Stream.empty' if self is empty else 'Stream(...)'

    __str__ = __repr__


empty = Stream(lambda: iter(()))


def from_seq(seq):
    saved = tuple(seq)
    return Stream(lambda: iter(saved)) if saved else empty


def cycle(seq):
    saved = tuple(seq)

    def gen():
        while saved:
            yield from saved

    return Stream(gen) if saved else empty


def repeat(a):
    def gen():
        while True:
            yield a

    return Stream(gen)


def integers_from(n):
    return iterate(lambda x: x + 1, n)


def iterate(f, a):
    def gen():
        x = a
        while True:
            yield x
            x = f(x)

    return Stream(gen)


def cons(a, s):
    def gen():
        yield a
        yield from s

    return Stream(gen)


def is_stream(s):
    return isinstance(s, Stream)


def is_empty(s):
    if s is empty:
        return True
    with closing(iter(s)) as it:
        return next(it, _END) is _END


_END = object()


def head(s):
    with closing(iter(s)) as it:
        x = next(it, _END)
        if x is _END:
            raise IndexError('empty stream')
        return x


def tail(s):
    return drop(s, 1)


def at(s, n):
    if n < 0:
        raise IndexError(n)
    with closing(iter(s)) as it:
        for i, x in enumerate(it):
            if i == n:
                return x
    raise IndexError(n)


def map(f, s):
    return Stream(lambda: (f(x) for x in s))


def zip_with(f, *streams):
    return Stream(lambda: (f(*items) for items in zip(*streams)))


def keep(s, pred):
    return Stream(lambda: (x for x in s if pred(x)))


def remove(s, pred):
    return keep(s, lambda x: not pred(x))


def map_maybe(f, s):
    def gen():
        for x in s:
            y = f(x)
            if y is not None:
                yield y

    return Stream(gen)


def mask(s1, s2):
    return Stream(lambda: (x for x, selected in zip(s1, s2) if selected))


def chain(*streams):
    def gen():
        for s in streams:
            yield from s

    return Stream(gen)


def interleave(*streams):
    def gen():
        its = [iter(s) for s in streams]
        try:
            while its:
                remaining = []
                for it in its:
                    value = next(it, _END)
                    if value is not _END:
                        yield value
                        remaining.append(it)
                    else:
                        it.close()
                its = remaining
        finally:
            for it in its:
                it.close()

    return Stream(gen)


def drop(s, n):
    if n < 0:
        raise ValueError('n must be >= 0')

    def gen():
        with closing(iter(s)) as it:
            for _ in range(n):
                if next(it, _END) is _END:
                    return
            yield from it

    return Stream(gen)


def drop_while(s, pred):
    def gen():
        with closing(iter(s)) as it:
            for x in it:
                if not pred(x):
                    yield x
                    yield from it
                    break

    return Stream(gen)


def drop_until(s, pred):
    return drop_while(s, pred)


def take_while(s, pred):
    def gen():
        for x in s:
            if not pred(x):
                return
            yield x

    return Stream(gen)


def take_until(s, pred):
    return take_while(s, pred)


def slice(s, n0=0, n1=None, dn=1):
    if n0 < 0 or dn <= 0:
        raise ValueError('n0 must be >= 0 and dn > 0')

    def gen():
        for i, x in enumerate(s):
            if n1 is not None and i >= n1:
                break
            if i >= n0 and (i - n0) % dn == 0:
                yield x

    return Stream(gen)


def split_at(s, n):
    return take(s, n), drop(s, n)


def chunked(s, n, m=None):
    if m is None:
        m = n
    if n <= 0 or m <= 0:
        raise ValueError('n and m must be positive')

    def gen():
        with closing(iter(s)) as it:
            buf = deque()
            for _ in range(n):
                x = next(it, _END)
                if x is _END:
                    return
                buf.append(x)

            while True:
                yield tuple(buf)
                advance = m
                while advance and buf:
                    buf.popleft()
                    advance -= 1
                while advance:
                    if next(it, _END) is _END:
                        return
                    advance -= 1
                while len(buf) < n:
                    x = next(it, _END)
                    if x is _END:
                        return
                    buf.append(x)

    return Stream(gen)


def group_by(s, f):
    def gen():
        with closing(iter(s)) as it:
            first = next(it, _END)
            if first is _END:
                return
            group, key = [first], f(first)
            for x in it:
                k = f(x)
                if k != key:
                    yield from_seq(group)
                    group, key = [], k
                group.append(x)
            yield from_seq(group)

    return Stream(gen)


def diff(s):
    def gen():
        with closing(iter(s)) as it:
            before = next(it, _END)
            if before is _END:
                return
            for x in it:
                yield x - before
                before = x

    return Stream(gen)


def cumsum(s):
    def gen():
        total = 0
        for x in s:
            total += x
            yield total

    return Stream(gen)


@dataclass
class Reduced:
    value: object


@dataclass
class Fold:
    wrap: object
    step: object
    init: object
    done: object


@dataclass
class Fold1:
    wrap: object
    step: object
    done: object


def fold(f, s):
    state = f.init()
    if isinstance(state, Reduced):
        return f.done(state.value)

    with closing(iter(s)) as it:
        for x in it:
            state = f.step(state, f.wrap(x))
            if isinstance(state, Reduced):
                return f.done(state.value)

    return f.done(state)


def scan(f, s):
    def gen():
        state = f.init()
        if isinstance(state, Reduced):
            yield f.done(state.value)
            return

        for x in s:
            state = f.step(state, f.wrap(x))
            stop = isinstance(state, Reduced)
            if stop:
                state = state.value
            yield f.done(state)
            if stop:
                return

    return Stream(gen)


def fold1(f, s):
    with closing(iter(s)) as it:
        first = next(it, _END)
        if first is _END:
            raise ValueError('fold1 needs a nonempty stream')
        state = f.wrap(first)
        for x in it:
            state = f.step(state, f.wrap(x))
            if isinstance(state, Reduced):
                return f.done(state.value)

    return f.done(state)


def scan1(f, s):
    def gen():
        with closing(iter(s)) as it:
            first = next(it, _END)
            if first is _END:
                return
            state = f.wrap(first)
            yield f.done(state)
            for x in it:
                state = f.step(state, f.wrap(x))
                stop = isinstance(state, Reduced)
                if stop:
                    state = state.value
                yield f.done(state)
                if stop:
                    return

    return Stream(gen)


def dimap(before, after, f):
    wrap = lambda x: f.wrap(before(x))
    done = lambda state: after(f.done(state))
    if isinstance(f, Fold):
        return Fold(wrap, f.step, f.init, done)
    return Fold1(wrap, f.step, done)


def lmap(before, f):
    return dimap(before, lambda x: x, f)


def rmap(after, f):
    return dimap(lambda x: x, after, f)


def _as_fold(f):
    if isinstance(f, Fold):
        return f
    missing = object()

    def step(state, x):
        return x if state is missing else f.step(state, x)

    def done(state):
        if state is missing:
            raise ValueError('Fold1 needs a nonempty stream')
        return f.done(state)

    return Fold(f.wrap, step, lambda: missing, done)


def defer(f):
    f = _as_fold(f)
    return Fold(
        f.wrap, f.step, f.init,
        lambda state: Fold(f.wrap, f.step, lambda: state, f.done),
    )


def resolve(f):
    f = _as_fold(f)
    return f.done(f.init())


def tee(*folds):
    folds = [_as_fold(f) for f in folds]

    def init():
        states = [f.init() for f in folds]
        finished = [isinstance(s, Reduced) for s in states]
        states = [s.value if isinstance(s, Reduced) else s for s in states]
        result = (states, finished)
        return Reduced(result) if all(finished) else result

    def step(state, values):
        states, finished = state
        for i, f in enumerate(folds):
            if not finished[i]:
                new = f.step(states[i], values[i])
                finished[i] = isinstance(new, Reduced)
                states[i] = new.value if finished[i] else new
        return Reduced(state) if all(finished) else state

    return Fold(
        lambda x: tuple(f.wrap(x) for f in folds),
        step,
        init,
        lambda state: tuple(f.done(s) for f, s in zip(folds, state[0])),
    )


def collect(n):
    if n < 0:
        raise ValueError('n must be >= 0')

    def step(xs, x):
        xs.append(x)
        return Reduced(xs) if len(xs) >= n else xs

    return Fold(
        lambda x: x, step,
        lambda: Reduced([]) if n == 0 else [],
        list,
    )


def take(s, n):
    return fold(collect(n), s)


def count():
    return Fold(lambda _: 1, lambda n, x: n + x, lambda: 0, lambda n: n)


def collect_all():
    return Fold(lambda x: x, lambda xs, x: xs + [x], lambda: [], lambda xs: xs)


def drain():
    return Fold(lambda x: None, lambda acc, x: None, lambda: None, lambda x: x)