import heapq
import math
import random
import re
import socket as socketlib
from collections import deque
from contextlib import closing

from streams import (
    Stream, Fold, at, chain, chunked, count, cumsum, drain,
    fold, from_seq, head, integers_from, iterate, keep, map,
    take, tee, zip_with,
)

_END = object()


# Numerical computations

pi_4_series = cumsum(map(lambda n: (-1) ** n / (2 * n + 1), integers_from(0)))
ln2_series = cumsum(map(lambda n: (-1) ** n / (n + 1), integers_from(0)))


def euler_improve(s):
    def improve(triple):
        a, b, c = triple
        denominator = c - 2 * b + a
        return c - (c - b) ** 2 / denominator if denominator else c

    return map(improve, chunked(s, 3, 1))


def euler_table(s, n=8):
    improved = iterate(euler_improve, s)
    return take(map(lambda t: (head(t), at(t, 1)), improved), n)


# Differential equations

def integrate(x, dt, initial_value=0):
    def gen():
        y = initial_value
        yield y
        source = x() if callable(x) else x
        with closing(iter(source)) as it:
            for value in it:
                y += dt * value
                yield y

    return Stream(gen)


def solve_diffeq1(f, y0, dt):
    def gen():
        def derivatives():
            while True:
                yield f(current)

        # integrate yields y0 before it requests the first derivative.
        for current in integrate(derivatives, dt, y0):
            yield current

    return Stream(gen)


def solve_diffeq2(a, b, y0, dy0, dt, constant=0):
    states = iterate(
        lambda z: (
            z[0] + dt * z[1],
            z[1] + dt * (a * z[1] + b * z[0] + constant),
        ),
        (y0, dy0),
    )
    return map(lambda state: state[0], states)


# Stream pairs and products

def merge(s, t, ordering):
    def gen():
        with closing(iter(s)) as left, closing(iter(t)) as right:
            a, b = next(left, _END), next(right, _END)
            while a is not _END or b is not _END:
                if b is _END or (a is not _END and ordering(a, b)):
                    yield a
                    a = next(left, _END)
                else:
                    yield b
                    b = next(right, _END)

    return Stream(gen)


def pairs_by_sum(s, t):
    """Enumerate the Cartesian product of two nondecreasing streams."""
    def gen():
        with closing(iter(s)) as left, closing(iter(t)) as right:
            first = next(left, _END)
            initial = next(right, _END)
            if first is _END or initial is _END:
                return
            columns = [initial]

            def column(j):
                if j == len(columns):
                    value = next(right, _END)
                    if value is _END:
                        return _END
                    columns.append(value)
                return columns[j]

            def row(x):
                j = 0
                while (y := column(j)) is not _END:
                    yield x, y
                    j += 1

            def remaining_rows():
                # Each active row contributes its next pair to the heap.
                pending = next(left, _END)
                heap = []
                while pending is not _END or heap:
                    if pending is not _END and (
                        not heap or (pending + initial, pending) <= heap[0][:2]
                    ):
                        x, j = pending, 0
                        yield x, initial
                        pending = next(left, _END)
                    else:
                        _, x, j = heapq.heappop(heap)
                        yield x, columns[j]

                    y = column(j + 1)
                    if y is not _END:
                        heapq.heappush(heap, (x + y, x, j + 1))

            def key(pair):
                x, y = pair
                return x + y, x

            yield from merge(
                Stream(lambda: row(first)),
                Stream(remaining_rows),
                lambda a, b: key(a) <= key(b),
            )

    return Stream(gen)


def _product(s, t, shuffle=False):
    def gen():
        with closing(iter(s)) as si, closing(iter(t)) as ti:
            a, b = [], []
            finished_a = finished_b = False
            n = 0
            while True:
                if not finished_a:
                    x = next(si, _END)
                    finished_a = x is _END
                    if not finished_a:
                        a.append(x)
                if not finished_b:
                    x = next(ti, _END)
                    finished_b = x is _END
                    if not finished_b:
                        b.append(x)

                if not a or not b:
                    return
                if finished_a and finished_b and n >= len(a) + len(b) - 1:
                    return

                yield sum(
                    (math.comb(n, k) if shuffle else 1) * a[k] * b[n - k]
                    for k in range(max(0, n - len(b) + 1), min(n, len(a) - 1) + 1)
                )
                n += 1

    return Stream(gen)


def convolve(s, t):
    return _product(s, t)


def shuffle_product(s, t):
    return _product(s, t, shuffle=True)


# Power series

def reciprocal(s):
    def gen():
        with closing(iter(s)) as it:
            a0 = next(it, _END)
            if a0 is _END or a0 == 0:
                raise ValueError('constant term must be nonzero')

            coeffs, inverse = [a0], [1 / a0]
            yield inverse[0]
            n = 1
            while True:
                a = next(it, _END)
                coeffs.append(0 if a is _END else a)
                value = -sum(
                    coeffs[k] * inverse[n - k] for k in range(1, n + 1)
                ) / a0
                inverse.append(value)
                yield value
                n += 1

    return Stream(gen)


def bernoulli_pgf(p):
    if not 0 <= p <= 1:
        raise ValueError('probability must be in [0,1]')
    return from_seq([1 - p, p])


def sum_pgfs(*pgfs):
    result = from_seq([1])
    for pgf in pgfs:
        result = convolve(result, pgf)
    return result


# Statistical computations

def uniform_stream(low=0, high=1, rng=None):
    def gen():
        r = rng or random.Random()
        while True:
            yield r.uniform(low, high)

    return Stream(gen)


def normal_stream(mu=0, sd=1, rng=None):
    def gen():
        r = rng or random.Random()
        while True:
            yield r.gauss(mu, sd)

    return Stream(gen)


def rejection_sample(density, low, high, bound, rng=None):
    if low >= high or bound <= 0:
        raise ValueError('invalid interval or upper bound')

    def gen():
        r = rng or random.Random()
        while True:
            x = r.uniform(low, high)
            fx = density(x)
            if not 0 <= fx <= bound:
                raise ValueError('density must be between 0 and bound')
            if r.random() * bound <= fx:
                yield x

    return Stream(gen)


def mcmc_normal_normal(random_numbers, data, prior_mean=0, prior_sd=1,
                       likelihood_sd=1, proposal_sd=1, initial=0):
    observations = tuple(data)
    if not observations or min(prior_sd, likelihood_sd, proposal_sd) <= 0:
        raise ValueError('need data and positive standard deviations')
    average = sum(observations) / len(observations)

    def log_post(theta):
        return (
            -0.5 * ((theta - prior_mean) / prior_sd) ** 2
            - 0.5 * len(observations) * ((theta - average) / likelihood_sd) ** 2
        )

    def gen():
        theta = initial
        yield theta
        with closing(iter(random_numbers)) as us:
            while True:
                u1, u2, u3 = next(us, _END), next(us, _END), next(us, _END)
                if _END in (u1, u2, u3):
                    return
                z = math.sqrt(-2 * math.log(max(u1, 1e-300))) * math.cos(2 * math.pi * u2)
                proposed = theta + proposal_sd * z
                if math.log(max(u3, 1e-300)) < log_post(proposed) - log_post(theta):
                    theta = proposed
                yield theta

    return Stream(gen)


def smooth_lowess(points, bandwidth, window=25, derivative=False):
    if bandwidth <= 0 or window < 1:
        raise ValueError('bandwidth and window must be positive')

    def gen():
        recent = deque(maxlen=window)
        for x, y in points:
            recent.append((x, y))
            sw = sx = sy = sxx = sxy = 0.0
            for xi, yi in recent:
                dx = xi - x
                u = abs(dx) / bandwidth
                w = (1 - u**3)**3 if u < 1 else 0
                sw += w
                sx += w * dx
                sy += w * yi
                sxx += w * dx * dx
                sxy += w * dx * yi

            denom = sw * sxx - sx * sx
            yhat = (sy * sxx - sx * sxy) / denom if denom > 1e-12 else sy / sw
            slope = (sw * sxy - sx * sy) / denom if denom > 1e-12 else 0.0
            yield (x, yhat, slope) if derivative else (x, yhat)

    return Stream(gen)


# Files and sockets

def line_from(path):
    def gen():
        with open(path, encoding='utf-8') as file:
            yield from file

    return Stream(gen)


def grep(pattern, paths):
    regex = re.compile(pattern) if isinstance(pattern, str) else pattern

    def gen():
        for path in paths:
            with closing(iter(line_from(path))) as it:
                for number, line in enumerate(it, 1):
                    if regex.search(line):
                        yield str(path), number, line.rstrip('\n')

    return Stream(gen)


def display(s, formatter=str):
    def gen():
        for x in s:
            print(formatter(x))
            yield x

    return Stream(gen)


def sink(s, path, formatter=str):
    def gen():
        with open(path, 'w', encoding='utf-8') as file:
            for x in s:
                file.write(formatter(x) + '\n')
                yield x

    return Stream(gen)


def output_grep(pattern, paths, show_filename=True, show_number=True, output_path=None):
    def fmt(item):
        filename, number, line = item
        fields = [filename] if show_filename else []
        fields += [str(number)] if show_number else []
        return ':'.join(fields + [line])

    matches = grep(pattern, paths)
    output = sink(matches, output_path, fmt) if output_path else display(matches, fmt)
    return fold(drain(), output)


def wc(path):
    def tally(transform):
        return Fold(transform, lambda n, x: n + x, lambda: 0, lambda x: x)

    return fold(
        tee(tally(lambda line: 1), tally(lambda line: len(line.split())), tally(len)),
        line_from(path),
    )


def socket_stream(s, host='127.0.0.1', port=65432):
    def gen():
        with socketlib.create_connection((host, port)) as conn:
            with conn.makefile('rwb') as file:
                for x in s:
                    file.write((str(x).rstrip('\n') + '\n').encode('utf-8'))
                    file.flush()
                    reply = file.readline()
                    if not reply:
                        raise ConnectionError('server disconnected')
                    yield reply.decode('utf-8').rstrip('\n')

    return Stream(gen)


socket = socket_stream


def echo_server(host='127.0.0.1', port=65432):
    with socketlib.socket() as server:
        server.setsockopt(socketlib.SOL_SOCKET, socketlib.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        print(f'Listening on {host}:{port}')
        while True:
            conn, _ = server.accept()
            with conn, conn.makefile('rwb') as file:
                for message in file:
                    file.write(b'<echo>' + message.rstrip(b'\n') + b'</echo>\n')
                    file.flush()


if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == 'server':
        try:
            echo_server()
        except KeyboardInterrupt:
            print('\nStopped')
    else:
        print('pi/4:', take(pi_4_series, 6))
        print('Euler improved:', take(euler_improve(pi_4_series), 6))
        print('ln 2:', take(ln2_series, 6))
        print('Pairs:', take(pairs_by_sum(integers_from(0), integers_from(0)), 6))
        print('Bernoulli sum:', take(sum_pgfs(bernoulli_pgf(.3), bernoulli_pgf(.4)), 3))