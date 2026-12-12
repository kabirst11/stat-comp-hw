import io
import math
import random
import socket as socketlib
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from streams import *
from exercises import *


class StreamTests(unittest.TestCase):
    def test_constructors_and_reuse(self):
        s = from_seq(i for i in range(4))
        self.assertEqual(take(s, 4), [0, 1, 2, 3])
        self.assertEqual(take(s, 4), [0, 1, 2, 3])
        self.assertEqual(take(cycle([1, 2]), 5), [1, 2, 1, 2, 1])
        self.assertEqual(take(repeat(8), 3), [8, 8, 8])
        self.assertEqual(take(iterate(lambda x: x * 2, 1), 4), [1, 2, 4, 8])
        self.assertEqual(take(integers_from(4), 3), [4, 5, 6])
        self.assertTrue(is_empty(empty))
        self.assertTrue(is_empty(from_seq([])))
        self.assertFalse(is_empty(repeat(1)))
        self.assertTrue(is_stream(s))
        self.assertEqual(str(empty), 'Stream.empty')

    def test_basic_operations(self):
        s = from_seq([1, 2, 3, 4, 5])
        self.assertEqual(head(s), 1)
        self.assertEqual(at(s, 2), 3)
        self.assertEqual(take(tail(s), 2), [2, 3])
        self.assertEqual(take(cons(0, s), 3), [0, 1, 2])
        self.assertEqual(take(drop(s, 3), 5), [4, 5])
        self.assertEqual(take(map(lambda x: x * x, s), 3), [1, 4, 9])
        self.assertEqual(take(keep(s, lambda x: x % 2), 5), [1, 3, 5])
        self.assertEqual(take(remove(s, lambda x: x % 2), 5), [2, 4])
        self.assertEqual(take(map_maybe(lambda x: x if x % 2 else None, s), 5), [1, 3, 5])
        self.assertEqual(take(mask(s, from_seq([1, 0, 1])), 5), [1, 3])
        self.assertEqual(take(zip_with(lambda x, y: x + y, s, repeat(10)), 3), [11, 12, 13])

    def test_stream_slicing(self):
        s = from_seq(range(7))
        self.assertEqual(take(chain(s, from_seq([7, 8])), 10), list(range(9)))
        self.assertEqual(
            take(interleave(from_seq([1, 3]), from_seq([2, 4, 6])), 7),
            [1, 2, 3, 4, 6],
        )
        self.assertEqual(take(drop_while(s, lambda x: x < 3), 5), [3, 4, 5, 6])
        self.assertEqual(take(drop_until(s, lambda x: x < 3), 5), [3, 4, 5, 6])
        self.assertEqual(take(take_while(s, lambda x: x < 3), 5), [0, 1, 2])
        self.assertEqual(take(take_until(s, lambda x: x < 3), 5), [0, 1, 2])
        self.assertEqual(take(slice(s, 1, 7, 2), 8), [1, 3, 5])
        a, b = split_at(s, 3)
        self.assertEqual(a, [0, 1, 2])
        self.assertEqual(take(b, 9), [3, 4, 5, 6])
        self.assertEqual(take(chunked(s, 3, 2), 9), [(0, 1, 2), (2, 3, 4), (4, 5, 6)])
        self.assertEqual(take(chunked(s, 2, 3), 9), [(0, 1), (3, 4)])
        self.assertEqual(
            [take(g, 10) for g in group_by(from_seq([1, 1, 2, 3, 3]), lambda x: x)],
            [[1, 1], [2], [3, 3]],
        )
        self.assertEqual(take(diff(s), 9), [1] * 6)
        self.assertEqual(take(cumsum(s), 5), [0, 1, 3, 6, 10])

    def test_folds_and_scans(self):
        s = from_seq([2, 3, 4])
        add = Fold(lambda x: x, lambda a, x: a + x, lambda: 0, lambda a: a)
        multiply = Fold1(lambda x: x, lambda a, x: a * x, lambda a: a)
        self.assertEqual(fold(add, s), 9)
        self.assertEqual(take(scan(add, s), 10), [2, 5, 9])
        self.assertEqual(fold1(multiply, s), 24)
        self.assertEqual(take(scan1(multiply, s), 10), [2, 6, 24])
        self.assertEqual(fold(dimap(lambda x: x + 1, lambda x: x * 2, add), s), 24)
        self.assertEqual(fold(lmap(lambda x: x + 1, add), s), 12)
        self.assertEqual(fold(rmap(lambda x: x * 2, add), s), 18)
        self.assertEqual(fold(tee(count(), collect(2), add), s), (3, [2, 3], 9))
        self.assertIsNone(fold(drain(), s))
        self.assertEqual(fold(collect_all(), s), [2, 3, 4])
        self.assertEqual(take(s, 0), [])
        self.assertEqual(take(s, 2), [2, 3])
        saved = fold(defer(add), from_seq([1, 2]))
        self.assertEqual(fold(saved, from_seq([3, 4])), 10)
        self.assertEqual(resolve(saved), 3)
        self.assertEqual(fold(resolve(defer(add)), s), 9)
        with self.assertRaises(ValueError):
            fold1(multiply, empty)

    def test_numeric(self):
        self.assertLess(abs(at(pi_4_series, 9) - math.pi / 4), .03)
        self.assertLess(abs(at(ln2_series, 9) - math.log(2)), .05)
        self.assertLess(abs(euler_table(pi_4_series, 6)[5][0] - math.pi / 4), 1e-7)
        self.assertLess(abs(euler_table(ln2_series, 6)[5][0] - math.log(2)), 1e-7)
        self.assertEqual(take(integrate(repeat(2), .5, 3), 4), [3, 4, 5, 6])
        self.assertAlmostEqual(at(solve_diffeq1(lambda y: y, 1, .1), 2), 1.21)
        self.assertEqual(take(solve_diffeq2(0, 0, 1, 2, .5), 3), [1, 2, 3])

    def test_pairs_and_series(self):
        self.assertEqual(
            take(merge(from_seq([1, 3, 5]), from_seq([2, 4]), lambda a, b: a < b), 9),
            [1, 2, 3, 4, 5],
        )
        self.assertEqual(
            take(pairs_by_sum(integers_from(0), integers_from(0)), 6),
            [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)],
        )
        self.assertEqual(take(convolve(from_seq([1, 2]), from_seq([3, 4, 5])), 10),
                         [3, 10, 13, 10])
        self.assertEqual(take(shuffle_product(from_seq([1, 2]), from_seq([3, 4, 5])), 10),
                         [3, 10, 21, 30])
        self.assertEqual(take(reciprocal(from_seq([1, -1])), 5), [1] * 5)
        probs = take(sum_pgfs(bernoulli_pgf(.3), bernoulli_pgf(.4)), 5)
        self.assertAlmostEqual(sum(probs), 1)
        self.assertAlmostEqual(probs[2], .12)

    def test_stats(self):
        uniforms = take(uniform_stream(-2, 2, random.Random(5)), 100)
        self.assertTrue(all(-2 <= v <= 2 for v in uniforms))
        self.assertEqual(len(take(normal_stream(rng=random.Random(5)), 20)), 20)

        draws = take(rejection_sample(lambda x: 2 * x, 0, 1, 2, random.Random(2)), 200)
        self.assertTrue(all(0 <= v <= 1 for v in draws))
        self.assertGreater(sum(draws) / len(draws), .55)

        mcmc = take(mcmc_normal_normal(uniform_stream(rng=random.Random(2)), [1, 2, 3]), 100)
        self.assertEqual(len(mcmc), 100)
        self.assertTrue(all(math.isfinite(x) for x in mcmc))

        smooth = take(smooth_lowess(from_seq([(1, 1), (2, 2), (3, 3)]), 2,
                                    derivative=True), 3)
        self.assertAlmostEqual(smooth[-1][1], 3)
        self.assertAlmostEqual(smooth[-1][2], 1)

    def test_files(self):
        with tempfile.TemporaryDirectory() as path:
            filename = Path(path) / 'input.txt'
            filename.write_text('red apple\nblue sky\nred car\n', encoding='utf-8')
            self.assertEqual(take(line_from(filename), 2), ['red apple\n', 'blue sky\n'])
            self.assertEqual(
                take(grep('red', [filename]), 9),
                [(str(filename), 1, 'red apple'), (str(filename), 3, 'red car')],
            )
            self.assertEqual(wc(filename), (3, 6, 27))

            output = Path(path) / 'out.txt'
            self.assertEqual(fold(drain(), sink(from_seq([1, 2]), output)), None)
            self.assertEqual(output.read_text(), '1\n2\n')

            output_str = io.StringIO()
            with redirect_stdout(output_str):
                self.assertIsNone(fold(drain(), display(from_seq(['hello']))))
            self.assertEqual(output_str.getvalue(), 'hello\n')

    def test_delayed_feedback(self):
        calls = []

        def derivative(y):
            calls.append(y)
            return 1

        solution = solve_diffeq1(derivative, 2, 0.5)
        self.assertEqual(take(solution, 1), [2])
        self.assertEqual(calls, [])
        self.assertEqual(at(solution, 2000), 1002)
        self.assertEqual(len(calls), 2000)
        self.assertEqual(take(solution, 3), [2, 2.5, 3])

    def test_pairs_finite_and_duplicates(self):
        for a, b in [
            ([], [1]),
            ([1], []),
            ([-3, 0, 0, 2], [-2, 1, 1]),
            ([0, 1], list(range(30))),
        ]:
            expected = sorted(
                ((x, y) for x in a for y in b),
                key=lambda p: (sum(p), p[0]),
            )
            pairs = pairs_by_sum(from_seq(a), from_seq(b))
            self.assertEqual(take(pairs, 100), expected)
            self.assertEqual(take(pairs, 100), expected)

    def test_grep_output_options(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input'
            path.write_text('red apple\nblue sky\nred car\n', encoding='utf-8')
            dest = Path(directory) / 'matches'
            output_grep('red', [path], show_filename=False, output_path=dest)
            self.assertEqual(dest.read_text(), '1:red apple\n3:red car\n')

            console = io.StringIO()
            with redirect_stdout(console):
                output_grep('red', [path], show_number=False)
            self.assertEqual(console.getvalue(), f'{path}:red apple\n{path}:red car\n')

    def test_normal_posterior(self):
        # A standard normal prior and three unit-variance observations give
        # posterior mean 1.5 and posterior variance 0.25 for these data.
        uniforms = uniform_stream(rng=random.Random(21))
        samples = take(mcmc_normal_normal(uniforms, [1, 2, 3]), 12000)[1000:]
        mean = sum(samples) / len(samples)
        variance = sum((x - mean)**2 for x in samples) / len(samples)
        self.assertAlmostEqual(mean, 1.5, delta=0.06)
        self.assertAlmostEqual(variance, 0.25, delta=0.04)

    def test_socket(self):
        """Run a one-shot echo server on an OS-assigned port."""
        server = socketlib.socket()
        server.bind(('127.0.0.1', 0))
        port = server.getsockname()[1]
        server.listen(1)

        def worker():
            try:
                conn, _ = server.accept()
                with conn, conn.makefile('rwb') as f:
                    for line in f:
                        f.write(b'<echo>' + line.rstrip(b'\n') + b'</echo>\n')
                        f.flush()
            finally:
                server.close()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self.assertEqual(
            take(socket_stream(from_seq(['hi', 'bye']), port=port), 3),
            ['<echo>hi</echo>', '<echo>bye</echo>'],
        )
        thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()