import math
import unittest
from fractions import Fraction
from operator import add, mul

from auto_diff import (
    Semiring,
    abstract_ad,
    eval1,
    forward_ad1,
    forward_ad1s,
    parse,
    reverse_ad1s,
    reverse_adm,
    scalar_eval,
    sparse_module,
    symbolic_d1,
)


class BasicADTests(unittest.TestCase):
    def test_handout_expression(self):
        expr = parse("z * (x + x * y)")
        point = {"x": 2, "y": 10, "z": -1}
        for name, expected in {"x": -11, "y": -2, "z": 22, "unused": 0}.items():
            with self.subTest(name=name):
                symbolic = symbolic_d1(expr, name)
                numeric = forward_ad1(expr, point, name)
                self.assertEqual(numeric.primal, -22)
                self.assertEqual(numeric.tangent, expected)
                self.assertEqual(eval1(symbolic.primal, point), numeric.primal)
                self.assertEqual(eval1(symbolic.tangent, point), numeric.tangent)

    def test_sparse_forward_and_reverse(self):
        point = {"x": 2, "y": 3, "z": 4}
        cases = [
            ("0", 0, {}),
            ("1", 1, {}),
            ("x", 2, {"x": 1}),
            ("x * x + x", 6, {"x": 5}),
            ("x * y + y * z", 18, {"x": 3, "y": 6, "z": 3}),
        ]
        for source, primal, expected in cases:
            with self.subTest(source=source):
                expr = parse(source)
                forward = forward_ad1s(expr, point)
                reverse = reverse_ad1s(expr, point)
                self.assertEqual(forward.primal, primal)
                self.assertEqual(reverse.primal, primal)
                self.assertEqual(forward.tangent, expected)
                self.assertEqual(reverse.tangent(1), expected)
                self.assertEqual(reverse.tangent(2), {
                    name: 2 * value for name, value in expected.items()
                })
                self.assertEqual(forward.tangent["unused"], 0)
                self.assertNotIn("unused", forward.tangent)

    def test_reverse_really_has_two_passes(self):
        products = []

        def multiply(left, right):
            products.append((left, right))
            return left * right

        ring = Semiring(0, 1, add, multiply)
        result = reverse_ad1s(parse("x * y + y * z"), {"x": 2, "y": 3, "z": 4}, ring)
        self.assertEqual(products, [(2, 3), (3, 4)])
        self.assertEqual(result.tangent(1), {"x": 3, "y": 6, "z": 3})
        self.assertEqual(products[2:], [(3, 1), (2, 1), (4, 1), (3, 1)])

    def test_custom_numeric_semiring(self):
        ring = Semiring(Fraction(0), Fraction(1), add, mul)
        point = {"x": Fraction(2, 3)}
        expr = parse("x * x + 1")
        self.assertEqual(forward_ad1(expr, point, "x", ring).tangent, Fraction(4, 3))
        self.assertEqual(reverse_ad1s(expr, point, ring).tangent(ring.one)["x"],
                         Fraction(4, 3))


class ExtendedADTests(unittest.TestCase):
    def test_unary_functions(self):
        cases = [
            ("exp(x)", 0, 1, 1),
            ("log(x)", 2, math.log(2), 0.5),
            ("sin(x)", 0, 0, 1),
            ("cos(x)", math.pi / 2, 0, -1),
            ("-x", 4, -4, -1),
            ("recip(x)", 2, 0.5, -0.25),
        ]
        for source, x, expected_value, expected_derivative in cases:
            with self.subTest(source=source):
                value, gradient = reverse_adm(parse(source), {"x": x})
                self.assertAlmostEqual(value, expected_value)
                self.assertAlmostEqual(gradient["x"], expected_derivative)

    def test_composed_functions(self):
        expr = parse("exp(x * y) + sin(x) / y - 2.5")
        point = {"x": 0.4, "y": 2.0}
        x, y = point["x"], point["y"]
        exp_xy = math.exp(x * y)
        expected = {
            "x": y * exp_xy + math.cos(x) / y,
            "y": x * exp_xy - math.sin(x) / (y * y),
        }
        primal, reverse = reverse_adm(expr, point)
        forward = abstract_ad(expr, point, sparse_module())
        self.assertAlmostEqual(primal, exp_xy + math.sin(x) / y - 2.5)
        self.assertAlmostEqual(primal, scalar_eval(expr, point))
        self.assertAlmostEqual(primal, forward.primal)
        for variable, derivative in expected.items():
            self.assertAlmostEqual(forward.tangent[variable], derivative)
            self.assertAlmostEqual(reverse[variable], derivative)

    def test_constant_embedding_and_zero_gradient(self):
        ring = Semiring(Fraction(0), Fraction(1), add, mul)
        expr = parse("2.5 * x + 3")
        primal, gradient = reverse_adm(expr, {"x": Fraction(2)}, ring, embed=Fraction)
        self.assertEqual(primal, Fraction(8))
        self.assertEqual(gradient["x"], Fraction(5, 2))
        self.assertEqual(reverse_adm(parse("exp(0) + 2"), {}), (3, {}))

    def test_parser_rejects_unsupported_syntax(self):
        for source in ("x ** 2", "f(x)", "sin(x, y)", "math.sin(x)", "True"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                parse(source)
        with self.assertRaises(ValueError):
            forward_ad1(parse("sin(x)"), {"x": 0}, "x")


if __name__ == "__main__":
    unittest.main()
