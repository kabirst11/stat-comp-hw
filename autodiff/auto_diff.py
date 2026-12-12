import ast
import math
from dataclasses import dataclass
from operator import add, mul
from typing import Callable, Mapping


@dataclass(frozen=True)
class Expr:
    tag: str
    args: tuple


def Var(name):
    return Expr("var", (name,))


ZERO = Expr("zero", ())
ONE = Expr("one", ())


def Plus(left, right):
    return Expr("plus", (left, right))


def Times(left, right):
    return Expr("times", (left, right))


def Unary(name, operand):
    return Expr("unary", (name, operand))


def parse(source):
    """Parse numeric literals, variables, arithmetic, and supported unary calls."""
    def convert(node):
        match node:
            case ast.Name(id=name):
                return Var(name)
            case ast.Constant(value=value) if type(value) in (int, float):
                if value == 0:
                    return ZERO
                if value == 1:
                    return ONE
                return Expr("constant", (value,))
            case ast.BinOp(left=left, op=ast.Add(), right=right):
                return Plus(convert(left), convert(right))
            case ast.BinOp(left=left, op=ast.Sub(), right=right):
                return Plus(convert(left), Unary("negate", convert(right)))
            case ast.BinOp(left=left, op=ast.Mult(), right=right):
                return Times(convert(left), convert(right))
            case ast.BinOp(left=left, op=ast.Div(), right=right):
                return Times(convert(left), Unary("recip", convert(right)))
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                return Unary("negate", convert(operand))
            case ast.Call(func=ast.Name(id=name), args=[operand], keywords=[]) if name in ELEMENTARY:
                return Unary(name, convert(operand))
            case _:
                raise ValueError("unsupported expression")

    return convert(ast.parse(source, mode="eval").body)


@dataclass(frozen=True)
class Semiring:
    zero: object
    one: object
    plus: Callable
    times: Callable


NUMERIC = Semiring(0, 1, add, mul)
SYMBOLIC = Semiring(ZERO, ONE, Plus, Times)


@dataclass(frozen=True)
class ExprAlgebra:
    ring: Semiring
    variable: Callable
    constant: Callable
    unary: Callable


def fold_expr(expr, algebra):
    ring = algebra.ring

    def visit(node):
        match node.tag, node.args:
            case "var", (name,):
                return algebra.variable(name)
            case "zero", ():
                return ring.zero
            case "one", ():
                return ring.one
            case "constant", (value,):
                return algebra.constant(value)
            case "plus", (left, right):
                return ring.plus(visit(left), visit(right))
            case "times", (left, right):
                return ring.times(visit(left), visit(right))
            case "unary", (name, operand):
                return algebra.unary(name, visit(operand))
            case _:
                raise ValueError(f"invalid expression node: {node!r}")

    return visit(expr)


def _identity(value):
    return value


def _requires_extended_expression(*_):
    raise ValueError("expected Expr1 with variables, 0, 1, addition, and multiplication")


def eval1(expr, point: Mapping, ring=NUMERIC):
    return fold_expr(expr, ExprAlgebra(
        ring, point.__getitem__, _requires_extended_expression, _requires_extended_expression
    ))


@dataclass(frozen=True)
class Dual:
    primal: object
    tangent: object


@dataclass(frozen=True)
class Nagata:
    primal: object
    tangent: object


@dataclass(frozen=True)
class Module:
    zero: object
    add: Callable
    scale: Callable
    delta: Callable


def _pair_ring(ring, module, pair):
    def plus(left, right):
        return pair(
            ring.plus(left.primal, right.primal),
            module.add(left.tangent, right.tangent),
        )

    def times(left, right):
        return pair(
            ring.times(left.primal, right.primal),
            module.add(
                module.scale(right.primal, left.tangent),
                module.scale(left.primal, right.tangent),
            ),
        )

    return Semiring(pair(ring.zero, module.zero), pair(ring.one, module.zero), plus, times)


def _dual_ad1(expr, variable, value_of, ring):
    def delta(name):
        return ring.one if name == variable else ring.zero

    module = Module(ring.zero, ring.plus, ring.times, delta)
    algebra = ExprAlgebra(
        _pair_ring(ring, module, Dual),
        lambda name: Dual(value_of(name), delta(name)),
        _requires_extended_expression,
        _requires_extended_expression,
    )
    return fold_expr(expr, algebra)


def symbolic_d1(expr, variable):
    return _dual_ad1(expr, variable, Var, SYMBOLIC)


def forward_ad1(expr, point, variable, ring=NUMERIC):
    return _dual_ad1(expr, variable, point.__getitem__, ring)


class SparseGradient(dict):
    def __init__(self, zero, values=()):
        super().__init__(values)
        self.zero = zero

    def __missing__(self, key):
        return self.zero


def sparse_module(ring=NUMERIC):
    def plus(left, right):
        result = SparseGradient(ring.zero, left)
        for name, value in right.items():
            result[name] = ring.plus(result[name], value)
        return result

    def scale(coefficient, gradient):
        return SparseGradient(ring.zero, (
            (name, ring.times(coefficient, value)) for name, value in gradient.items()
        ))

    def delta(name):
        return SparseGradient(ring.zero, {name: ring.one})

    return Module(SparseGradient(ring.zero), plus, scale, delta)


def abstract_ad1(expr, point, module, ring=NUMERIC):
    return fold_expr(expr, ExprAlgebra(
        _pair_ring(ring, module, Nagata),
        lambda name: Nagata(point[name], module.delta(name)),
        _requires_extended_expression,
        _requires_extended_expression,
    ))


def forward_ad1s(expr, point, ring=NUMERIC):
    return abstract_ad1(expr, point, sparse_module(ring), ring)


def _reverse_sparse_module(ring):
    sparse = sparse_module(ring)

    def plus(left, right):
        return lambda seed: sparse.add(left(seed), right(seed))

    def scale(coefficient, pullback):
        return lambda seed: pullback(ring.times(coefficient, seed))

    def delta(name):
        return lambda seed: SparseGradient(ring.zero, {name: seed})

    return Module(lambda seed: SparseGradient(ring.zero), plus, scale, delta)


def reverse_ad1s(expr, point, ring=NUMERIC):
    return abstract_ad1(expr, point, _reverse_sparse_module(ring), ring)


def _exp_derivative(x):
    value = math.exp(x)
    return value, value


def _recip_derivative(x):
    value = 1 / x
    return value, -value * value


ELEMENTARY = {
    "exp": _exp_derivative,
    "log": lambda x: (math.log(x), 1 / x),
    "sin": lambda x: (math.sin(x), math.cos(x)),
    "cos": lambda x: (math.cos(x), -math.sin(x)),
    "negate": lambda x: (-x, -1),
    "recip": _recip_derivative,
}


def scalar_eval(expr, point, ring=NUMERIC, *, embed=_identity, elementary=None):
    if elementary is None:
        elementary = ELEMENTARY
    algebra = ExprAlgebra(
        ring, point.__getitem__, embed, lambda name, x: elementary[name](x)[0]
    )
    return fold_expr(expr, algebra)


def abstract_ad(expr, point, module, ring=NUMERIC, *, embed=_identity, elementary=None):
    if elementary is None:
        elementary = ELEMENTARY

    def unary(name, operand):
        value, derivative = elementary[name](operand.primal)
        return Nagata(value, module.scale(derivative, operand.tangent))

    algebra = ExprAlgebra(
        _pair_ring(ring, module, Nagata),
        lambda name: Nagata(point[name], module.delta(name)),
        lambda value: Nagata(embed(value), module.zero),
        unary,
    )
    return fold_expr(expr, algebra)


def reverse_module(ring=NUMERIC):
    def plus(left, right):
        return lambda seed, gradient: right(seed, left(seed, gradient))

    def scale(coefficient, pullback):
        return lambda seed, gradient: pullback(ring.times(coefficient, seed), gradient)

    def delta(name):
        def accumulate(seed, gradient):
            gradient[name] = ring.plus(gradient.get(name, ring.zero), seed)
            return gradient

        return accumulate

    return Module(lambda seed, gradient: gradient, plus, scale, delta)


def reverse_adm(expr, point, ring=NUMERIC, *, embed=_identity, elementary=None):
    result = abstract_ad(
        expr, point, reverse_module(ring), ring, embed=embed, elementary=elementary
    )
    gradient = result.tangent(ring.one, SparseGradient(ring.zero))
    return result.primal, gradient
