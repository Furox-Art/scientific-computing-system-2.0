"""Symbolic mathematics: expression trees, differentiation, LaTeX export."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping

import numpy as np
from numpy.typing import NDArray

from ._validation import finite_number, require_integer

__all__ = [
    "Expression",
    "Constant",
    "Variable",
    "Add",
    "Subtract",
    "Multiply",
    "Divide",
    "Power",
    "Negate",
    "symbol",
    "diff",
    "integrate",
    "simplify",
    "substitute",
    "evaluate",
    "to_string",
    "iter_postorder",
    "to_latex",
    "polynomial_coefficients",
    "solve_polynomial",
    "MathModel",
]


FloatArray = NDArray[np.float64]


class Expression:
    """Base class of the symbolic expression tree."""

    def __add__(self, other: object) -> Expression:
        return Add(self, _wrap(other))

    def __radd__(self, other: object) -> Expression:
        return Add(_wrap(other), self)

    def __sub__(self, other: object) -> Expression:
        return Subtract(self, _wrap(other))

    def __rsub__(self, other: object) -> Expression:
        return Subtract(_wrap(other), self)

    def __mul__(self, other: object) -> Expression:
        return Multiply(self, _wrap(other))

    def __rmul__(self, other: object) -> Expression:
        return Multiply(_wrap(other), self)

    def __truediv__(self, other: object) -> Expression:
        return Divide(self, _wrap(other))

    def __rtruediv__(self, other: object) -> Expression:
        return Divide(_wrap(other), self)

    def __pow__(self, exponent: object) -> Expression:
        return Power(self, _wrap(exponent))

    def __rpow__(self, base: object) -> Expression:
        return Power(_wrap(base), self)

    def __neg__(self) -> Expression:
        return Negate(self)

    def variables(self) -> set[str]:
        raise NotImplementedError

    def _latex(self) -> str:
        raise NotImplementedError


def _wrap(value: object) -> Expression:
    if isinstance(value, Expression):
        return value
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid symbol operand")
    if isinstance(value, (int, float)):
        return Constant(float(value))
    raise TypeError(f"cannot wrap {type(value).__name__} into an expression")


class Constant(Expression):
    """A fixed numeric literal."""

    def __init__(self, value: float) -> None:
        self.value = finite_number(value, "value")

    def variables(self) -> set[str]:
        return set()

    def _latex(self) -> str:
        text = f"{self.value:g}"
        return text


class Variable(Expression):
    """A named free variable."""

    def __init__(self, name: str) -> None:
        if not name.isidentifier():
            msg = f"variable name must be an identifier: {name!r}"
            raise ValueError(msg)
        self.name = name

    def variables(self) -> set[str]:
        return {self.name}

    def _latex(self) -> str:
        return self.name


def symbol(name: str) -> Variable:
    """Shorthand factory for a named :class:`Variable`."""
    return Variable(name)


class BinaryOp(Expression):
    """Base for binary operators."""

    operator_symbol = "?"
    latex_operator = r"\operatorname{?}"

    def __init__(self, left: Expression, right: Expression) -> None:
        self.left = left
        self.right = right

    def variables(self) -> set[str]:
        return _collect_variables(self)


class Add(BinaryOp):
    operator_symbol = "+"
    latex_operator = "+"

    def _latex(self) -> str:
        return f"{self.left._latex()} + {self.right._latex()}"


class Subtract(BinaryOp):
    operator_symbol = "-"
    latex_operator = "-"

    def _latex(self) -> str:
        return f"{self.left._latex()} - {self.right._latex()}"


class Multiply(BinaryOp):
    operator_symbol = "*"
    latex_operator = r"\cdot"

    def _latex(self) -> str:
        return rf"{_parenthesize_add(self.left)} \cdot {_parenthesize_add(self.right)}"


class Divide(BinaryOp):
    operator_symbol = "/"
    latex_operator = "/"

    def _latex(self) -> str:
        return rf"\frac{{{self.left._latex()}}}{{{self.right._latex()}}}"


class Power(BinaryOp):
    operator_symbol = "**"

    def _latex(self) -> str:
        base = (
            f"({self.left._latex()})"
            if isinstance(self.left, (Add, Subtract))
            else self.left._latex()
        )
        return f"{base}^{{{self.right._latex()}}}"


class Negate(Expression):
    """Unary negation."""

    def __init__(self, operand: Expression) -> None:
        self.operand = operand

    def variables(self) -> set[str]:
        return _collect_variables(self)

    def _latex(self) -> str:
        inner = (
            f"({self.operand._latex()})"
            if isinstance(self.operand, (Add, Subtract))
            else self.operand._latex()
        )
        return f"-{inner}"


def _parenthesize_add(expr: Expression) -> str:
    text = expr._latex()
    if isinstance(expr, (Add, Subtract)):
        return f"({text})"
    return text


# ------------------------------------------------------------ operations ----
def _collect_variables(root: Expression) -> set[str]:
    """Collect variable names iteratively (deep trees cannot overflow the stack)."""
    found: set[str] = set()
    stack: list[Expression] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, Variable):
            found.add(node.name)
        elif isinstance(node, BinaryOp):
            stack.append(node.left)
            stack.append(node.right)
        elif isinstance(node, Negate):
            stack.append(node.operand)
    return found


def diff(expression: Expression, variable: str) -> Expression:
    """Symbolic partial derivative of ``expression`` w.r.t. ``variable`` (iterative)."""
    computed: dict[int, Expression] = {}
    stack: list[tuple[Expression, bool]] = [(expression, False)]
    while stack:
        node, expanded = stack.pop()
        if isinstance(node, Constant):
            computed[id(node)] = Constant(0.0)
            continue
        if isinstance(node, Variable):
            computed[id(node)] = Constant(1.0 if node.name == variable else 0.0)
            continue
        if not expanded:
            if isinstance(node, Negate):
                stack.append((node, True))
                stack.append((node.operand, False))
            elif isinstance(node, BinaryOp):
                stack.append((node, True))
                stack.append((node.left, False))
                stack.append((node.right, False))
            else:
                raise NotImplementedError(f"differentiation not defined for {type(node).__name__}")
            continue
        if isinstance(node, Negate):
            computed[id(node)] = Negate(computed[id(node.operand)])
        elif isinstance(node, Add):
            computed[id(node)] = Add(computed[id(node.left)], computed[id(node.right)])
        elif isinstance(node, Subtract):
            computed[id(node)] = Subtract(computed[id(node.left)], computed[id(node.right)])
        elif isinstance(node, Multiply):
            computed[id(node)] = Add(
                Multiply(computed[id(node.left)], node.right),
                Multiply(node.left, computed[id(node.right)]),
            )
        elif isinstance(node, Divide):
            numerator = Subtract(
                Multiply(computed[id(node.left)], node.right),
                Multiply(node.left, computed[id(node.right)]),
            )
            computed[id(node)] = Divide(numerator, Power(node.right, Constant(2.0)))
        else:  # Power
            assert isinstance(node, Power)
            if isinstance(node.right, Constant):
                reduced_power = Power(node.left, Constant(node.right.value - 1.0))
                computed[id(node)] = Multiply(
                    Multiply(node.right, reduced_power),
                    computed[id(node.left)],
                )
            elif isinstance(node.left, Constant):
                log_term = Multiply(Constant(math.log(node.left.value)), node)
                computed[id(node)] = Multiply(log_term, computed[id(node.right)])
            else:
                raise NotImplementedError(
                    "d/dx u(x)^v(x): take logarithms or provide a numeric base"
                )
    return computed[id(expression)]


def integrate(expression: Expression, variable: str) -> Expression:
    """Symbolic indefinite integral of a polynomial expression w.r.t. ``variable``.

    Handles sums, constant factors, powers with numeric exponents (except
    ``x**-1``) and plain variables; anything else raises ``NotImplementedError``.
    The integration constant is omitted.
    """
    if isinstance(expression, Constant):
        return Multiply(expression, Variable(variable))
    if isinstance(expression, Variable):
        if expression.name == variable:
            return Divide(Power(Variable(variable), Constant(2.0)), Constant(2.0))
        return Multiply(expression, Variable(variable))
    if isinstance(expression, Negate):
        return Negate(integrate(expression.operand, variable))
    if isinstance(expression, Add):
        return Add(integrate(expression.left, variable), integrate(expression.right, variable))
    if isinstance(expression, Subtract):
        return Subtract(integrate(expression.left, variable), integrate(expression.right, variable))
    if isinstance(expression, Multiply):
        left_free = variable in expression.left.variables()
        right_free = variable in expression.right.variables()
        if not left_free and not right_free:
            return Multiply(expression, Variable(variable))
        if not left_free:
            return Multiply(expression.left, integrate(expression.right, variable))
        if not right_free:
            return Multiply(integrate(expression.left, variable), expression.right)
        # Both factors depend on the variable (e.g. x*x): expand as a
        # polynomial when possible and integrate term by term.
        try:
            coefficients = _poly_coefficients(expression, variable)
        except ValueError:
            raise NotImplementedError(
                "integration of x*x style products needs expansion first"
            ) from None
        if len(coefficients) > 4096:
            raise NotImplementedError("integration of x*x style products needs expansion first")
        result: Expression = Constant(0.0)
        for power, coeff in enumerate(coefficients):
            if coeff == 0.0:
                continue
            result = Add(
                result,
                Divide(
                    Multiply(
                        Constant(coeff), Power(Variable(variable), Constant(float(power + 1)))
                    ),
                    Constant(float(power + 1)),
                ),
            )
        return result
    if isinstance(expression, Power):
        base = expression.left
        exponent = expression.right
        if isinstance(base, Variable) and base.name == variable and isinstance(exponent, Constant):
            if math.isclose(exponent.value, -1.0):
                raise NotImplementedError("integral of 1/x is out of scope")
            new_power = Power(base, Constant(exponent.value + 1.0))
            return Divide(new_power, Constant(exponent.value + 1.0))
        if variable not in expression.variables():
            return Multiply(expression, Variable(variable))
        raise NotImplementedError("unsupported power pattern in integral")
    if isinstance(expression, Divide):
        numerator_free = variable in expression.left.variables()
        denominator_free = variable in expression.right.variables()
        if not denominator_free:
            return Divide(integrate(expression.left, variable), expression.right)
        if not numerator_free and isinstance(expression.right, Variable):
            raise NotImplementedError("integral of 1/x is out of scope")
        raise NotImplementedError("unsupported division pattern in integral")
    raise NotImplementedError(f"integration not defined for {type(expression).__name__}")


def polynomial_coefficients(expression: Expression, variable: str) -> FloatArray:
    """Coefficients (ascending powers) of the polynomial in ``variable``.

    Raises ``ValueError`` when the expression is not a polynomial in the
    requested variable.
    """
    return np.asarray(_poly_coefficients(expression, variable), dtype=float)


def _poly_coefficients(expression: Expression, variable: str) -> list[float]:
    if isinstance(expression, Constant):
        return [expression.value]
    if isinstance(expression, Variable):
        return [0.0, 1.0] if expression.name == variable else _raise_not_polynomial(expression)
    if isinstance(expression, Negate):
        return [-c for c in _poly_coefficients(expression.operand, variable)]
    if isinstance(expression, Add):
        left = _poly_coefficients(expression.left, variable)
        right = _poly_coefficients(expression.right, variable)
        size = max(len(left), len(right))
        left += [0.0] * (size - len(left))
        right += [0.0] * (size - len(right))
        return [a + b for a, b in zip(left, right, strict=True)]
    if isinstance(expression, Subtract):
        left = _poly_coefficients(expression.left, variable)
        right = _poly_coefficients(expression.right, variable)
        size = max(len(left), len(right))
        left += [0.0] * (size - len(left))
        right += [0.0] * (size - len(right))
        return [a - b for a, b in zip(left, right, strict=True)]
    if isinstance(expression, Multiply):
        left = _poly_coefficients(expression.left, variable)
        right = _poly_coefficients(expression.right, variable)
        result = [0.0] * (len(left) + len(right) - 1)
        for i, a in enumerate(left):
            for j, b in enumerate(right):
                result[i + j] += a * b
        return result
    if isinstance(expression, Divide):
        divisor = _is_constant_value(expression.right)
        if divisor is not None and abs(divisor) > 0:
            return [c / divisor for c in _poly_coefficients(expression.left, variable)]
        return _raise_not_polynomial(expression)
    if isinstance(expression, Power):
        if isinstance(expression.left, Variable) and expression.left.name == variable:
            if isinstance(expression.right, Constant):
                power = int(round(expression.right.value))
                if power >= 0 and math.isclose(expression.right.value, float(power)):
                    coeffs = [0.0] * (power + 1)
                    coeffs[power] = 1.0
                    return coeffs
        return _raise_not_polynomial(expression)
    return _raise_not_polynomial(expression)


def _is_constant_value(expression: Expression) -> float | None:
    if isinstance(expression, Constant):
        return expression.value
    return None


def _raise_not_polynomial(expression: Expression) -> list[float]:
    msg = f"expression is not a polynomial: {type(expression).__name__}"
    raise ValueError(msg)


def solve_polynomial(
    lhs: Expression,
    rhs: Expression,
    unknown: str,
    real_only: bool = False,
) -> NDArray[np.float64] | NDArray[np.complex128]:
    """Roots of ``lhs = rhs`` treated as a polynomial in ``unknown``.

    Returns complex roots (ascending powers input); with ``real_only`` only
    the real roots are returned, sorted ascending.
    """
    combined = Subtract(lhs, rhs)
    coefficients = np.asarray(_poly_coefficients(combined, unknown), dtype=float)
    degree = coefficients.size - 1
    while degree > 0 and math.isclose(coefficients[degree], 0.0):
        degree -= 1
    if degree >= 1:
        # numpy expects descending powers; our tree walk produces ascending.
        return_array: NDArray[np.complex128] = np.roots(coefficients[: degree + 1][::-1]).astype(
            np.complex128
        )
    else:
        return_array = np.zeros(0, dtype=np.complex128)
    if real_only:
        reals = return_array[np.abs(return_array.imag) < 1e-9].real
        return np.sort(np.asarray(reals, dtype=np.float64))
    return return_array


def simplify(expression: Expression, max_rounds: int = 8) -> Expression:
    """Apply algebraic simplification rules until stable."""
    current = expression
    for _ in range(max_rounds):
        simplified = _simplify_once(current)
        if _signature(simplified) == _signature(current):
            return simplified
        current = simplified
    return current


def _simplify_once(expression: Expression) -> Expression:
    if isinstance(expression, (Constant, Variable)):
        return expression
    if isinstance(expression, Negate):
        operand = _simplify_once(expression.operand)
        if isinstance(operand, Constant):
            return Constant(-operand.value)
        if isinstance(operand, Negate):
            return operand.operand
        return Negate(operand)

    if not isinstance(expression, BinaryOp):
        return expression
    left = _simplify_once(expression.left)
    right = _simplify_once(expression.right)

    if isinstance(left, Constant) and isinstance(right, Constant):
        if isinstance(expression, Divide) and right.value == 0.0:
            return _rebuild(type(expression), left, right)
        if (
            isinstance(expression, Power)
            and left.value < 0.0
            and not float(right.value).is_integer()
        ):
            return _rebuild(type(expression), left, right)
        rebuilt = _rebuild(type(expression), left, right)
        return Constant(evaluate(rebuilt, {}))

    if isinstance(expression, Add):
        if isinstance(left, Constant) and left.value == 0.0:
            return right
        if isinstance(right, Constant) and right.value == 0.0:
            return left
    if isinstance(expression, Subtract):
        if isinstance(right, Constant) and right.value == 0.0:
            return left
        if _signature(left) == _signature(right):
            return Constant(0.0)
    if isinstance(expression, Multiply):
        if (isinstance(left, Constant) and left.value == 0.0) or (
            isinstance(right, Constant) and right.value == 0.0
        ):
            return Constant(0.0)
        if isinstance(left, Constant) and left.value == 1.0:
            return right
        if isinstance(right, Constant) and right.value == 1.0:
            return left
    if isinstance(expression, Divide):
        if (
            isinstance(left, Constant)
            and left.value == 0.0
            and not (isinstance(right, Constant) and right.value == 0.0)
        ):
            return Constant(0.0)
        if isinstance(right, Constant) and right.value == 1.0:
            return left
        if _signature(left) == _signature(right):
            return Constant(1.0)
    if isinstance(expression, Power):
        if isinstance(right, Constant) and right.value == 1.0:
            return left
        if isinstance(right, Constant) and right.value == 0.0:
            return Constant(1.0)

    return _rebuild(type(expression), left, right)


def _rebuild(operator_type: type[BinaryOp], left: Expression, right: Expression) -> Expression:
    return operator_type(left, right)


def _signature(expression: Expression) -> str:
    try:
        return to_string(expression)
    except NotImplementedError:
        return f"#unknown-{id(expression)}"


def to_string(expression: Expression) -> str:
    """Plain-text rendering used for structural comparison and printing."""
    if isinstance(expression, Constant):
        return f"#({expression.value:g})"
    if isinstance(expression, Variable):
        return expression.name
    if isinstance(expression, Negate):
        return f"(~{to_string(expression.operand)})"
    if isinstance(expression, BinaryOp):
        inner = f"{to_string(expression.left)} {expression.operator_symbol} {to_string(expression.right)}"
        return f"({inner})"
    raise NotImplementedError(type(expression).__name__)


def substitute(expression: Expression, replacements: Mapping[str, object]) -> Expression:
    """Replace variables with values or other expressions."""

    def walk(node: Expression) -> Expression:
        if isinstance(node, Constant):
            return node
        if isinstance(node, Variable):
            if node.name in replacements:
                return _wrap(replacements[node.name])
            return node
        if isinstance(node, Negate):
            return Negate(walk(node.operand))
        if isinstance(node, BinaryOp):
            return _rebuild(type(node), walk(node.left), walk(node.right))
        raise NotImplementedError(type(node).__name__)

    return simplify(walk(expression))


def evaluate(expression: Expression, environment: dict[str, float]) -> float:
    """Numerically evaluate the expression under a variable binding (iterative)."""
    values: dict[int, float] = {}
    stack: list[tuple[Expression, bool]] = [(expression, False)]
    while stack:
        node, expanded = stack.pop()
        if isinstance(node, Constant):
            values[id(node)] = node.value
            continue
        if isinstance(node, Variable):
            if node.name not in environment:
                msg = f"unbound variable: {node.name}"
                raise KeyError(msg)
            values[id(node)] = finite_number(
                environment[node.name], f"value for variable {node.name!r}"
            )
            continue
        if not expanded:
            if isinstance(node, Negate):
                stack.append((node, True))
                stack.append((node.operand, False))
            elif isinstance(node, BinaryOp):
                stack.append((node, True))
                stack.append((node.left, False))
                stack.append((node.right, False))
            else:
                raise NotImplementedError(type(node).__name__)
            continue
        if isinstance(node, Negate):
            values[id(node)] = -values[id(node.operand)]
        elif isinstance(node, Add):
            values[id(node)] = float(values[id(node.left)] + values[id(node.right)])
        elif isinstance(node, Subtract):
            values[id(node)] = float(values[id(node.left)] - values[id(node.right)])
        elif isinstance(node, Multiply):
            values[id(node)] = float(values[id(node.left)] * values[id(node.right)])
        elif isinstance(node, Divide):
            values[id(node)] = float(values[id(node.left)] / values[id(node.right)])
        else:  # Power
            assert isinstance(node, Power)
            try:
                values[id(node)] = float(values[id(node.left)] ** values[id(node.right)])
            except (OverflowError, ZeroDivisionError) as exc:
                raise ValueError("power result is not finite") from exc
    return values[id(expression)]


def iter_postorder(expression: Expression) -> Iterator[Expression]:
    """Yield expression nodes depth-first, children before parents (iterative)."""
    stack: list[tuple[Expression, bool]] = [(expression, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            yield node
            continue
        stack.append((node, True))
        if isinstance(node, Negate):
            stack.append((node.operand, False))
        elif isinstance(node, BinaryOp):
            stack.append((node.right, False))
            stack.append((node.left, False))


def to_latex(expression: Expression) -> str:
    """Render the expression as a LaTeX fragment."""
    return expression._latex()


class MathModel:
    """Equation-centric modelling helper built on the expression tree."""

    def __init__(self, equation_lhs: Expression, equation_rhs: Expression) -> None:
        self.equation = simplify(Subtract(equation_lhs, equation_rhs))

    @classmethod
    def from_formula(cls, lhs: Expression, rhs: Expression) -> MathModel:
        return cls(lhs, rhs)

    def residual(self, bindings: dict[str, float]) -> float:
        """Evaluate LHS - RHS under complete variable bindings."""
        substituted = substitute(self.equation, dict(bindings))
        return evaluate(substituted, {})

    def solve_equation(
        self,
        unknown: str,
        target_value: float,
        known: dict[str, float],
        initial_guess: float = 1.0,
    ) -> float:
        """Solve for ``unknown`` so that LHS equals ``target_value`` (Newton)."""

        def root_function(value: float) -> float:
            bindings = dict(known)
            bindings[unknown] = float(value)
            try:
                substituted = substitute(self.equation, bindings)
                return evaluate(substituted, {})
            except (ZeroDivisionError, ValueError):
                return float("inf")

        guess = initial_guess
        for _ in range(60):
            function_value = root_function(guess) - target_value
            step = 1e-7 * max(1.0, abs(guess))
            derivative_value = (root_function(guess + step) - root_function(guess - step)) / (
                2 * step
            )
            if abs(derivative_value) < 1e-14:
                break
            next_guess = guess - function_value / derivative_value
            if abs(next_guess - guess) < 1e-12 * max(1.0, abs(guess)):
                guess = next_guess
                break
            guess = next_guess
        if not math.isfinite(guess):
            raise RuntimeError("solve_equation did not converge to a finite value")
        residual = root_function(guess) - target_value
        if not math.isfinite(residual) or abs(residual) > 1e-6 * max(1.0, abs(target_value)):
            raise RuntimeError(
                f"solve_equation did not converge: residual={residual!r} at x={guess!r}"
            )
        return float(guess)

    def fit_parameters(
        self,
        parameters: dict[str, float],
        observations: list[tuple[dict[str, float], float]],
        learning_rate: float = 1e-3,
        epochs: int = 500,
    ) -> dict[str, float]:
        """Grid-free least-squares refinement of free parameters by GD."""
        if not observations:
            raise ValueError("observations must be non-empty")
        learning_rate = finite_number(learning_rate, "learning_rate")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        epochs = require_integer(epochs, "epochs")
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        current = dict(parameters)
        for _ in range(epochs):
            gradient: dict[str, float] = {name: 0.0 for name in current}
            for known, target in observations:
                predicted_bindings = {**known, **current}
                substituted = substitute(self.equation, predicted_bindings)
                error = evaluate(substituted, {}) - target
                for name in current:
                    probe = dict(predicted_bindings)
                    probe[name] += 1e-6
                    bumped = evaluate(substitute(self.equation, probe), {})
                    gradient[name] += 2.0 * error * (bumped - evaluate(substituted, {})) / 1e-6
            for name in current:
                current[name] -= learning_rate * gradient[name] / len(observations)
        return current
