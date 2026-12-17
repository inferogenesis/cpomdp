"""Symbolic pieces the step modules share: the standard normal, and a float reader.

`lattice_sums` holds the same density and tail at sixty digits, under the same names.
"""

import sympy

__all__ = ["standard_normal", "to_float", "upper_tail"]


def standard_normal(point: sympy.Expr) -> sympy.Expr:
    """`φ(t) = e^{−t²/2}/√(2π)`.

    Args:
        point: `t`.

    Returns:
        The standard normal density there.
    """
    return sympy.exp(-(point**2) / 2) / sympy.sqrt(2 * sympy.pi)


def upper_tail(point: sympy.Expr) -> sympy.Expr:
    """`Φ̄(t) = P(Z > t) = erfc(t/√2)/2`, for a standard normal `Z`.

    Args:
        point: `t`.

    Returns:
        The standard normal's upper tail there.
    """
    return sympy.erfc(point / sympy.sqrt(2)) / 2


def to_float(expression: sympy.Expr) -> float:
    """An exact expression as a float, evaluated at forty digits first.

    Some of the expressions this reads are differences of nearly equal terms, so the
    evaluation runs well past float precision before the result is rounded.

    Args:
        expression: a SymPy number.

    Returns:
        The nearest float.
    """
    return float(sympy.N(expression, 40))
