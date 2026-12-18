"""The cell the derivation runs on, as exact numbers.

`research.explorations.threshold` declares `d4-family-v1` at the binding cell in floats,
since the engine runs in floats. The derivation's constants come out exact on it
(`μ* = √10`, `R₀ − κa² = 3/4`, `2πa/h_x = 4000π/3`), so this holds the same cell in
SymPy. `departure_from_declared` measures how far each exact value sits from the float
the threshold module declares, and every runnable module here asserts it is roundoff
before it prints anything. A change to the declared cell fails there rather than moving
a number in the write-up without anyone seeing.

The strip the trapezoid argument runs in is declared here too. Its width is a choice
the derivation makes, not part of the cell, but every bound downstream reads it.
"""

from typing import TYPE_CHECKING

import sympy

from research.explorations import operating_point, threshold

if TYPE_CHECKING:
    from cpomdp._lab.reference.quadrature import QuadratureGrid

__all__ = [
    "BASE_NOISE",
    "CROSSOVER_SPREAD",
    "CURVATURE",
    "GAP_BAR",
    "LARGEST_SPREAD",
    "MEASURED_BOX_DEFICIT",
    "MEASURED_ERROR",
    "OBSERVATION_HALF_WIDTH",
    "OBSERVATION_STEP",
    "PLUG_IN_NOISE",
    "POLE_HEIGHT",
    "RIDGE_MEAN",
    "SPREADS",
    "STATE_HALF_WIDTH",
    "STATE_STEP",
    "STRIP_CAP",
    "STRIP_IN_SPREADS",
    "departure_from_declared",
    "observation_noise",
    "predictive_spread",
    "require_assertions",
    "require_positive",
    "require_spread_index",
    "state_grid",
    "strip_half_width",
]

BASE_NOISE = sympy.Integer(1)
"""`R₀` of `d4-family-v1`."""

CURVATURE = sympy.Rational(1, 10)
"""`κ` at the binding cell."""

RIDGE_MEAN = sympy.sqrt(BASE_NOISE / CURVATURE)
"""`μ* = √(R₀/κ) = √10`, the prior mean the family derives."""

POLE_HEIGHT = sympy.sqrt(BASE_NOISE / CURVATURE)
"""Where `R(z)` vanishes, at `z = ±i√(R₀/κ)`.

The same number as `RIDGE_MEAN` on this family, and a different object. One is a
location on the real axis and the other a distance off it.
"""


def observation_noise(state: sympy.Expr) -> sympy.Expr:
    """`R(x) = R₀ + κx²`, at a real or a complex state.

    Args:
        state: `x`, or `z = u + iv` off the real axis.

    Returns:
        The noise variance there.
    """
    return BASE_NOISE + CURVATURE * state**2


PLUG_IN_NOISE = observation_noise(RIDGE_MEAN)
"""`R̄ = R(μ*) = 2R₀`, the noise the exact quantity's plug-in freezes."""

SPREADS = tuple(
    sympy.Rational(1, 200) * sympy.Integer(140) ** sympy.Rational(step, 14)
    for step in range(15)
)
"""The fifteen prior spreads `0.005 · 140^(j/14)`, which `geomspace` rounds."""

LARGEST_SPREAD = SPREADS[-1]
"""`σ = 7/10`, the spread every bound is worst at."""

GAP_BAR = sympy.Float(operating_point.THRESHOLD, 30) / operating_point.K_MIN
"""`T / k_min`, the most `δ_ref` may be for D1 and D2 to be tests."""

MEASURED_ERROR = 1.8e-12
"""The engine's measured discretisation error at `σ = 0.7`, in nats.

From the RESULT of 2026-09-11 in `research/gate_d4_registration.md`. The bounds are
compared with it and none is derived from it.
"""

MEASURED_BOX_DEFICIT = 1.1e-11
"""One minus the mass of `p*` the observation box caught at worst, as measured.

From the same RESULT of 2026-09-11, which gives it for the whole sweep and names no
spread. The notes take it at `σ = 0.7`.
"""

STATE_HALF_WIDTH = sympy.Rational(threshold.DECLARED.state_half_width)
"""The state box's half-width in prior spreads, 12."""

STATE_STEP = 2 * STATE_HALF_WIDTH / (threshold.DECLARED.state_nodes - 1)
"""`h_x / σ = 24/1600 = 3/200`."""

OBSERVATION_HALF_WIDTH = sympy.Rational(threshold.DECLARED.observation_half_width)
"""The observation box's half-width in predictive spreads, 9."""

OBSERVATION_STEP = (
    2 * OBSERVATION_HALF_WIDTH / (threshold.DECLARED.observation_nodes - 1)
)
"""`h_y / s_p = 18/400 = 9/200`."""

STRIP_IN_SPREADS = sympy.Integer(10)
"""The strip's half-width in prior spreads below the cap, the `c` of `a = cσ`."""

STRIP_CAP = POLE_HEIGHT / 2
"""`a_cap = √10/2`, half the distance to the pole, so `R₀ − κa_cap² = 3R₀/4` exactly."""

CROSSOVER_SPREAD = STRIP_CAP / STRIP_IN_SPREADS
"""`σ_c = √10/20`, where `cσ` reaches the cap. Not one of `SPREADS`."""


def predictive_spread(spread: sympy.Expr) -> sympy.Expr:
    """`s_p = √(σ² + R̄)`, the unit the observation box is declared in.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The plug-in predictive spread.
    """
    return sympy.sqrt(spread**2 + PLUG_IN_NOISE)


def strip_half_width(spread: sympy.Expr) -> sympy.Expr:
    """`a(σ) = min(cσ, a_cap)`, the strip every Route B bound runs in.

    Args:
        spread: the prior spread `σ`, a number.

    Returns:
        The strip's half-width `a`.
    """
    return sympy.Min(STRIP_IN_SPREADS * spread, STRIP_CAP)


def state_grid(spread: float) -> "QuadratureGrid":
    """The engine's state lattice at one spread, built as `threshold.measure_gap` does.

    `cpomdp` is imported here rather than at the top, as `research.checks.gap_identity`
    does, since it is not a declared dependency of this package.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The declared `QuadratureGrid`, `μ* ± 12σ` with 1601 nodes.
    """
    from cpomdp._lab.reference.quadrature import QuadratureGrid

    reach = threshold.DECLARED.state_half_width * spread
    return QuadratureGrid(
        lower=[threshold.RIDGE_MEAN - reach],
        upper=[threshold.RIDGE_MEAN + reach],
        counts=[threshold.DECLARED.state_nodes],
    )


def require_assertions() -> None:
    """Refuse to go on under `python -O`, which strips every `assert`.

    The checks in this package are `assert` statements. Under `-O` a module's `main`
    would print each claim and check none, so every `main` calls this first. Importing
    a module needs no assertions and is not refused.

    Raises:
        RuntimeError: if Python is running with assertions off.
    """
    if not __debug__:
        raise RuntimeError(
            "the discretisation-bound checks are assert statements, which python -O"
            " strips, so there is nothing to run"
        )


def require_positive(quantity: sympy.Expr | float, name: str) -> None:
    """Refuse a quantity the derivation takes as positive, when it is not.

    The bounds are written for a positive spread, edge distance and split. Some of
    them change value when its sign flips and some divide by it, so a zero or a
    negative one would come back as a number that bounds nothing.

    Args:
        quantity: the value. A SymPy expression with a free symbol in it passes
            unless it is known not to be positive, because the symbolic identities
            are stated with one.
        name: what the quantity is, for the message.

    Raises:
        ValueError: if `quantity` is a number that is not positive and finite. That
            takes in zero, a negative, an infinity and NaN, as a float or in SymPy.
    """
    if isinstance(quantity, sympy.Basic):
        positive_number = quantity.is_positive and quantity.is_finite
        refused = quantity.is_positive is False or (
            quantity.is_number and not positive_number
        )
    else:
        refused = not 0 < quantity < float("inf")
    if refused:
        raise ValueError(f"{name} has to be positive, and it is {quantity}")


def require_spread_index(spread_index: int) -> None:
    """Refuse an index that is not one of the declared spreads'.

    Python reads a negative index as counting from the end, so `-1` would return the
    largest spread's figures without a word.

    Args:
        spread_index: which declared spread, from 0.

    Raises:
        IndexError: if `spread_index` is negative or past the last declared spread.
    """
    if not 0 <= spread_index < len(SPREADS):
        raise IndexError(
            f"spread_index is {spread_index}, and the declared spreads run from 0 to"
            f" {len(SPREADS) - 1}"
        )


def departure_from_declared() -> float:
    """The largest relative gap between an exact value here and the declared float.

    Covers `R₀`, `κ`, `μ*`, all fifteen spreads and the two half-widths. Roundoff is
    about `1e−16`. Anything larger means the declared cell moved.

    Returns:
        The worst relative departure.
    """
    pairs = [
        (BASE_NOISE, threshold.BASE_NOISE),
        (CURVATURE, threshold.KAPPA),
        (RIDGE_MEAN, threshold.RIDGE_MEAN),
        (STATE_HALF_WIDTH, threshold.DECLARED.state_half_width),
        (OBSERVATION_HALF_WIDTH, threshold.DECLARED.observation_half_width),
        *zip(SPREADS, threshold.SPREADS, strict=True),
    ]
    return max(
        abs(float(exact) - declared) / abs(declared) for exact, declared in pairs
    )
