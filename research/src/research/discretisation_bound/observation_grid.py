"""Pages 36 to 43 of the derivation: the observation grid, parts A to D (step 1.8).

The engine averages over 401 reading nodes with the trapezoid rule. Both sums of the
reported value are bounded, the total predictive mass and the predictive-weighted
divergence. The divergence holds `log p*(y)`, which stops being analytic wherever `p*`
has a complex zero, so Route B's strip would need `p*` zero-free along the whole line.
The notes take Euler–Maclaurin on the box instead (their Decision 4), turn derivatives
into sizes with Cauchy's estimate, and prove Lemma 3: `p*` has no zero on a rectangle
`Ω` around the box. Run::

    uv run --no-sync python -m research.discretisation_bound.observation_grid

What is checked, in the notes' order:

1. **Part A, the two integrands.** `G` term by term, with its constant.
2. **Part B, the error formula.** `B_2m − B_2m(t)` keeps one sign on the unit interval
   and integrates to `B_2m`, exactly, for `m ≤ 25`. The remainder bound and the whole
   error formula on a test function whose derivatives and sizes are known. Both
   Cauchy substitutions. The ranges of `h/r` and the largest usable radius.
3. **Part C, `p*` off the real axis.** The likelihood's ratio at a complex reading, and
   that the mean pull is minus the slope of `log p*`.
4. **Part D, Lemma 3.** `D2` on the rectangle. The slope identity for `V` from the rule
   for differentiating a posterior average, with a finite-difference check. The cap on
   the pull as an identity with a square for a remainder. The arithmetic of the
   gap-filling argument. `D5`'s logarithm and its bound. The lemma itself, on a grid
   over the rectangle.

The lemma's checks over `Ω` are float quadrature on a grid, which corroborates and does
not prove. `remainder_margin` and `error_formula_margin` test the error formula at sixty
digits, and Part B's order and root are found at thirty, so they are accurate and not
certified. The proof is the notes' argument plus the certified values of `V`, which
`pull_variance` computes with ball arithmetic. The sizes `M_Ω` and `M_edge` and the
numbers that follow from them are parts E and F, which `integrand_sizes` checks.
"""

import dataclasses
import math

import mpmath
import numpy as np
import sympy

from research.discretisation_bound import cell, lattice_sums, predictive
from research.discretisation_bound.lattice_sums import MP
from research.explorations import threshold

__all__ = [
    "CERTIFIED_CAP",
    "CERTIFIED_STEP",
    "LEMMA_FLOOR",
    "LOG_FLOOR_CAP",
    "PAGE_GAP_FILLING",
    "PULL_SHIFT",
    "RADIUS",
    "RECTANGLE_CHECKS",
    "VARIANCE_CAP",
    "ErrorFormula",
    "RectangleReport",
    "bernoulli_failures",
    "contour_factor_residual",
    "error_formula",
    "error_formula_margin",
    "gap_filling_chain",
    "largest_radius",
    "lemma_constant",
    "log_ratio_residuals",
    "main",
    "off_axis_ratio_residual",
    "pull_cap_residual",
    "pull_is_log_slope_residual",
    "rectangle_checks",
    "remainder_attained_residual",
    "remainder_margin",
    "smallest_remainder_order",
    "step_over_radius",
    "substitution_residuals",
    "variance_slope_residual",
]

RADIUS = sympy.Rational(2, 5)
"""`r = 0.4`, the disc radius and the rectangle's margin past the box."""

VARIANCE_CAP = 10
"""The `V ≤ 10` that `D3` assumes and `D4` establishes."""

LEMMA_FLOOR = sympy.Rational(1167, 10000)
"""Lemma 3's constant: `|p*(u + iη)| ≥ 0.1167·p*(u)` on the rectangle."""

CERTIFIED_STEP = sympy.Rational(1, 25)
"""The spacing of the readings `V` is certified at, `0.04`. `pull_variance` reads it."""

CERTIFIED_CAP = sympy.Rational(309, 1000)
"""The notes' figure for the largest upper end of `V` on that grid, `0.309`."""

PULL_SHIFT = 1 / (2 * sympy.sqrt(cell.CURVATURE))
"""`1/(2√κ)`, the most `|x|/R(x)` can be, so `|ψ| ≤ |u| + 1/(2√κ)`."""

LOG_FLOOR_CAP = sympy.Rational(215, 100)
"""`2.15`, the notes' cap on `log(1/0.1167)` in `D5`'s bound."""

PAGE_GAP_FILLING = {
    "reach": sympy.Rational(1779, 100),
    "pull_shift": sympy.Rational(15812, 10000),
    "pull_cap": sympy.Rational(1938, 100),
    "slope_cap": sympy.Integer(391),
    "filled": sympy.Rational(813, 100),
}
"""`D4`'s chain of figures. The page rounds each up and carries it to the next."""

_TEST_RATE = sympy.Rational(1, 2) + sympy.I
"""The test function is `Re e^{cz}` with `c = ½ + i`, so every derivative is known."""

_HEIGHTS = np.array([-0.4, -0.3, -0.15, 0.0, 0.15, 0.3, 0.4])
"""The imaginary parts `η` the rectangle is sampled at."""

RECTANGLE_CHECKS = (
    "growth",
    "average",
    "real_part",
    "lemma",
    "pull",
    "inverse_noise",
    "log_slope",
    "variance_slope",
    "slope_cap",
    "principal_branch",
    "log_cap",
)
"""The statements `rectangle_checks` signs, in the order it reports them."""

_LARGEST_ORDER_SEARCHED = 39
"""The largest `m` `smallest_remainder_order` looks at."""

_ROUNDOFF = 1e-12
_AGREEMENT = 1e-9
_NUDGE = 1e-4
_SLOPE_TOLERANCE = 1e-6


def log_ratio_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """Part A: `log q_y − log π − log N` against `G`, and the constant's two forms.

    `x = m_y + √v·τ`, with the exact `v = 2σ²/s_p²`.

    Returns:
        The residual of `G`, and `½log(2πσ²/v) − ½log(πs_p²)`, simplified. Both zero.
    """
    width = sympy.Symbol("tau", real=True)
    observation, mean = sympy.symbols("y m_y", real=True)
    spread = sympy.Symbol("sigma", positive=True)
    scale = cell.predictive_spread(spread)
    variance = 2 * spread**2 / scale**2  # v
    state = mean + sympy.sqrt(variance) * width
    noise = cell.observation_noise(state)

    def log_normal(point, centre, spread_squared):
        return -sympy.log(2 * sympy.pi * spread_squared) / 2 - (point - centre) ** 2 / (
            2 * spread_squared
        )

    direct = (
        log_normal(state, mean, variance)
        - log_normal(state, cell.RIDGE_MEAN, spread**2)
        - log_normal(observation, state, noise)
    )
    assembled = (
        sympy.log(sympy.pi * scale**2) / 2
        - width**2 / 2
        + (state - cell.RIDGE_MEAN) ** 2 / (2 * spread**2)
        + sympy.log(noise) / 2
        + (observation - state) ** 2 / (2 * noise)
    )
    constant = (
        sympy.log(2 * sympy.pi * spread**2 / variance) / 2
        - sympy.log(sympy.pi * scale**2) / 2
    )
    return (
        sympy.simplify(sympy.expand_log(direct - assembled, force=True)),
        sympy.simplify(sympy.expand_log(constant, force=True)),
    )


def bernoulli_failures(largest_order: int) -> list[int]:
    """Part B: where the two facts about `B_2m − B_2m(t)` fail, if anywhere.

    The remainder bound needs the polynomial to keep one sign on the unit interval and
    to integrate to `B_2m` there. The sign is decided exactly: the polynomial is
    `t(1 − t)` or `t²(1 − t)²` times a quotient, and Sturm's theorem counts the
    quotient's roots in `[0, 1]`.

    Args:
        largest_order: the largest `m` to check.

    Returns:
        Each `m` from 1 to `largest_order` at which either fact fails. Empty if both
        hold throughout.
    """
    point = sympy.Symbol("t")
    failures = []
    for order in range(1, largest_order + 1):
        number = sympy.bernoulli(2 * order)
        difference = sympy.Poly(number - sympy.bernoulli(2 * order, point), point)
        vanishing = point * (1 - point) if order == 1 else (point * (1 - point)) ** 2
        quotient, remainder = sympy.div(difference, sympy.Poly(vanishing, point))
        keeps_sign = remainder.is_zero and quotient.count_roots(0, 1) == 0
        integrates = sympy.integrate(difference.as_expr(), (point, 0, 1)) == number
        if not (keeps_sign and integrates):
            failures.append(order)
    return failures


def _test_rate() -> mpmath.mpc:
    """`c`, in `MP`."""
    return MP.mpc(
        lattice_sums.to_precise(sympy.re(_TEST_RATE)),
        lattice_sums.to_precise(sympy.im(_TEST_RATE)),
    )


def _test_function(order: int, point: mpmath.mpf) -> mpmath.mpf:
    """The `order`-th derivative of `Re e^{cz}` at a real point, in `MP`."""
    rate = _test_rate()
    return (rate**order * MP.exp(rate * point)).real


def _bernoulli(index: int) -> mpmath.mpf:
    """The Bernoulli number `B_index`, in `MP`."""
    return lattice_sums.to_precise(sympy.bernoulli(index))


def _box(spread_index: int) -> tuple[mpmath.mpf, mpmath.mpf, mpmath.mpf]:
    """The observation box's two ends and its step, at one declared spread."""
    spread = lattice_sums.precise_spread(spread_index)
    reach = lattice_sums.observation_reach(spread)
    return (
        lattice_sums.RIDGE_MEAN - reach,
        lattice_sums.RIDGE_MEAN + reach,
        lattice_sums.observation_step(spread),
    )


def _trapezoid_error(spread_index: int) -> mpmath.mpf:
    """The trapezoid sum of the test function over the box, less its integral."""
    lower, upper, step = _box(spread_index)
    nodes = lattice_sums.observation_nodes(lattice_sums.precise_spread(spread_index))
    values = [_test_function(0, node) for node in nodes]
    total = step * (MP.fsum(values) - (values[0] + values[-1]) / 2)
    rate = _test_rate()
    integral = ((MP.exp(rate * upper) - MP.exp(rate * lower)) / rate).real
    return total - integral


def _require_order(order: int) -> None:
    """Refuse an Euler–Maclaurin order `m` below one, which names no remainder."""
    if order < 1:
        raise ValueError(f"the order m must be at least 1, got {order}")


def remainder_attained_residual(order: int) -> sympy.Expr:
    """Part B: the remainder bound is an equality for `f(x) = (x − a)^{2m}`.

    `f^{(2m)}` is the constant `(2m)!`, so `B_2m − B_2m(t)` is integrated against a
    constant and the bound `(b − a)·h^{2m}·|B_2m|/(2m)!·max|f^{(2m)}|` is attained.
    In units of `h^{2m+1}`, with the box's `N` intervals, the remainder is `N·B_2m`
    exactly. This is rational arithmetic, so a wrong factor anywhere in the formula
    shows as a non-zero residual, which a loose test function would hide.

    Args:
        order: `m`, at least 1.

    Returns:
        The remainder less `N·B_2m`, in units of `h^{2m+1}`. It is zero.

    Raises:
        ValueError: if `order` is below one.
    """
    _require_order(order)
    intervals = sympy.Integer(threshold.DECLARED.observation_nodes - 1)  # N
    degree = 2 * order
    trapezoid = (
        sympy.Add(*(sympy.Integer(node) ** degree for node in range(1, intervals + 1)))
        - intervals**degree / 2
    )
    integral = intervals ** (degree + 1) / sympy.Integer(degree + 1)
    corrections = sympy.Add(
        *(
            sympy.bernoulli(2 * term)
            / sympy.factorial(2 * term)
            * sympy.ff(degree, 2 * term - 1)
            * intervals ** (degree - 2 * term + 1)
            for term in range(1, order)
        )
    )
    remainder = trapezoid - integral - corrections
    return sympy.simplify(remainder - intervals * sympy.bernoulli(degree))


def remainder_margin(spread_index: int, order: int) -> float:
    """Part B: Euler–Maclaurin's remainder bound on the test function.

    The trapezoid error on the observation box, less the first `m − 1` end-point
    corrections, is the remainder `R_m`. Its bound is
    `(b − a)·h^{2m}·|B_2m|/(2m)!·max|f^{(2m)}|`.

    Args:
        spread_index: which declared spread sets the box and the step, from 0.
        order: `m`, at least 1.

    Returns:
        The bound minus `|R_m|`, relative to the bound. Non-negative if it holds.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `order` is below one.
    """
    cell.require_spread_index(spread_index)
    _require_order(order)
    lower, upper, step = _box(spread_index)
    corrections = MP.fsum(
        _bernoulli(2 * term)
        * step ** (2 * term)
        / MP.factorial(2 * term)
        * (_test_function(2 * term - 1, upper) - _test_function(2 * term - 1, lower))
        for term in range(1, order)
    )
    remainder = _trapezoid_error(spread_index) - corrections
    largest_derivative = lattice_sums.to_precise(
        abs(_TEST_RATE) ** (2 * order)
    ) * MP.exp(upper / 2)
    bound = (
        (upper - lower)
        * step ** (2 * order)
        * abs(_bernoulli(2 * order))
        / MP.factorial(2 * order)
        * largest_derivative
    )
    return float((bound - abs(remainder)) / bound)


@dataclasses.dataclass(frozen=True)
class ErrorFormula:
    """Part B's error formula at one order, in its two halves.

    Attributes:
        order: `m`.
        boundary: the end-point terms, `2r·M_edge·Σ_{s<m} (|B_2s|/2s)(h/r)^{2s}`.
        remainder: `(b − a)|B_2m|(h/r)^{2m}·M_Ω`.
    """

    order: int
    boundary: mpmath.mpf
    remainder: mpmath.mpf

    @property
    def total(self) -> mpmath.mpf:
        """`ε`, the bound on the trapezoid error."""
        return self.boundary + self.remainder


def error_formula(
    spread_index: int, order: int, edge_size: mpmath.mpf, rectangle_size: mpmath.mpf
) -> ErrorFormula:
    """Part B: the error formula, from the two sizes of an integrand.

    `ε ≤ 2r·M_edge·Σ_{s<m} (|B_2s|/2s)(h/r)^{2s} + (b − a)|B_2m|(h/r)^{2m}·M_Ω`.

    Args:
        spread_index: which declared spread sets the box and the step, from 0.
        order: `m`, at least 1.
        edge_size: `M_edge`, a bound on the integrand over the two end discs.
        rectangle_size: `M_Ω`, a bound on the integrand over the rectangle.

    Returns:
        The two halves of the bound.
    """
    lower, upper, step = _box(spread_index)
    radius = lattice_sums.to_precise(RADIUS)
    ratio = step / radius

    def size(term):
        return abs(_bernoulli(2 * term))

    boundary = (
        2
        * radius
        * edge_size
        * MP.fsum(
            size(term) / (2 * term) * ratio ** (2 * term) for term in range(1, order)
        )
    )
    remainder = (upper - lower) * size(order) * ratio ** (2 * order) * rectangle_size
    return ErrorFormula(order, boundary, remainder)


def error_formula_margin(spread_index: int, order: int) -> float:
    """Part B: the whole error formula on the test function.

    For `Re e^{cz}` the sizes `error_formula` needs are known: `|f| ≤ e^{Re(cz)}`,
    which is at most `e^{(b + r)/2 + r}` on the rectangle and `e^{b/2 + r|c|}` on the
    end discs.

    Cauchy's estimate gives away a large factor on this function, so the margin is
    wide. It shows the formula is an upper bound here and would not show a missing
    factor of ten. `remainder_attained_residual` is the sharp check on the remainder.

    Args:
        spread_index: which declared spread sets the box and the step, from 0.
        order: `m`, at least 1.

    Returns:
        The formula minus the actual trapezoid error, relative to the formula.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `order` is below one.
    """
    cell.require_spread_index(spread_index)
    _require_order(order)
    _, upper, _ = _box(spread_index)
    radius = lattice_sums.to_precise(RADIUS)
    rate_size = lattice_sums.to_precise(abs(_TEST_RATE))
    bound = error_formula(
        spread_index,
        order,
        edge_size=MP.exp(upper / 2 + radius * rate_size),
        rectangle_size=MP.exp((upper + radius) / 2 + radius),
    ).total
    return float((bound - abs(_trapezoid_error(spread_index))) / bound)


def substitution_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """Part B: Cauchy's estimate substituted into the two halves of Euler–Maclaurin.

    Returns:
        The ratio of each substituted term to the form the notes give, less one,
        simplified. Both are zero.
    """
    step, radius, size, length, number = sympy.symbols("h r M L B", positive=True)
    term, order = sympy.symbols("s m", positive=True, integer=True)
    boundary = (
        number
        * step ** (2 * term)
        / sympy.factorial(2 * term)
        * 2
        * sympy.factorial(2 * term - 1)
        * size
        / radius ** (2 * term - 1)
    )
    boundary_claimed = (
        2 * radius * size * (number / (2 * term)) * (step / radius) ** (2 * term)
    )
    remainder = (
        length
        * step ** (2 * order)
        * number
        / sympy.factorial(2 * order)
        * sympy.factorial(2 * order)
        * size
        / radius ** (2 * order)
    )
    remainder_claimed = length * number * (step / radius) ** (2 * order) * size
    return (
        sympy.simplify(sympy.combsimp(boundary / boundary_claimed) - 1),
        sympy.simplify(remainder / remainder_claimed - 1),
    )


def contour_factor_residual() -> sympy.Expr:
    """Part B: `k!/2π · M/r^{k+1} · 2πr` against `k!·M/r^k`.

    The three factors are the constant in Cauchy's integral formula, the size of the
    integrand on the circle and the circle's length.

    Returns:
        The ratio less one, simplified. It is zero.
    """
    radius, size = sympy.symbols("r M", positive=True)
    order = sympy.Symbol("k", positive=True, integer=True)
    product = (
        sympy.factorial(order)
        / (2 * sympy.pi)
        * size
        / radius ** (order + 1)
        * 2
        * sympy.pi
        * radius
    )
    return sympy.simplify(product / (sympy.factorial(order) * size / radius**order) - 1)


def step_over_radius(spread: sympy.Expr) -> sympy.Expr:
    """Part B: `h/r`, the ratio the error formula is a power series in.

    Args:
        spread: the prior spread `σ`, which sets `h = 0.045s_p`.

    Returns:
        `0.045s_p/0.4`.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return cell.OBSERVATION_STEP * cell.predictive_spread(spread) / RADIUS


def smallest_remainder_order(spread: sympy.Expr) -> int:
    """Part B: the derivative order `2m` at which the remainder term is smallest.

    The remainder is `(b − a)|B_2m|(h/r)^{2m}·M_Ω`. `|B_2m|` grows like
    `2(2m)!/(2π)^{2m}`, so `|B_2m|(h/r)^{2m}` falls and then rises, turning near
    `2m = 2πr/h`. The notes' side note says the derivatives are needed up to the 38th.

    Args:
        spread: the prior spread `σ`, which sets `h = 0.045s_p`.

    Returns:
        The `2m` that minimises `|B_2m|(h/r)^{2m}`.

    Raises:
        ArithmeticError: if the smallest term found is the last one searched,
            `m = 39`. The turn is then further out and the search has not found it.
    """
    cell.require_positive(spread, "the prior spread")
    ratio = step_over_radius(spread)
    sizes = {
        order: sympy.N(abs(sympy.bernoulli(2 * order)) * ratio ** (2 * order), 30)
        for order in range(1, _LARGEST_ORDER_SEARCHED + 1)
    }
    smallest = min(sizes, key=lambda order: sizes[order])
    if smallest == _LARGEST_ORDER_SEARCHED:
        raise ArithmeticError(
            f"the remainder term is still falling at m = {_LARGEST_ORDER_SEARCHED},"
            " so its turn is beyond the search"
        )
    return 2 * smallest


def lemma_constant(radius: sympy.Expr) -> sympy.Expr:
    """`D3`: `1 − (V_cap/2)r² − (e^{r²/2} − 1)`, the floor on `|p*(u + iη)|/p*(u)`.

    Args:
        radius: `r`, the rectangle's half-height.

    Returns:
        The constant at that radius, with `V ≤ 10`.
    """
    return (
        1 - sympy.Rational(VARIANCE_CAP, 2) * radius**2 - (sympy.exp(radius**2 / 2) - 1)
    )


def largest_radius() -> sympy.Float:
    """Part B: where Lemma 3's constant reaches zero.

    Returns:
        The root of `lemma_constant`, to thirty digits. The notes give `0.4255`.
    """
    radius = sympy.Symbol("r", positive=True)
    return sympy.nsolve(lemma_constant(radius), radius, RADIUS, prec=30)


def gap_filling_chain() -> dict[str, sympy.Expr]:
    """`D4`: what each figure of the gap-filling argument has to cover.

    The argument walks from a certified reading to any reading within half a step,
    with `|V′| ≤ √V + 2SV` while `V ≤ 10`. Each figure is computed from the page's
    figures for the ones before it, as the notes do.

    Returns:
        By the names of `PAGE_GAP_FILLING`: `reach` is the largest `|u|` on any
        spread's rectangle and half a certified step more, `pull_shift` is `1/(2√κ)`,
        `pull_cap` is `S`, `slope_cap` is `√10 + 2S·10`, and `filled` is the certified
        cap plus the slope cap over half a step. Each is at most the page's figure if
        the chain holds.
    """
    page = PAGE_GAP_FILLING
    # The rectangle is widest where the predictive spread is, which is taken over the
    # declared spreads and not assumed to be the last of them.
    widest = max(cell.predictive_spread(spread) for spread in cell.SPREADS)
    return {
        "reach": cell.RIDGE_MEAN
        + cell.OBSERVATION_HALF_WIDTH * widest
        + RADIUS
        + CERTIFIED_STEP / 2,
        "pull_shift": PULL_SHIFT,
        "pull_cap": page["reach"] + page["pull_shift"],
        "slope_cap": sympy.sqrt(VARIANCE_CAP) + 2 * page["pull_cap"] * VARIANCE_CAP,
        "filled": CERTIFIED_CAP + page["slope_cap"] * CERTIFIED_STEP / 2,
    }


def off_axis_ratio_residual() -> sympy.Expr:
    """Part C: the exponent of `N(u + iη; x, R)/N(u; x, R)`.

    It should be `η²/2R − iη(u − x)/R`, from expanding `(u + iη − x)²`.

    Returns:
        The residual, expanded. It is zero.
    """
    reading, height, state = sympy.symbols("u eta x", real=True)
    noise = sympy.Symbol("R", positive=True)
    exponent = -((reading + sympy.I * height - state) ** 2) / (2 * noise) + (
        reading - state
    ) ** 2 / (2 * noise)
    claimed = height**2 / (2 * noise) - sympy.I * height * (reading - state) / noise
    return sympy.expand(exponent - claimed)


def pull_is_log_slope_residual() -> sympy.Expr:
    """Part C: `∂/∂u log N(u; x, R) + (u − x)/R`.

    Averaging over the posterior gives `ψ̄(u) = −(log p*)′(u)`. The same line is the
    rule `D4` differentiates with: `∂/∂u log p(x | u) = −(ψ − ψ̄)`.

    Returns:
        The residual, simplified. It is zero.
    """
    reading, state = sympy.symbols("u x", real=True)
    noise = sympy.Symbol("R", positive=True)
    log_likelihood = -sympy.log(2 * sympy.pi * noise) / 2 - (reading - state) ** 2 / (
        2 * noise
    )
    return sympy.simplify(
        sympy.diff(log_likelihood, reading) + (reading - state) / noise
    )


def variance_slope_residual() -> sympy.Expr:
    """Part D4: `V′` against `2Cov(ψ, 1/R) − E[(ψ − ψ̄)³]`, in raw moments.

    The rule `d/du E[h] = E[∂_u h] − Cov(h, ψ)` is applied to `E[ψ²]` and to `E[ψ]`,
    with `∂_u ψ = 1/R`. What is left is a polynomial identity in the moments
    `E[ψ]`, `E[ψ²]`, `E[ψ³]`, `E[1/R]` and `E[ψ/R]`.

    Returns:
        The residual, expanded. It is zero.
    """
    first, second, third, inverse, cross = sympy.symbols("m1 m2 m3 r c", real=True)
    second_slope = 2 * cross - (third - second * first)  # d/du E[ψ²]
    first_slope = inverse - (second - first**2)  # d/du E[ψ]
    slope = second_slope - 2 * first * first_slope  # V′
    covariance = cross - first * inverse  # Cov(ψ, 1/R)
    third_central = third - 3 * first * second + 2 * first**3
    return sympy.expand(slope - (2 * covariance - third_central))


def pull_cap_residual() -> sympy.Expr:
    """Part D4: `1/(2√κ) − x/(1 + κx²)` against a square over a positive number.

    The form is `(1 − √κ·x)²/(2√κ(1 + κx²))`, so `|x|/R(x) ≤ 1/(2√κ)` and
    `|ψ| ≤ |u| + 1/(2√κ)`.

    Returns:
        The residual, simplified. It is zero.
    """
    state, curvature = sympy.symbols("x kappa", positive=True)
    gap = 1 / (2 * sympy.sqrt(curvature)) - state / (1 + curvature * state**2)
    manifest = (1 - sympy.sqrt(curvature) * state) ** 2 / (
        2 * sympy.sqrt(curvature) * (1 + curvature * state**2)
    )
    return sympy.simplify(gap - manifest)


@dataclasses.dataclass(frozen=True)
class RectangleReport:
    """Parts C and D on a float grid over the rectangle `Ω`, at one spread.

    Attributes:
        slacks: the worst case of each statement in `RECTANGLE_CHECKS` over the grid,
            signed so that it is not negative if the statement holds.
        largest_variance: the largest `V(u)` on the grid's real parts.
        smallest_ratio: the smallest `|p*(u + iη)|/p*(u)` on the grid.
    """

    slacks: dict[str, float]
    largest_variance: float
    smallest_ratio: float


def rectangle_checks(spread: float, readings: int = 61) -> RectangleReport:
    """Parts C and D on a grid over the rectangle `Ω`, in floats.

    The real part runs over `μ* ± (9s_p + 0.4)` and the height over `±0.4`.

    Args:
        spread: the prior spread `σ`. The statements are claimed over the declared
            range.
        readings: how many real parts to take.

    Returns:
        The report. Its slacks are `growth` for `|p*(u + iη)| ≤ e^{η²/2}p*(u)`,
        `average` for the posterior-average form of the ratio, `real_part` for `D2`,
        `lemma` for Lemma 3, `pull` for `|ψ| ≤ S`, `inverse_noise` for
        `Var(1/R) ≤ ¼`, `log_slope` for `ψ̄ = −(log p*)′`, `variance_slope` for
        `D4`'s identity, `slope_cap` for `|V′| ≤ √V + 2SV`, `principal_branch` for
        `Re ρ̃ > 0`, which keeps `D5`'s principal `Log ρ̃` continuous along each
        segment, and `log_cap` for `D5`'s bound.

    Raises:
        ValueError: if `spread` is zero or negative, or is not a number.
    """
    cell.require_positive(spread, "the prior spread")
    reach = predictive.observation_reach(spread) + float(RADIUS)
    pull_shift = float(PULL_SHIFT)
    floor = float(LEMMA_FLOOR)
    log_floor_cap = float(LOG_FLOOR_CAP)
    worst = dict.fromkeys(RECTANGLE_CHECKS, math.inf)

    def tighten(name: str, slack: float) -> None:
        worst[name] = min(worst[name], slack)

    largest_variance = 0.0
    smallest_ratio = math.inf
    for reading in threshold.RIDGE_MEAN + np.linspace(-reach, reach, readings):
        exact = predictive.posterior(spread, reading)
        mean = exact.pull_mean  # ψ̄
        variance = exact.pull_variance  # V
        pull_cap = abs(reading) + pull_shift  # S
        largest_variance = max(largest_variance, variance)
        inverse = 1 / exact.noise
        inverse_mean = exact.mean(inverse)
        tighten("pull", pull_cap - float(np.abs(exact.pull).max()))
        tighten("inverse_noise", 0.25 - exact.mean((inverse - inverse_mean) ** 2))
        before = predictive.posterior(spread, reading - _NUDGE)
        after = predictive.posterior(spread, reading + _NUDGE)
        log_slope = (after.log_density - before.log_density) / (2 * _NUDGE)
        tighten("log_slope", _SLOPE_TOLERANCE - abs(mean + log_slope))
        slope = (after.pull_variance - before.pull_variance) / (2 * _NUDGE)
        claimed = 2 * exact.mean((exact.pull - mean) * (inverse - inverse_mean)) - (
            exact.mean((exact.pull - mean) ** 3)
        )
        tighten("variance_slope", _SLOPE_TOLERANCE - abs(slope - claimed))
        tighten(
            "slope_cap", math.sqrt(variance) + 2 * pull_cap * variance - abs(claimed)
        )
        for height in _HEIGHTS:
            ratio = predictive.density(spread, complex(reading, height)) / math.exp(
                exact.log_density
            )
            smallest_ratio = min(smallest_ratio, abs(ratio))
            average = complex(
                np.sum(
                    exact.weights
                    * np.exp(height**2 / (2 * exact.noise))
                    * np.exp(-1j * height * exact.pull)
                )
            )
            centred = average * np.exp(1j * height * mean)  # ρ̃
            # Both bounds are attained at η = 0, so each is given roundoff's room.
            tighten("growth", math.exp(height**2 / 2) * (1 + _ROUNDOFF) - abs(ratio))
            tighten("average", _AGREEMENT - abs(ratio - average))
            tighten(
                "real_part",
                centred.real
                + _ROUNDOFF
                - (1 - height**2 * variance / 2 - (math.exp(height**2 / 2) - 1)),
            )
            tighten("lemma", abs(ratio) - floor)
            logarithm = exact.log_density - 1j * height * mean + np.log(centred)  # L
            # `Log ρ̃` is the continuous logarithm only while ρ̃ stays off the cut.
            tighten("principal_branch", float(centred.real))
            tighten(
                "log_cap",
                abs(exact.log_density)
                + abs(height) * pull_cap
                + log_floor_cap
                + math.pi / 2
                - abs(logarithm),
            )
    return RectangleReport(
        slacks=worst, largest_variance=largest_variance, smallest_ratio=smallest_ratio
    )


def main() -> None:
    """Check pages 36 to 43 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    largest = cell.LARGEST_SPREAD
    smallest = cell.SPREADS[0]
    last_index = len(cell.SPREADS) - 1

    print("=== Part A: the two integrands ===")
    pieces, constant = log_ratio_residuals()
    assert pieces == 0
    assert constant == 0
    print("  log q_y - log pi - log N = G, with the constant (1/2) log(pi s_p^2)")

    print("\n=== Part B: the error formula ===")
    assert bernoulli_failures(25) == []
    print("  B_2m - B_2m(t) keeps one sign on (0, 1) and integrates to B_2m, m <= 25")
    orders = [smallest_remainder_order(value) for value in (smallest, largest)]
    print(
        f"  the remainder term is smallest at the {orders[0]}th derivative at the"
        f" smallest spread and the {orders[1]}th at the largest"
    )
    assert orders == [38, 34]
    highest_order = max(orders) // 2
    for order in range(1, highest_order + 1):
        assert remainder_attained_residual(order) == 0, order
    print(
        "  the remainder bound is attained by (x - a)^2m on the"
        f" {threshold.DECLARED.observation_nodes - 1} intervals,"
        f" m <= {highest_order}"
    )
    margins = [remainder_margin(last_index, order) for order in range(1, 9)]
    print(
        "  and holds on a function with all derivatives, m = 1..8: margins"
        f" {min(margins):.3f} to {max(margins):.3f}"
    )
    assert min(margins) > 0.0, margins
    formula = [
        error_formula_margin(spread_index, order)
        for spread_index in (0, last_index)
        for order in (1, 2, 4, 8)
    ]
    assert min(formula) > 0.0, formula
    print("  the whole formula sits above that function's trapezoid error")
    boundary, remainder = substitution_residuals()
    assert boundary == 0
    assert remainder == 0
    assert contour_factor_residual() == 0
    print("  both Cauchy substitutions, and the three factors of the contour bound")
    ratios = [
        float(sympy.N(step_over_radius(value), 30)) for value in (smallest, largest)
    ]
    print(f"  h/r runs from {ratios[0]:.5f} to {ratios[1]:.5f}")
    assert 0.159 <= ratios[0] < ratios[1] <= 0.178
    assert ratios[1] ** 2 <= 0.032
    root = largest_radius()
    page_radius = sympy.Rational(4255, 10000)
    print(
        f"  Lemma 3's constant stays positive for r < {float(root):.8f}, which the"
        f" page rounds up to {float(page_radius)}"
    )
    assert sympy.Rational(42549, 100000) < root < page_radius
    assert f"{float(lemma_constant(page_radius)):.1e}" == "-2.6e-07"
    assert root > RADIUS

    print("\n=== Part C: p* off the real axis ===")
    assert off_axis_ratio_residual() == 0
    assert pull_is_log_slope_residual() == 0
    print("  N(u + i eta)/N(u) = exp(eta^2/2R) exp(-i eta psi), and psi = -d/du log N")

    print("\n=== Part D: Lemma 3 ===")
    assert variance_slope_residual() == 0
    assert pull_cap_residual() == 0
    print("  V' = 2 Cov(psi, 1/R) - E[(psi - psibar)^3], and |x|/R <= 1/(2 sqrt kappa)")
    floor = lemma_constant(RADIUS)
    print(f"  D3: 1 - 0.8 - (e^0.08 - 1) = {float(floor):.6f}")
    assert floor >= LEMMA_FLOOR
    assert sympy.Rational(8, 100) == RADIUS**2 / 2
    assert sympy.exp(RADIUS**2 / 2) <= sympy.Rational(10833, 10000)
    chain = gap_filling_chain()
    for name, value in chain.items():
        print(
            f"  D4 {name:<11} {float(sympy.N(value, 30)):.5f} <="
            f" {float(PAGE_GAP_FILLING[name]):g}"
        )
        assert value <= PAGE_GAP_FILLING[name], name
    print(
        f"  so V <= 0.309 + 391 * 0.02 = {float(chain['filled']):.3f} between the"
        " certified readings"
    )
    assert PAGE_GAP_FILLING["filled"] < VARIANCE_CAP
    assert sympy.log(1 / LEMMA_FLOOR) <= LOG_FLOOR_CAP

    print("\n=== Parts C and D on a grid over the rectangle ===")
    worst = dict.fromkeys(RECTANGLE_CHECKS, math.inf)
    largest_variance = 0.0
    smallest_ratio = math.inf
    for value in threshold.SPREADS:
        report = rectangle_checks(value)
        largest_variance = max(largest_variance, report.largest_variance)
        smallest_ratio = min(smallest_ratio, report.smallest_ratio)
        for name, slack in report.slacks.items():
            worst[name] = min(worst[name], slack)
    for name, slack in worst.items():
        print(f"  {name:<17} smallest slack {slack:.4g}")
        assert slack >= 0.0, (name, slack)
    print(
        f"  largest V on the float grid {largest_variance:.4f}. Smallest"
        f" |p*(u + i eta)|/p*(u) {smallest_ratio:.4f}"
    )
    assert largest_variance <= float(CERTIFIED_CAP)
    assert smallest_ratio >= float(LEMMA_FLOOR)


if __name__ == "__main__":
    main()
