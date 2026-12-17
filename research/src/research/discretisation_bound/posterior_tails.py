"""Pages 26 to 29 of the derivation: the state tails, posterior side (step 1.6, D to F).

`prior_tails` bounds the tails of the four sums whose summand has the prior as a factor,
and pins how far the grid's `μ̂`, `ŝ²`, `R̂` and `K` can sit from the truth. This module
takes the other two of the six state-lattice sums, the plug-in posterior's mass `m_Q`
and the cross sum. Both are centred on `m_q`, which an extreme reading pulls towards
the edge of the state box. Run::

    uv run --no-sync python -m research.discretisation_bound.posterior_tails

What is checked, in the notes' order:

1. **Part D, the two posterior-side tails.** Each row of the `G` table on a grid, the
   envelope's slope and Lemma 1 on it, and the tails at every spread.
2. **Part E, the floor on `p*`.** The floor lies under `p*` across the box, and keeps
   the relative error of `m_J` under a half.
3. **The sums at sixty digits**, at four spreads and three readings each, against the
   bound on each. `lattice_sums` ties that rebuild to the float engine.
4. **Part F, the totals.**

The page writes "σ = 0.35" for the thirteenth declared spread, `0.3455`. Two of its
figures hold at that spread and fail at `0.35` exactly, and both are asserted.
"""

import collections.abc
import functools
import math

import mpmath
import numpy as np
import sympy

from research.discretisation_bound import (
    cell,
    cross_sum,
    lattice_sums,
    likelihood_strip,
    predictive,
    prior_sums,
    prior_tails,
    symbolic,
)
from research.discretisation_bound.lattice_sums import MP
from research.explorations import operating_point, threshold

__all__ = [
    "LOG_RATIO_CAP_CONSTANT",
    "LOG_RATIO_CAP_QUADRATIC",
    "PAGE_FIGURES",
    "PAGE_SPREAD",
    "PAGE_SPREAD_INDEX",
    "POSTERIOR_HALF_STEP",
    "ROUTE_B_DECADES",
    "ROW_CAPS",
    "WINDOW_MASS",
    "cross_envelope",
    "cross_envelope_slope_residual",
    "cross_tails",
    "edge_excess",
    "floor_margin",
    "joint_relative_error",
    "log_ratio_rows",
    "main",
    "node_margins",
    "plug_in_mass_tails",
    "posterior_step",
    "precise_cross_envelope",
    "predictive_floor",
    "prior_variance_excess",
    "route_b_decades",
    "state_grid_totals",
    "tail_bounds",
]

POSTERIOR_HALF_STEP = sympy.Rational(84, 10000)
"""`0.0084`, the page's cap on `h_τ/2 = 0.0075·s_p/√2`."""

ROW_CAPS = {
    "constant": (sympy.Rational(138, 100), sympy.Integer(0)),
    "posterior": (sympy.Integer(0), sympy.Rational(1, 2)),
    "prior": (sympy.Integer(16), sympy.Integer(1)),
    "log_noise": (sympy.Rational(36, 10), sympy.Rational(4, 100)),
    "likelihood": (sympy.Integer(162), sympy.Rational(4, 10)),
}
"""Part D's `G` table. `|G_k| ≤ constant + coefficient·τ²`, held in that order."""

LOG_RATIO_CAP_CONSTANT = sympy.Integer(183)
"""The `183` of `|g| ≤ 183 + 2τ²`, at least the sum of the rows' constants."""

LOG_RATIO_CAP_QUADRATIC = sympy.Integer(2)
"""The `2` of `|g| ≤ 183 + 2τ²`, at least the sum of the rows' coefficients."""

WINDOW_MASS = sympy.erf(1 / sympy.sqrt(2))
"""The prior mass within one spread of `μ*`, `erf(1/√2)`."""

PAGE_SPREAD = sympy.Rational(35, 100)
"""`σ = 0.35`, as the page writes the thirteenth declared spread."""

PAGE_SPREAD_INDEX = 12
"""The thirteenth declared spread, `0.3455`, which the page's "0.35" stands for."""

PAGE_FIGURES = {
    "plug_in_mass_tails": 4.4e-19,
    "cross_tails": 1.5e-16,
    "cross_tails_smallest_spread": 2.7e-30,
    "window_mass": 0.683,
    "floor": 1.65e-31,
    "joint_relative_error": 0.0094,
}
"""Figures on the scan that round the unsafe way for the bound they state."""

ROUTE_B_DECADES = {
    "mass": -409,
    "first_moment": -408,
    "second_moment": -407,
    "plug_in_mass": -407,
    "joint": -409,
    "cross": -404,
}
"""At `σ = 0.7`, Route B's bound on each state sum is below ten to this power."""


def cross_envelope(point: sympy.Expr) -> sympy.Expr:
    """Part D: the cross sum's envelope `φ(τ)(183 + 2τ²)`.

    Args:
        point: `τ`, the position in plug-in posterior widths.

    Returns:
        The envelope.
    """
    return (
        LOG_RATIO_CAP_CONSTANT + LOG_RATIO_CAP_QUADRATIC * point**2
    ) * symbolic.standard_normal(point)


def precise_cross_envelope() -> collections.abc.Callable[[mpmath.mpf], mpmath.mpf]:
    """The cross sum's envelope as a function at the working precision.

    Returns:
        `φ(τ)(183 + 2τ²)` at an `mpmath` position.
    """
    # Both constants are integers, so the generated code holds no rational as a float.
    point = sympy.Symbol("tau", positive=True)
    return sympy.lambdify(point, cross_envelope(point), modules=MP)


def posterior_step(spread: sympy.Expr) -> sympy.Expr:
    """`h_τ = 0.015·s_p/√2`, the state step in plug-in posterior widths.

    The state step is `0.015σ` and the exact plug-in posterior's width is `σ√2/s_p`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The step. It grows with the spread, so the largest spread has the largest.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return cell.STATE_STEP * cell.predictive_spread(spread) / sympy.sqrt(2)


def cross_envelope_slope_residual() -> sympy.Expr:
    """Part D: the envelope's derivative against `τφ(τ)(4 − 183 − 2τ²)`.

    Returns:
        The residual, simplified. It is zero.
    """
    point = sympy.Symbol("tau", positive=True)
    claimed = (
        point
        * symbolic.standard_normal(point)
        * (
            2 * LOG_RATIO_CAP_QUADRATIC
            - LOG_RATIO_CAP_CONSTANT
            - LOG_RATIO_CAP_QUADRATIC * point**2
        )
    )
    return sympy.simplify(sympy.diff(cross_envelope(point), point) - claimed)


def plug_in_mass_tails(distance: sympy.Expr) -> sympy.Expr:
    """Part D: both tails of `m_Q`, `2φ(n)(1/n + 0.0084)`.

    Args:
        distance: `n`, the nearer box edge in plug-in posterior widths. Positive.

    Returns:
        The bound.

    Raises:
        ValueError: if `distance` is zero or negative.
    """
    cell.require_positive(distance, "the edge distance n")
    return 2 * symbolic.standard_normal(distance) * (1 / distance + POSTERIOR_HALF_STEP)


def cross_tails(distance: sympy.Expr) -> sympy.Expr:
    """Part D: both tails of the cross sum.

    `2φ(n)[183/n + 2(n + 1/n) + 0.0084(183 + 2n²)]`, from the envelope
    `φ(τ)(183 + 2τ²)` with `L2a` and `L2c`.

    Args:
        distance: `n`, the nearer box edge in plug-in posterior widths. Positive.

    Returns:
        The bound.

    Raises:
        ValueError: if `distance` is zero or negative.
    """
    cell.require_positive(distance, "the edge distance n")
    return (
        2
        * symbolic.standard_normal(distance)
        * (
            LOG_RATIO_CAP_CONSTANT / distance
            + LOG_RATIO_CAP_QUADRATIC * (distance + 1 / distance)
            + POSTERIOR_HALF_STEP
            * (LOG_RATIO_CAP_CONSTANT + LOG_RATIO_CAP_QUADRATIC * distance**2)
        )
    )


def tail_bounds(spread: sympy.Expr) -> dict[str, sympy.Expr]:
    """Part D: the bound on both tails of the two posterior-side sums.

    The edge distance is `n*`, the least it is over the observation box.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The bounds for `m_Q` and the cross sum, exact.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    distance = prior_tails.edge_distance(spread)  # n*
    return {
        "plug_in_mass": plug_in_mass_tails(distance),
        "cross": cross_tails(distance),
    }


def log_ratio_rows(spread: float) -> dict[str, float]:
    """Part D: each row of the `G` table on the real line, as its smallest slack.

    `τ` runs over `[−40, 40]` and the reading over the observation box, with the exact
    `K*` and `v_q*`. A slack is the row's cap minus the size of the piece.

    Args:
        spread: the prior spread `σ`. The rows are claimed over the declared range,
            and a spread outside it can come back with a negative slack.

    Returns:
        The smallest slack of rows `G1`, `G3`, `G4` and `G5`, and under `"whole"` of
        `|g| ≤ 183 + 2τ²`. None is negative if every row holds. `G2` has no slack to
        report, since `|G2| = τ²/2` exactly.

    Raises:
        ValueError: if `spread` is zero or negative, or is not a number.
    """
    cell.require_positive(spread, "the prior spread")
    widths = np.linspace(-40.0, 40.0, 1601)[None, :]  # τ
    observations = (
        threshold.RIDGE_MEAN
        + predictive.observation_reach(spread) * np.linspace(-1.0, 1.0, 41)
    )[:, None]
    means, variance = predictive.plug_in_moments(spread, observations)
    states = means + math.sqrt(variance) * widths
    pieces = predictive.log_ratio_pieces(states, observations, means, variance, spread)

    def slack(constant, coefficient, values):
        cap = float(constant) + float(coefficient) * widths**2
        return float(np.min(cap - np.abs(values)))

    slacks = {
        name: slack(*ROW_CAPS[name], pieces[name])
        for name in ROW_CAPS
        if name != "posterior"
    }
    slacks["whole"] = slack(
        LOG_RATIO_CAP_CONSTANT, LOG_RATIO_CAP_QUADRATIC, sum(pieces.values())
    )
    return slacks


def predictive_floor(spread: sympy.Expr) -> sympy.Expr:
    """Part E: the crude floor on `p*(y)` over the observation box.

    The prior mass within one `σ` of `μ*`, times the smallest the likelihood can be
    for a state in that window and a reading in the box.

    Args:
        spread: the prior spread `σ`, below `μ*`.

    Returns:
        The floor.

    Raises:
        ValueError: if `spread` is zero or negative, or is `μ*` or more. In the
            second case the window `μ* ± σ` reaches zero, where the noise is
            smallest, and `R(μ* − σ)` is no longer the smallest noise in it.
    """
    cell.require_positive(spread, "the prior spread")
    if (cell.RIDGE_MEAN - spread).is_positive is False:
        raise ValueError(f"the floor needs a spread below mu*, and it is {spread}")
    smallest_noise = cell.observation_noise(cell.RIDGE_MEAN - spread)  # R_min
    largest_noise = cell.observation_noise(cell.RIDGE_MEAN + spread)  # R_max
    reach = cell.OBSERVATION_HALF_WIDTH * cell.predictive_spread(spread) + spread
    return (
        WINDOW_MASS
        * (2 * sympy.pi * largest_noise) ** sympy.Rational(-1, 2)
        * sympy.exp(-(reach**2) / (2 * smallest_noise))
    )


def _require_box_fractions(fractions: tuple[float, ...]) -> None:
    """Refuse an empty set of readings, or one that leaves the observation box."""
    if not fractions or not all(abs(fraction) <= 1.0 for fraction in fractions):
        raise ValueError(
            f"the readings have to be fractions of the box's half-width in [-1, 1],"
            f" and at least one is needed. Got {fractions}"
        )


def floor_margin(
    spread_index: int, fractions: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0)
) -> float:
    """Part E: the least `p*(y)/floor` over readings across the observation box.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        fractions: where in the observation box to put the reading, as a fraction of
            its half-width. The box edges are `±1`.

    Returns:
        The smallest ratio. At least one if the floor lies under `p*` at each reading.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `fractions` is empty or holds a reading outside the box, where
            the floor is not claimed.
    """
    cell.require_spread_index(spread_index)
    _require_box_fractions(fractions)
    spread = threshold.SPREADS[spread_index]
    floor = symbolic.to_float(predictive_floor(cell.SPREADS[spread_index]))
    reach = predictive.observation_reach(spread)
    return min(
        predictive.density(spread, threshold.RIDGE_MEAN + fraction * reach).real / floor
        for fraction in fractions
    )


def joint_relative_error(spread: sympy.Expr) -> sympy.Expr:
    """Part E: the bound on `|ε_J|`, the relative error of `m_J`.

    `m_J = (p* + δ_J)/(1 + e₀)`, so `|ε_J| ≤ (|δ_J|/floor + |e₀|)/(1 − |e₀|)`.

    Args:
        spread: the prior spread `σ`, below `μ*`.

    Returns:
        The bound.

    Raises:
        ValueError: if `spread` is zero or negative, or is `μ*` or more.
    """
    cell.require_positive(spread, "the prior spread")
    tails = prior_tails.tail_bounds(spread)
    return (tails["joint"] / predictive_floor(spread) + tails["mass"]) / (
        1 - tails["mass"]
    )


@functools.cache
def _prior_sums(spread_index: int) -> lattice_sums.PriorSums:
    return lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(spread_index))


@functools.cache
def _node_sums(spread_index: int, fraction: float) -> lattice_sums.NodeSums:
    """The sixty-digit sums at a reading `fraction` of the way to the box's edge."""
    sums = _prior_sums(spread_index)
    reach = lattice_sums.observation_reach(sums.spread)
    return lattice_sums.rebuild_node_sums(
        sums, lattice_sums.RIDGE_MEAN + MP.mpf(fraction) * reach
    )


def node_margins(
    spread_index: int, fractions: tuple[float, ...] = (-1.0, 0.0, 1.0)
) -> dict[str, float]:
    """The reading-dependent bounds against the sixty-digit sums they bound.

    A margin is the bound minus the size of the actual error, relative to the bound,
    at the reading where it is smallest.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        fractions: where in the observation box to put the reading, as a fraction of
            its half-width. The box edges are `±1`.

    Returns:
        By name: the margins on `Σf_y`, on `m_Q`, on the cross sum and on the
        relative error of `m_J`. None is negative if every bound holds.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `fractions` is empty or holds a reading outside the box, where
            the bounds are not claimed.
    """
    cell.require_spread_index(spread_index)
    _require_box_fractions(fractions)
    exact = cell.SPREADS[spread_index]
    prior_mass = _prior_sums(spread_index).mass  # m_π
    bounds = {
        "joint": prior_tails.tail_bounds(exact)["joint"],
        **tail_bounds(exact),
        "relative": joint_relative_error(exact),
    }
    errors = {
        "joint": lambda node: node.joint_error,
        "plug_in_mass": lambda node: node.plug_in_mass_error,
        "cross": lambda node: node.cross_error,
        "relative": lambda node: node.joint / prior_mass / node.predictive - 1,
    }
    nodes = [_node_sums(spread_index, fraction) for fraction in fractions]
    margins = {}
    for name, error_at in errors.items():
        bound = lattice_sums.to_precise(bounds[name])
        margins[name] = min(
            float((bound - abs(error_at(node))) / bound) for node in nodes
        )
    return margins


def edge_excess(
    spread_index: int, fractions: tuple[float, ...] = (-1.0, 0.0, 1.0)
) -> float:
    """How far past `n*` the nearer box edge sits on the engine's lattice.

    Part C's `n*` is the edge distance with the exact `K*` and `v_q*` at the most
    extreme reading. The grid's own `K` and `v_q` move it, by less than Part B's pins
    allow.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        fractions: where in the observation box to put the reading, as a fraction of
            its half-width. The box edges are `±1`.

    Returns:
        The least edge distance over the readings, less `n*`, in plug-in posterior
        widths. Positive if `n*` is a lower bound on the lattice.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `fractions` is empty or holds a reading outside the box. `n*`
            is the edge distance at the box's own edge and bounds nothing past it.
    """
    cell.require_spread_index(spread_index)
    _require_box_fractions(fractions)
    distance = lattice_sums.to_precise(
        prior_tails.edge_distance(cell.SPREADS[spread_index])
    )  # n*
    return float(
        min(_node_sums(spread_index, fraction).edge_distance for fraction in fractions)
        - distance
    )


def prior_variance_excess(spread_index: int) -> float:
    """`(σ² − v_q)/σ²` on the engine's lattice.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The excess. Positive if the plug-in posterior is narrower than the prior.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    sums = _prior_sums(spread_index)
    return float((sums.spread**2 - sums.plug_in_variance) / sums.spread**2)


def route_b_decades(spread: sympy.Expr) -> dict[str, float]:
    """Part F: Route B's bound on each of the six state sums, as a power of ten.

    The cross sum's is at the strip the page computes with, `min(10σ, 1.58)`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `log₁₀` of each bound, by sum.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    logs = {
        **prior_sums.log_error_bounds(spread),
        "joint": likelihood_strip.log_route_b_bound(spread),
        "cross": cross_sum.log_error_bound(spread, cross_sum.strip_as_written(spread)),
    }
    return {name: float(value.evalf(30)) / math.log(10) for name, value in logs.items()}


def state_grid_totals(spread: sympy.Expr) -> dict[str, float]:
    """Part F: the tail bound on each of the six state-lattice sums.

    Route B's errors are below `10^−404` and add nothing to these.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The bound on both tails of each sum, by sum.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return {
        name: symbolic.to_float(bound)
        for name, bound in {
            **prior_tails.tail_bounds(spread),
            **tail_bounds(spread),
        }.items()
    }


def main() -> None:
    """Check pages 26 to 29 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    largest = cell.LARGEST_SPREAD
    smallest = cell.SPREADS[0]
    last_index = len(cell.SPREADS) - 1
    largest_label = f"{float(largest):g}"
    smallest_label = f"{float(smallest):g}"
    page_label = f"{float(cell.SPREADS[PAGE_SPREAD_INDEX]):.4f}"

    print("=== Part D: the two posterior-side tails ===")
    steps = [posterior_step(value) for value in cell.SPREADS]  # h_τ
    assert max(steps) == steps[-1]
    assert symbolic.to_float(steps[-1]) <= 0.0168
    assert symbolic.to_float(steps[-1] / 2) <= float(POSTERIOR_HALF_STEP)
    assert cross_envelope_slope_residual() == 0
    envelope_at = precise_cross_envelope()
    # The envelope is the same at every spread. Its edge and its step are not.
    margins = [
        prior_tails.lemma_one_margin(
            envelope_at,
            lattice_sums.to_precise(prior_tails.edge_distance(value)),
            lattice_sums.to_precise(step),
        )
        for value, step in zip(cell.SPREADS, steps, strict=True)
    ]
    print(
        "  Lemma 1 on the cross envelope: integral - node sum ="
        f" {MP.nstr(margins[-1], 4)} at sigma = {largest_label}, positive at all"
        f" {len(margins)} spreads"
    )
    assert min(margins) > 0, margins
    worst_rows = dict.fromkeys(log_ratio_rows(threshold.SPREADS[0]), math.inf)
    for value in threshold.SPREADS:
        for name, slack in log_ratio_rows(value).items():
            worst_rows[name] = min(worst_rows[name], slack)
    for name, slack in worst_rows.items():
        print(f"  row {name:<15} smallest slack {slack:.4g}")
        assert slack >= 0.0, (name, slack)
    # The figures the rows of the `G` table are built from, each read off the cell.
    reach = cell.OBSERVATION_HALF_WIDTH  # 9, the box's half-width in s_p
    largest_scale = cell.predictive_spread(largest)  # s_p at the largest spread
    smallest_scale = cell.predictive_spread(smallest)  # s_p at the smallest
    assert symbolic.to_float(reach * largest / largest_scale) <= 4
    assert (
        symbolic.to_float(cell.RIDGE_MEAN + reach * largest**2 / largest_scale) <= 5.97
    )
    assert symbolic.to_float(cell.PLUG_IN_NOISE * largest**2 / largest_scale**2) <= 0.4
    assert symbolic.to_float(smallest**2 / smallest_scale**2) >= 1e-5
    assert symbolic.to_float((2 * reach) ** 2 / smallest_scale**2) <= 162
    assert symbolic.to_float(2 * reach / smallest_scale) <= 12.73
    assert f"{12.73**2:.2f}" == "162.05"
    print("  (18/s_p)^2 = 324/s_p^2 <= 162 holds. The page's 12.73 squares to 162.05")
    row_constants = sum(constant for constant, _ in ROW_CAPS.values())
    row_coefficients = sum(coefficient for _, coefficient in ROW_CAPS.values())
    print(
        f"  the rows total {float(row_constants):g} + {float(row_coefficients):g}"
        " tau^2, under 183 + 2 tau^2"
    )
    assert row_constants <= LOG_RATIO_CAP_CONSTANT
    assert row_coefficients <= LOG_RATIO_CAP_QUADRATIC
    by_spread = [tail_bounds(value) for value in cell.SPREADS]
    tails = {
        name: [symbolic.to_float(bounds[name]) for bounds in by_spread]
        for name in ("plug_in_mass", "cross")
    }
    for name, values in tails.items():
        assert values == sorted(values), name
    print(f"  m_Q tails at {largest_label}: {tails['plug_in_mass'][-1]:.5e}")
    print(
        f"  cross tails: {tails['cross'][-1]:.5e} at {largest_label},"
        f" {tails['cross'][PAGE_SPREAD_INDEX]:.5e} at {page_label},"
        f" {tails['cross'][0]:.5e} at {smallest_label}"
    )
    assert PAGE_FIGURES["plug_in_mass_tails"] < tails["plug_in_mass"][-1] <= 4.5e-19
    assert PAGE_FIGURES["cross_tails"] < tails["cross"][-1] <= 1.6e-16
    assert tails["cross"][PAGE_SPREAD_INDEX] <= 1.4e-21
    at_page_spread = symbolic.to_float(tail_bounds(PAGE_SPREAD)["cross"])
    assert at_page_spread > 1.4e-21
    assert PAGE_FIGURES["cross_tails_smallest_spread"] < tails["cross"][0] <= 2.8e-30
    print("  the page's 4.4e-19, 1.5e-16 and 2.7e-30 round down")
    print(
        f"  at sigma = 0.35 exactly the cross tails are {at_page_spread:.3e},"
        " over 1.4e-21"
    )

    print("\n=== Part E: the floor on p* ===")
    window_mass = symbolic.to_float(WINDOW_MASS)
    assert 0.6826 <= window_mass < PAGE_FIGURES["window_mass"]
    assert symbolic.to_float(cell.RIDGE_MEAN - largest) > 0
    floor = symbolic.to_float(predictive_floor(largest))
    print(f"  window mass {window_mass:.6f}, floor at {largest_label} = {floor:.5e}")
    assert 1.64e-31 <= floor < PAGE_FIGURES["floor"]
    relative = [
        symbolic.to_float(joint_relative_error(value)) for value in cell.SPREADS
    ]
    print(
        f"  |eps_J| <= {relative[-1]:.5f} at {largest_label},"
        f" {relative[PAGE_SPREAD_INDEX]:.3e} at {page_label},"
        f" at most {max(relative):.5f} over the {len(cell.SPREADS)}"
    )
    assert PAGE_FIGURES["joint_relative_error"] < relative[-1] <= 0.0095
    assert max(relative[: PAGE_SPREAD_INDEX + 1]) <= 7e-11
    assert symbolic.to_float(joint_relative_error(PAGE_SPREAD)) > 7e-11
    assert max(relative) <= 0.5
    for spread_index in range(len(cell.SPREADS)):
        assert floor_margin(spread_index) >= 1.0, spread_index
    print(
        "  the floor lies under p*(y) at five readings across the box,"
        f" {len(cell.SPREADS)} spreads"
    )

    print("\n=== The sums at sixty digits, against each bound ===")
    for spread_index in (0, 7, PAGE_SPREAD_INDEX, last_index):
        margins = node_margins(spread_index)
        tightest = min(margins, key=lambda name: margins[name])
        excess = edge_excess(spread_index)
        print(
            f"  sigma = {float(cell.SPREADS[spread_index]):.4f}: smallest margin"
            f" {margins[tightest]:.3f} ({tightest}), n - n* = {excess:.1e}"
        )
        assert all(value >= 0.0 for value in margins.values()), margins
        assert 0.0 < excess < 1e-27
        assert prior_variance_excess(spread_index) > 0.0
    assert f"{edge_excess(last_index):.1e}" == "3.7e-30"

    print(f"\n=== Part F: the state grid totalled, at sigma = {largest_label} ===")
    decades = route_b_decades(largest)
    for name, value in decades.items():
        print(f"  Route B on {name:<14} below 10^{value:.1f}")
    assert set(decades) == set(ROUTE_B_DECADES)
    assert all(decades[name] < cap for name, cap in ROUTE_B_DECADES.items()), decades
    totals = state_grid_totals(largest)
    headline = totals["cross"]
    assert max(totals.values()) == headline
    under_measured = math.log10(cell.MEASURED_ERROR / headline)
    under_bar = math.log10(float(cell.GAP_BAR) / headline)
    print(
        f"  the largest total is the cross sum's, {headline:.3e}:"
        f" {under_measured:.1f} decades under the measured"
        f" {cell.MEASURED_ERROR:g} and {under_bar:.1f} under the bar"
    )
    assert 4.0 < under_measured < 5.0
    assert 11.0 < under_bar < 12.0
    assert f"{operating_point.THRESHOLD / operating_point.K_MIN:.2e}" == "5.96e-05"


if __name__ == "__main__":
    main()
