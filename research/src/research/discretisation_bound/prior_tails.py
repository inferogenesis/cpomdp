"""Pages 20 to 25 of the derivation: the state tails, prior side (step 1.6, A to C).

Route B bounds an infinite trapezoid sum against the integral over the whole line. The
engine sums 1601 nodes. The difference is the nodes past the box and the half weights at
its two ends, which step 1.6 bounds for each of the six state-lattice sums. This module
takes the four sums whose summand has the prior as a factor, and what their tails pin.
Run::

    uv run --no-sync python -m research.discretisation_bound.prior_tails

What is checked, in the notes' order:

1. **The regrouping.** The box sum is the full lattice sum, less the nodes past the box,
   less half the two end values.
2. **Lemma 1.** A decreasing envelope's node sum lies below its integral. Checked on the
   three prior envelopes, at sixty digits.
3. **Lemma 2.** `L2b` and the equality in `L2c` by integration. `L2a` because
   `φ(n)/n − Φ̄(n)` has derivative `−φ(n)/n²` and tends to zero, so it is positive.
4. **Part A, the four prior-side tails.** Each envelope lies above its integrand and
   falls on the whole tail. Rows (b) and (c) on the page round down.
5. **Part B, the grid prior's mean and variance.** Its four rearrangements, the pins,
   and the sixty-digit prior sums against each bound at all fifteen spreads.
6. **Part C, where the plug-in posterior sits.** `n* = (12s_p − 9σ)/√2`, falling in
   `σ`, and moved by less than `1e−27` by Part B's pins.

`posterior_tails` takes Parts D to F, the two sums centred on the plug-in posterior.
"""

import collections.abc
import itertools
import math

import mpmath
import sympy

from research.discretisation_bound import cell, lattice_sums, symbolic
from research.discretisation_bound.lattice_sums import MP

__all__ = [
    "EDGE",
    "ENVELOPES",
    "PAGE_EDGE_DISTANCES",
    "PAGE_FIGURES",
    "PRIOR_HALF_STEP",
    "edge_distance",
    "edge_distance_move",
    "edge_distance_residuals",
    "envelope",
    "envelope_domination_residual",
    "envelope_slope_residuals",
    "frozen_noise_residual",
    "gain_ratio_residual",
    "lemma_one_margin",
    "main",
    "mean_offset_residual",
    "mills_ratio_residuals",
    "pin_bounds",
    "precise_envelope",
    "prior_margins",
    "regrouping_residual",
    "slope_brackets_past_edge",
    "tail_bounds",
    "tail_moment_residuals",
    "variance_ratio_residual",
]

EDGE = cell.STATE_HALF_WIDTH
"""The state box's edge in prior widths, `|t| = 12`."""

PRIOR_HALF_STEP = cell.STATE_STEP / 2
"""`h/2σ = 0.0075`, the half weight at a box edge in prior widths."""

PAGE_FIGURES = {
    "first_moment_tails": 4.5e-32,
    "second_moment_tails": 1.1e-30,
}
"""Figures on the scan that round the unsafe way for the bound they state."""

PAGE_EDGE_DISTANCES = {0: 12.0, 8: 11.5, 11: 10.6, 13: 9.57, 14: 8.93}
"""Part C's `n*` as the scan gives it, by the index of the declared spread."""

ENVELOPES = ("mass", "first_moment", "second_moment")
"""The prior-side envelopes. The joint's is the mass's over `√(2π)`."""

_LEMMA_ONE_FIRST_CHECK = 256
"""The node at which `lemma_one_margin` first asks whether its sum has settled."""

_LEMMA_ONE_NODES = _LEMMA_ONE_FIRST_CHECK * 2**9
"""The most nodes `lemma_one_margin` sums, `131072`, which is its last check."""


def regrouping_residual() -> sympy.Expr:
    """The box sum against the full sum less the outside nodes less half the ends.

    On a finite stand-in for the lattice, with a free symbol for each value of `f`, so
    the identity is about the weights and nothing else.

    Returns:
        The residual, expanded. It is zero.
    """
    last, beyond = 6, 4
    values = {
        index: sympy.Symbol(f"f_{index}") for index in range(-beyond, last + beyond + 1)
    }
    ends = (values[0] + values[last]) / 2
    box = sympy.Add(*(values[index] for index in range(1, last))) + ends
    full = sympy.Add(*values.values())
    outside = sympy.Add(
        *(values[index] for index in values if index < 0 or index > last)
    )
    return sympy.expand(box - (full - outside - ends))


def envelope(name: str, point: sympy.Expr, spread: sympy.Expr) -> sympy.Expr:
    """Part A: one of the prior-side envelopes `E(t)`.

    Args:
        name: which envelope, one of `ENVELOPES`.
        point: `t`, the position in prior widths.
        spread: the prior spread `σ`.

    Returns:
        `φ(t)`, `(μ* + σ|t|)φ(t)` or `4σ²t²φ(t)`. Each is even in `t`, so one
        envelope serves both tails.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return {
        "mass": symbolic.standard_normal(point),
        "first_moment": (cell.RIDGE_MEAN + spread * sympy.Abs(point))
        * symbolic.standard_normal(point),
        "second_moment": 4 * spread**2 * point**2 * symbolic.standard_normal(point),
    }[name]


def envelope_slope_residuals() -> dict[str, sympy.Expr]:
    """Each prior envelope's derivative against the form the notes give.

    The forms are `−tφ`, `φ(σ − tμ* − σt²)` and `4σ²tφ(2 − t²)`.

    Returns:
        The three residuals by envelope name, simplified. Each is zero.
    """
    point, spread = sympy.symbols("t sigma", positive=True)
    claimed = {
        "mass": -point * symbolic.standard_normal(point),
        "first_moment": symbolic.standard_normal(point)
        * (spread - point * cell.RIDGE_MEAN - spread * point**2),
        "second_moment": 4
        * spread**2
        * point
        * symbolic.standard_normal(point)
        * (2 - point**2),
    }
    return {
        name: sympy.simplify(sympy.diff(envelope(name, point, spread), point) - form)
        for name, form in claimed.items()
    }


def slope_brackets_past_edge() -> dict[str, sympy.Poly]:
    """The bracket in two of the slopes, at `t = 12 + s`, as a polynomial in `s`.

    The first-moment slope is `φ·(σ − tμ* − σt²)` and the second-moment slope is
    `4σ²tφ·(2 − t²)`. With every coefficient negative, each bracket is negative for
    all `s ≥ 0`, so the envelope falls on the whole tail. The mass envelope's slope
    `−tφ` has no bracket to check.

    Returns:
        The two polynomials by envelope name.
    """
    excess, spread = sympy.symbols("s sigma", positive=True)
    point = EDGE + excess
    return {
        "first_moment": sympy.Poly(
            sympy.expand(spread - point * cell.RIDGE_MEAN - spread * point**2), excess
        ),
        "second_moment": sympy.Poly(sympy.expand(2 - point**2), excess),
    }


def envelope_domination_residual() -> sympy.Expr:
    """`4t² − (t + 12)² − (t − 12)(3t + 12)`, row (c)'s envelope past the edge.

    `|x − μ̂| ≤ σ|t| + 12σ`, and the factored gap is non-negative once `|t| ≥ 12`.

    Returns:
        The residual, expanded. It is zero.
    """
    point = sympy.Symbol("t", positive=True)
    return sympy.expand(
        4 * point**2 - (point + EDGE) ** 2 - (point - EDGE) * (3 * point + EDGE)
    )


def tail_moment_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """`L2b` and the equality in `L2c`, by integration.

    Returns:
        `∫_n^∞ tφ − φ(n)` and `∫_n^∞ t²φ − (nφ(n) + Φ̄(n))`, simplified. Both zero.
    """
    point, edge = sympy.symbols("t n", positive=True)
    first = sympy.integrate(
        point * symbolic.standard_normal(point), (point, edge, sympy.oo)
    )
    second = sympy.integrate(
        point**2 * symbolic.standard_normal(point), (point, edge, sympy.oo)
    )
    return (
        sympy.simplify(first - symbolic.standard_normal(edge)),
        sympy.simplify(
            (
                second
                - edge * symbolic.standard_normal(edge)
                - symbolic.upper_tail(edge)
            ).rewrite(sympy.erf)
        ),
    )


def mills_ratio_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """`L2a`, through the slope and the limit of `φ(n)/n − Φ̄(n)`.

    The slope is `−φ(n)/n²`, which is negative, and the limit at infinity is zero. A
    function that falls to zero is positive, so `Φ̄(n) ≤ φ(n)/n` for every `n > 0`.

    Returns:
        The slope plus `φ(n)/n²`, simplified, and the limit. Both are zero.
    """
    edge = sympy.Symbol("n", positive=True)
    gap = symbolic.standard_normal(edge) / edge - symbolic.upper_tail(edge)
    return (
        sympy.simplify(
            sympy.diff(gap, edge) + symbolic.standard_normal(edge) / edge**2
        ),
        sympy.limit(gap, edge, sympy.oo),
    )


def precise_envelope(
    name: str, spread: sympy.Expr
) -> collections.abc.Callable[[mpmath.mpf], mpmath.mpf]:
    """One of the prior-side envelopes as a function at the working precision.

    Args:
        name: which envelope, one of `ENVELOPES`.
        spread: the prior spread `σ`, exact.

    Returns:
        `E(t)` at an `mpmath` position.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    # The spread goes in as an argument, so no rational is printed as a float. The
    # position is left real, since a positive symbol would drop the |t|.
    point = sympy.Symbol("t", real=True)
    free_spread = sympy.Symbol("sigma", positive=True)
    general = sympy.lambdify(
        (point, free_spread), envelope(name, point, free_spread), modules=MP
    )
    spread_value = lattice_sums.to_precise(spread)
    return lambda position: general(position, spread_value)


def lemma_one_margin(
    envelope_at: collections.abc.Callable[[mpmath.mpf], mpmath.mpf],
    edge: mpmath.mpf,
    step: mpmath.mpf,
) -> mpmath.mpf:
    """`∫_edge^∞ E − step·Σ_{j≥1} E(edge + j·step)`, for one envelope.

    The node sum stops where what is left cannot matter. Once the envelope falls for
    good, the nodes past `x` add at most `∫_x^∞ E / step`. So the sum is checked at
    256 nodes, then at each doubling, and ends when that integral is under `10^−70`
    of the whole one. The rule is relative, so an envelope of any size is summed to
    the same sixty digits. That last integral is then taken off the margin, since
    the nodes left out could add up to it.

    The integrals are adaptive quadrature at the working precision. They are accurate
    and not certified.

    Args:
        envelope_at: the envelope `E` at a position, at the working precision.
        edge: where the tail starts, in the envelope's own units.
        step: the lattice step in the same units.

    Returns:
        A lower bound on the margin, short of it by at most `10^−70` of the
        integral. If it is positive, Lemma 1 holds for this envelope.

    Raises:
        ArithmeticError: if the sum has not settled within `_LEMMA_ONE_NODES` nodes.
            That is a limit of summing node by node. It says nothing about whether
            Lemma 1 holds for the envelope.
    """
    # mpmath's quadrature works to an absolute tolerance, so a small envelope is
    # brought to order one before it is integrated and scaled back after.
    scale = abs(envelope_at(edge)) or MP.mpf(1)

    def integral_from(start: mpmath.mpf) -> mpmath.mpf:
        return scale * MP.quad(
            lambda position: envelope_at(position) / scale,
            [start, start + 2, start + 8, start + 40, MP.inf],
        )

    integral = integral_from(edge)
    negligible = MP.mpf(10) ** -(lattice_sums.DIGITS + 10) * abs(integral)
    total = MP.mpf(0)
    next_check = _LEMMA_ONE_FIRST_CHECK
    for index in range(1, _LEMMA_ONE_NODES + 1):
        position = edge + index * step
        total += envelope_at(position)
        if index == next_check:
            left_out = abs(integral_from(position))
            if left_out <= negligible:
                return integral - step * total - left_out
            next_check *= 2
    raise ArithmeticError(
        f"the node sum has not settled after {_LEMMA_ONE_NODES} nodes. The envelope"
        " falls too slowly for a node-by-node sum to reach the working precision"
    )


def tail_bounds(spread: sympy.Expr) -> dict[str, sympy.Expr]:
    """Part A: the bound on both tails of each of the four prior-side sums.

    One side's tail is at most `∫_12^∞ E dt + 0.0075·E(12)`, by Lemma 1, and the
    integrals come from Lemma 2.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The bounds for `m_π`, `Σxπ`, `Σ(x − μ̂)²π` and `Σf_y`, exact.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    edge_density = symbolic.standard_normal(EDGE)  # φ(12)
    mass = 2 * edge_density * (1 / EDGE + PRIOR_HALF_STEP)
    return {
        "mass": mass,
        "first_moment": 2
        * edge_density
        * (
            cell.RIDGE_MEAN / EDGE
            + spread
            + PRIOR_HALF_STEP * (cell.RIDGE_MEAN + EDGE * spread)
        ),
        "second_moment": 8
        * spread**2
        * edge_density
        * (EDGE + 1 / EDGE + PRIOR_HALF_STEP * EDGE**2),
        "joint": mass / sympy.sqrt(2 * sympy.pi),
    }


def mean_offset_residual() -> sympy.Expr:
    """Part B: `μ̂ − μ* − (e₁ − μ*e₀)/(1 + e₀)`, with `μ̂ = (μ* + e₁)/(1 + e₀)`.

    Returns:
        The residual, simplified. It is zero.
    """
    ridge = sympy.Symbol("mustar", positive=True)
    mass_error, first_error = sympy.symbols("e0 e1", real=True)
    estimate = (ridge + first_error) / (1 + mass_error)
    return sympy.simplify(
        estimate - ridge - (first_error - ridge * mass_error) / (1 + mass_error)
    )


def variance_ratio_residual() -> sympy.Expr:
    """Part B: `ŝ²/σ² − 1` against the notes' rearrangement.

    `ŝ² = (σ² + (μ̂ − μ*)² + e₂)/(1 + e₀)`.

    Returns:
        The residual, simplified. It is zero.
    """
    spread = sympy.Symbol("sigma", positive=True)
    offset, mass_error, second_error = sympy.symbols("d e0 e2", real=True)
    variance = (spread**2 + offset**2 + second_error) / (1 + mass_error)
    claimed = (offset**2 / spread**2 + second_error / spread**2 - mass_error) / (
        1 + mass_error
    )
    return sympy.simplify(variance / spread**2 - 1 - claimed)


def frozen_noise_residual() -> sympy.Expr:
    """Part B: `R̂ − R̄ − κ(μ̂ − μ*)(μ̂ + μ*)`.

    Returns:
        The residual, expanded. It is zero.
    """
    estimate = sympy.Symbol("muhat", real=True)
    return sympy.expand(
        cell.observation_noise(estimate)
        - cell.observation_noise(cell.RIDGE_MEAN)
        - cell.CURVATURE * (estimate - cell.RIDGE_MEAN) * (estimate + cell.RIDGE_MEAN)
    )


def gain_ratio_residual() -> sympy.Expr:
    """Part B: `K/K* − 1 − (2δ − ρ)/(σ²(1 + δ) + 2 + ρ)`.

    `ŝ² = σ²(1 + δ)` and `R̂ = 2 + ρ`, with `K* = σ²/(σ² + 2)`.

    Returns:
        The residual, simplified. It is zero.
    """
    spread = sympy.Symbol("sigma", positive=True)
    variance_shift, noise_shift = sympy.symbols("delta rho", real=True)
    variance = spread**2 * (1 + variance_shift)
    noise = cell.PLUG_IN_NOISE + noise_shift
    gain = variance / (variance + noise)
    exact_gain = spread**2 / (spread**2 + cell.PLUG_IN_NOISE)
    claimed = (2 * variance_shift - noise_shift) / (
        spread**2 * (1 + variance_shift) + 2 + noise_shift
    )
    return sympy.simplify(gain / exact_gain - 1 - claimed)


def pin_bounds(spread: sympy.Expr) -> dict[str, sympy.Expr]:
    """Part B: how far the grid's `μ̂`, `ŝ²`, `R̂` and `K` can sit from the truth.

    Each grid error is at most its Part A tail. The Route B errors are below
    `10^−404` and change no digit of these.

    Args:
        spread: the prior spread `σ`.

    Returns:
        Bounds on `|μ̂ − μ*|`, `|ŝ²/σ² − 1|`, `|R̂ − R̄|`, `|μ̂ + μ*|` and `|K/K* − 1|`.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    tails = tail_bounds(spread)
    mass_error, first_error = tails["mass"], tails["first_moment"]
    mean_pin = (first_error + cell.RIDGE_MEAN * mass_error) / (1 - mass_error)
    variance_pin = (
        mean_pin**2 / spread**2 + tails["second_moment"] / spread**2 + mass_error
    ) / (1 - mass_error)
    noise_pin = cell.CURVATURE * mean_pin * (2 * cell.RIDGE_MEAN + mean_pin)
    gain_pin = (2 * variance_pin + noise_pin) / (
        spread**2 * (1 - variance_pin) + 2 - noise_pin
    )
    return {
        "mean": mean_pin,
        "variance": variance_pin,
        "noise": noise_pin,
        "mean_sum": 2 * cell.RIDGE_MEAN + mean_pin,
        "gain": gain_pin,
    }


def edge_distance(spread: sympy.Expr) -> sympy.Expr:
    """Part C: `n* = (12s_p − 9σ)/√2`.

    The gap from `m_q` to the nearer edge of the state box at the most extreme reading,
    in plug-in posterior widths, with the exact `K*` and `v_q*`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `n*`.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return (
        EDGE * cell.predictive_spread(spread) - cell.OBSERVATION_HALF_WIDTH * spread
    ) / sympy.sqrt(2)


def edge_distance_residuals() -> dict[str, sympy.Expr]:
    """Part C's three closed forms, and the slope of `12s_p − 9σ`.

    Returns:
        Residuals by name: `pulled_reach` for `K*·9s_p = 9σ²/s_p`,
        `plug_in_deviation` for `√v_q* = σ√2/s_p`, `edge_distance` for `n*`, and
        `slope` for `d/dσ(12s_p − 9σ) = 12σ/s_p − 9`. Each is simplified and zero.
    """
    spread = sympy.Symbol("sigma", positive=True)
    scale = cell.predictive_spread(spread)  # s_p
    gain = spread**2 / scale**2  # K*
    variance = (1 - gain) * spread**2  # v_q*
    reach = cell.OBSERVATION_HALF_WIDTH  # 9
    return {
        "pulled_reach": sympy.simplify(
            gain * reach * scale - reach * spread**2 / scale
        ),
        "plug_in_deviation": sympy.simplify(
            sympy.sqrt(variance) - spread * sympy.sqrt(2) / scale
        ),
        "edge_distance": sympy.simplify(
            (EDGE * spread - reach * spread**2 / scale)
            / (spread * sympy.sqrt(2) / scale)
            - edge_distance(spread)
        ),
        "slope": sympy.simplify(
            sympy.diff(EDGE * scale - reach * spread, spread)
            - (EDGE * spread / scale - reach)
        ),
    }


def edge_distance_move(spread: sympy.Expr) -> mpmath.mpf:
    """Part C: the most Part B's pins can move the edge distance off `n*`.

    `ŝ²` and `R̂` are put at each of the four corners of their pinned ranges, with
    `|μ̂ − μ*|` at its cap, and `K`, `v_q` and the edge distance rebuilt there. The
    ranges are about `1e−30` wide, relatively, and the edge distance is linear in
    them to that order, so a corner holds the largest move.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The largest `|n − n*|` over the four corners.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    pins = {
        name: lattice_sums.to_precise(value)
        for name, value in pin_bounds(spread).items()
    }
    spread_value = lattice_sums.to_precise(spread)
    reach = lattice_sums.observation_reach(spread_value)  # 9s_p
    distance = lattice_sums.to_precise(edge_distance(spread))  # n*
    moves = []
    for variance_sign, noise_sign in itertools.product((1, -1), repeat=2):
        variance = spread_value**2 * (1 + variance_sign * pins["variance"])  # ŝ²
        noise = lattice_sums.PLUG_IN_NOISE + noise_sign * pins["noise"]  # R̂
        gain = variance / (variance + noise)
        plug_in_variance = (1 - gain) * variance
        moved = (
            lattice_sums.state_reach(spread_value) - pins["mean"] - gain * reach
        ) / MP.sqrt(plug_in_variance)
        moves.append(abs(moved - distance))
    return max(moves)


def prior_margins(spread_index: int) -> dict[str, float]:
    """Parts A and B against the sixty-digit prior sums they bound.

    A margin is the bound minus the size of the actual error, relative to the bound.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The margins of the three prior tails and of the pins on `μ̂`, `ŝ²`, `R̂` and
        `K`, by name. None is negative if every bound holds.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    exact = cell.SPREADS[spread_index]
    spread = lattice_sums.precise_spread(spread_index)
    sums = lattice_sums.rebuild_prior_sums(spread)
    tails = {
        name: lattice_sums.to_precise(value)
        for name, value in tail_bounds(exact).items()
    }
    pins = {
        name: lattice_sums.to_precise(value)
        for name, value in pin_bounds(exact).items()
    }
    exact_gain = spread**2 / (spread**2 + lattice_sums.PLUG_IN_NOISE)  # K*

    def margin(bound, error):
        return float((bound - abs(error)) / bound)

    return {
        "mass": margin(tails["mass"], sums.mass_error),
        "first_moment": margin(tails["first_moment"], sums.first_error),
        "second_moment": margin(tails["second_moment"], sums.second_error),
        "mean": margin(pins["mean"], sums.mean - lattice_sums.RIDGE_MEAN),
        "variance": margin(pins["variance"], sums.variance / spread**2 - 1),
        "noise": margin(pins["noise"], sums.frozen_noise - lattice_sums.PLUG_IN_NOISE),
        "gain": margin(pins["gain"], sums.gain / exact_gain - 1),
    }


def main() -> None:
    """Check pages 20 to 25 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    largest = cell.LARGEST_SPREAD
    smallest = cell.SPREADS[0]

    print("=== The regrouping, and Lemmas 1 and 2 ===")
    assert regrouping_residual() == 0
    print("  box sum = full lattice sum - nodes past the box - half the two ends")
    for name in ENVELOPES:
        # Two of the envelopes depend on the spread, so each is taken at all of them.
        margins = [
            lemma_one_margin(
                precise_envelope(name, value),
                lattice_sums.to_precise(EDGE),
                lattice_sums.to_precise(cell.STATE_STEP),
            )
            for value in cell.SPREADS
        ]
        print(
            f"  Lemma 1, {name:<14} integral - node sum = {MP.nstr(margins[-1], 4)}"
            f" at sigma = {float(largest):g}, positive at all {len(margins)} spreads"
        )
        assert min(margins) > 0, (name, margins)
    first, second = tail_moment_residuals()
    assert first == 0
    assert second == 0
    slope, limit = mills_ratio_residuals()
    assert slope == 0
    assert limit == 0
    print("  Lemma 2: L2b and L2c by integration, L2a because phi(n)/n - tail falls")
    for quarter in range(1, 161):
        edge = MP.mpf(quarter) / 4
        tail = lattice_sums.upper_tail(edge)
        density = lattice_sums.standard_normal(edge)
        assert tail <= density / edge

    print("\n=== Part A: the four prior-side tails ===")
    for name, residual in envelope_slope_residuals().items():
        assert residual == 0, name
    for name, bracket in slope_brackets_past_edge().items():
        assert all(coefficient.is_negative for coefficient in bracket.all_coeffs()), (
            name
        )
    assert envelope_domination_residual() == 0
    print("  each envelope's slope is as written and negative for t >= 12")
    edge_density = symbolic.to_float(symbolic.standard_normal(EDGE))
    print(f"  phi(12) = {edge_density:.4e}")
    assert 2.14e-32 < edge_density <= 2.15e-32
    tails = {
        name: symbolic.to_float(value) for name, value in tail_bounds(largest).items()
    }
    for name, value in tails.items():
        print(f"  {name:<14} both tails <= {value:.5e}")
    assert tails["mass"] <= 3.9e-33
    assert tails["joint"] <= 1.6e-33
    assert PAGE_FIGURES["first_moment_tails"] < tails["first_moment"] <= 4.6e-32
    assert PAGE_FIGURES["second_moment_tails"] < tails["second_moment"] <= 1.2e-30
    print(
        f"  rows (b) and (c) on the page, {PAGE_FIGURES['first_moment_tails']:g} and"
        f" {PAGE_FIGURES['second_moment_tails']:g}, round down"
    )
    relative_second = symbolic.to_float(
        tail_bounds(largest)["second_moment"] / largest**2
    )
    assert relative_second <= 2.3e-30
    assert (
        symbolic.to_float(tail_bounds(smallest)["first_moment"]) < tails["first_moment"]
    )
    # The joint's envelope needs nothing computed: `R ≥ 1` and a non-positive exponent
    # give `N(y; x, R) ≤ (2π)^{−½}` at every state and reading.

    print("\n=== Part B: the grid prior's mean and variance ===")
    assert mean_offset_residual() == 0
    assert variance_ratio_residual() == 0
    assert frozen_noise_residual() == 0
    assert gain_ratio_residual() == 0
    worst = dict.fromkeys(pin_bounds(largest), 0.0)
    for value in cell.SPREADS:
        for name, bound in pin_bounds(value).items():
            worst[name] = max(worst[name], symbolic.to_float(bound))
    for name, bound in worst.items():
        print(f"  {name:<9} at most {bound:.5e} over the {len(cell.SPREADS)} spreads")
    assert worst["mean"] <= 6e-32
    assert worst["variance"] <= 3e-30
    assert worst["noise"] <= 4e-32
    assert worst["mean_sum"] <= 6.33
    assert worst["gain"] <= 1e-29
    assert 0.5 / worst["variance"] > 1e29
    print("  sigma^2/2 <= shat^2 <= 2 sigma^2 holds with 29 decades to spare")

    print("\n=== Part C: where the plug-in posterior sits ===")
    for name, residual in edge_distance_residuals().items():
        assert residual == 0, name
    ratio = symbolic.to_float(largest / cell.predictive_spread(largest))
    assert ratio < 0.45
    assert symbolic.to_float(EDGE * largest / cell.predictive_spread(largest)) < 9
    distances = [symbolic.to_float(edge_distance(value)) for value in cell.SPREADS]
    assert distances == sorted(distances, reverse=True)
    print(f"  sigma/s_p <= {ratio:.4f}, so n* falls as sigma rises")
    for spread_index, drafted in PAGE_EDGE_DISTANCES.items():
        print(
            f"  sigma = {float(cell.SPREADS[spread_index]):.3f}:"
            f" n* = {distances[spread_index]:.4f}   page {drafted:g}"
        )
        assert abs(distances[spread_index] - drafted) < 0.05
    # n* is used as a lower bound, so a figure above it is on the unsafe side.
    assert [
        spread_index
        for spread_index, drafted in PAGE_EDGE_DISTANCES.items()
        if drafted > distances[spread_index]
    ] == [0, 8]
    rounded_down = [
        math.floor(100 * distances[spread_index]) / 100 for spread_index in (0, 8)
    ]
    print(
        f"  the page's {PAGE_EDGE_DISTANCES[0]:.1f} and {PAGE_EDGE_DISTANCES[8]:.1f}"
        f" round up. n* is {rounded_down[0]:.2f} and {rounded_down[1]:.2f} there"
    )
    assert rounded_down == [11.96, 11.48]
    move = max(float(edge_distance_move(value)) for value in cell.SPREADS)
    print(f"  the pins move n by at most {move:.2e}")
    assert move < 1e-27

    print("\n=== The prior sums at sixty digits, against Parts A and B ===")
    tightest = 1.0
    for spread_index in range(len(cell.SPREADS)):
        margins = prior_margins(spread_index)
        assert min(margins.values()) >= 0.0, (spread_index, margins)
        assert min(margins, key=lambda name: margins[name]) == "mass"
        tightest = min(tightest, margins["mass"])
    print(
        f"  every bound holds at all {len(cell.SPREADS)} spreads. The tightest is"
        " m_pi's, by"
        f" {tightest:.3f}"
    )
    assert f"{tightest:.3f}" == "0.086"
    centred = lattice_sums.rebuild_prior_sums(
        lattice_sums.precise_spread(len(cell.SPREADS) - 1)
    )
    offset = abs(centred.mean - lattice_sums.RIDGE_MEAN)
    print(
        f"  muhat - mu* on the lattice is {MP.nstr(offset, 2)}. The lattice is"
        " symmetric about mu*, so it puts no error into muhat or Rhat"
    )
    assert offset < MP.mpf(10) ** -50


if __name__ == "__main__":
    main()
