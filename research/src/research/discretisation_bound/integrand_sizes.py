"""Pages 44 to 49 of the derivation: the observation grid, parts E and F (step 1.8).

Part B's error formula needs two sizes for each integrand: a bound on it over the
rectangle `Ω`, and a bound over the two end discs. Part E derives the four. It bounds
`P`, the average of `G` over `τ`, one piece at a time, which gives `P̄`. It bounds `p*`
far from the prior mean with step 1.7's shells, which gives `p̂`. The sizes follow from
those two, Part C's growth factor and `D5`'s bound on the logarithm. Part F puts the
sizes into the formula. The notes leave Part F's numbers and a worked example to a
script that is not in the scan, so the figures printed here for them are this
module's own. Run::

    uv run --no-sync python -m research.discretisation_bound.integrand_sizes

What is checked, in the notes' order:

1. **E1, the state off the real axis.** The real and imaginary parts of `x` and
   `y − x`, and `Re R(x) − A_η = κ(Re x)²`, exactly. `K ≤ 0.1968` and `A_η ≥ 0.9993`
   in rationals.
2. **E2, `P̄`.** The three averaged squares behind the table, exactly. Each row above
   the average of its piece's modulus, and `|P| ≤ P̄`, on a grid over `Ω`. `P̄` growing
   with `t` and `|η|` on a mesh.
3. **E3, `p̂`.** The slope in `R`, the join of the first two cases and the step down
   at `d_j = 1`, exactly. `n_j` above the likelihood on a grid of noises and gaps.
   `p̂` above `p*` along the real axis, and never rising.
4. **E4 and E5, the four sizes.** `q|log q|` exactly. The sizes at sixty digits. Each
   above its integrand on a grid over `Ω` or over the end discs.
5. **Part F, the numbers.** The error formula at the order that makes it smallest, for
   both integrands at every spread, and the actual trapezoid error under it.

The grids are float quadrature, which corroborates and does not prove. The sizes and
the bounds are sums at sixty digits, accurate and not certified. Jensen's step and
the analyticity of `P` are the notes' arguments and have no code.
"""

import dataclasses
import functools
import itertools
import math

import mpmath
import numpy as np
import sympy

from research.discretisation_bound import (
    cell,
    lattice_sums,
    observation_grid,
    outside_readings,
    predictive,
)
from research.discretisation_bound.lattice_sums import MP
from research.explorations import threshold

__all__ = [
    "LARGEST_ORDER",
    "PAGE_DENOMINATOR_SIZE",
    "PAGE_EDGE_DENSITY_CAP",
    "PAGE_GAIN_CAP",
    "PAGE_NOISE_FLOOR",
    "RECTANGLE_CHECKS",
    "RESULT_TABLE",
    "ROWS",
    "RectangleReport",
    "Sizes",
    "averaged_square_residuals",
    "denominator_trapezoid_error",
    "density_cap",
    "density_cap_checks",
    "disc_ratios",
    "entropy_term_residuals",
    "gain",
    "likelihood_peak_residuals",
    "log_ratio_cap_growth",
    "log_ratio_cap_rows",
    "main",
    "noise_floor",
    "numerator_trapezoid_error",
    "rectangle_checks",
    "shell_cap",
    "shell_cap_ratio",
    "sizes",
    "state_parts_residuals",
    "trapezoid_bound",
]

PAGE_GAIN_CAP = sympy.Rational(1968, 10000)
"""`K ≤ 0.1968`, the page's cap on the plug-in gain."""

PAGE_NOISE_FLOOR = sympy.Rational(9993, 10000)
"""`A_η ≥ 0.9993`, the page's floor on `Re R(x)` over the rectangle."""

PAGE_DENOMINATOR_SIZE = sympy.Rational(4322, 10000)
"""`M_Ω(D) ≤ 0.4322`."""

PAGE_EDGE_DENSITY_CAP = sympy.Rational(25, 10**11)
"""`p̂_e ≤ 2.5e−10` at every spread."""

ROWS = ("constant", "posterior", "prior", "log_noise", "likelihood")
"""The five pieces of `G` in the page's order, under `predictive`'s names."""

RECTANGLE_CHECKS = (
    *ROWS,
    "average",
    "density",
    "denominator",
    "pointwise",
    "numerator",
)
"""The statements `rectangle_checks` reports on, in its order."""

LARGEST_ORDER = 39
"""The largest `m` `trapezoid_bound` tries. The formula holds at every `m ≥ 1`."""

RESULT_TABLE = {
    0: ("9.7e-18", "43.69", "1.5e-15", "19", "2.6e-13", "2.5e-15"),
    8: ("5.1e-17", "43.63", "7.6e-15", "19", "2.7e-13", "2.7e-15"),
    11: ("7.4e-15", "43.20", "1.1e-12", "19", "4.4e-13", "4.4e-15"),
    12: ("1.9e-13", "42.72", "2.6e-11", "19", "8.1e-13", "8.1e-15"),
    13: ("7.2e-12", "41.85", "9.5e-10", "18", "4.0e-12", "3.8e-14"),
    14: ("2.5e-10", "40.36", "3.0e-08", "17", "7.8e-11", "7.1e-13"),
}
"""The RESULT's table for Part F. Spread index to `p̂_e`, `M_Ω(N)`, `M_edge(N)`, `m`,
`ε_N` and `ε_D`, each bound rounded up to the figures shown."""

_HEIGHTS = (0.0, 0.2, 0.4)
"""The imaginary parts `η` the rectangle is sampled at. Each function here takes
conjugate values at `u − iη` and `u + iη`, so the lower half adds nothing."""

_PEAK = lattice_sums.standard_normal(MP.mpf(0))
"""`(2π)^{−1/2}`, the most a likelihood with `R ≥ 1` can be."""

_STATE_CUTS = (-40, -20, -10, -6, -3, 0, 3, 6, 10, 20, 40)
"""Where the quadrature over states is split, in prior widths."""

_ROUNDOFF = 1e-12


def gain(spread: sympy.Expr) -> sympy.Expr:
    """E1: the exact plug-in gain `K = σ²/s_p²`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `K`.
    """
    return spread**2 / cell.predictive_spread(spread) ** 2


def noise_floor(gain_cap: sympy.Expr, height: sympy.Expr) -> sympy.Expr:
    """E1: `A_η = 1 − κK²η²`, the floor on `Re R(x)` at height `η`.

    Args:
        gain_cap: `K`, or a cap on it.
        height: `η`.

    Returns:
        `A_η`.
    """
    return 1 - cell.CURVATURE * gain_cap**2 * height**2


def _complex_state() -> dict[str, sympy.Expr]:
    """E1's symbols: a reading `y = u + iη` and the state `x = m_y + √v·τ` under it."""
    real_part, height, width = sympy.symbols("u eta tau", real=True)
    spread = sympy.Symbol("sigma", positive=True)
    plug_in_gain = gain(spread)  # K
    variance = cell.PLUG_IN_NOISE * plug_in_gain  # v
    reading = real_part + sympy.I * height
    mean = cell.RIDGE_MEAN + plug_in_gain * (reading - cell.RIDGE_MEAN)  # m_y
    return {
        "u": real_part,
        "eta": height,
        "tau": width,
        "sigma": spread,
        "K": plug_in_gain,
        "v": variance,
        "y": reading,
        "x": sympy.expand(mean + sympy.sqrt(variance) * width),
    }


def state_parts_residuals() -> tuple[sympy.Expr, ...]:
    """E1: where the state sits off the real axis.

    Returns:
        Five residuals, each zero. `Re x`, `Im x`, `Re(y − x)` and `Im(y − x)` against
        the page's lines, then `Re R(x) − A_η − κ(Re x)²`. The last shows the floor,
        since what it leaves over is a square.
    """
    names = _complex_state()
    state, reading, plug_in_gain = names["x"], names["y"], names["K"]
    offset = names["u"] - cell.RIDGE_MEAN
    drift = sympy.sqrt(names["v"]) * names["tau"]
    gap = sympy.expand(reading - state)
    residuals = (
        sympy.re(state) - (cell.RIDGE_MEAN + plug_in_gain * offset + drift),
        sympy.im(state) - plug_in_gain * names["eta"],
        sympy.re(gap) - ((1 - plug_in_gain) * offset - drift),
        sympy.im(gap) - (1 - plug_in_gain) * names["eta"],
        sympy.re(sympy.expand(cell.observation_noise(state)))
        - noise_floor(plug_in_gain, names["eta"])
        - cell.CURVATURE * sympy.re(state) ** 2,
    )
    return tuple(sympy.simplify(residual) for residual in residuals)


def averaged_square_residuals() -> tuple[sympy.Expr, ...]:
    """E2: the three averages over `τ` the table's rows are built on.

    Each squared modulus is a quadratic in `τ`, so its average needs only `E[τ] = 0`
    and `E[τ²] = 1`.

    Returns:
        Three residuals, each zero: `E|x − μ*|²`, `E|y − x|²` and `E|x|²` against
        `K²(u − μ*)² + v + K²η²`, `(1 − K)²(u − μ*)² + v + (1 − K)²η²` and
        `(μ* + K(u − μ*))² + v + K²η²`.
    """
    names = _complex_state()
    state, plug_in_gain, variance = names["x"], names["K"], names["v"]
    offset = names["u"] - cell.RIDGE_MEAN
    height = names["eta"]

    def averaged(point: sympy.Expr) -> sympy.Expr:
        squared_modulus = sympy.re(point) ** 2 + sympy.im(point) ** 2
        quadratic = sympy.Poly(sympy.expand(squared_modulus), names["tau"])
        return quadratic.coeff_monomial(1) + quadratic.coeff_monomial(names["tau"] ** 2)

    residuals = (
        averaged(state - cell.RIDGE_MEAN)
        - (plug_in_gain**2 * offset**2 + variance + plug_in_gain**2 * height**2),
        averaged(sympy.expand(names["y"] - state))
        - (
            (1 - plug_in_gain) ** 2 * offset**2
            + variance
            + (1 - plug_in_gain) ** 2 * height**2
        ),
        averaged(state)
        - (
            (cell.RIDGE_MEAN + plug_in_gain * offset) ** 2
            + variance
            + plug_in_gain**2 * height**2
        ),
    )
    return tuple(sympy.simplify(residual) for residual in residuals)


def log_ratio_cap_rows(
    spread: mpmath.mpf, distance: mpmath.mpf, height: mpmath.mpf
) -> tuple[mpmath.mpf, ...]:
    """E2: the five rows of the table, which add up to `P̄(t, η)`.

    Args:
        spread: the prior spread `σ`.
        distance: `t = |u − μ*|`.
        height: `η`.

    Returns:
        The bound on each averaged piece of `G`, in the order of `ROWS`.
    """
    scale_squared = lattice_sums.predictive_spread(spread) ** 2  # s_p²
    plug_in_gain = spread**2 / scale_squared  # K
    variance = lattice_sums.PLUG_IN_NOISE * plug_in_gain  # v
    curvature = lattice_sums.to_precise(cell.CURVATURE)  # κ
    lifted = plug_in_gain**2 * height**2  # K²η²
    floor = 1 - curvature * lifted  # A_η
    state_square = (
        (lattice_sums.RIDGE_MEAN + plug_in_gain * distance) ** 2 + variance + lifted
    )
    return (
        MP.log(MP.pi * scale_squared) / 2,
        MP.mpf(1) / 2,
        (plug_in_gain**2 * distance**2 + variance + lifted) / (2 * spread**2),
        (-MP.log(floor) + MP.log(1 + curvature * state_square) + MP.pi / 2) / 2,
        (
            (1 - plug_in_gain) ** 2 * distance**2
            + variance
            + (1 - plug_in_gain) ** 2 * height**2
        )
        / (2 * floor),
    )


def log_ratio_cap_growth(spread_index: int, points: int = 21) -> float:
    """E2: `P̄` grows with `t` and with `|η|`, on a mesh over `Ω`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        points: how many distances and how many heights the mesh has.

    Returns:
        The smallest step of `P̄` between neighbours along either axis.
    """
    spread = lattice_sums.precise_spread(spread_index)
    radius = lattice_sums.to_precise(observation_grid.RADIUS)
    reach = lattice_sums.observation_reach(spread) + radius
    mesh = np.array(
        [
            [
                MP.fsum(log_ratio_cap_rows(spread, distance, height))
                for height in MP.linspace(0, radius, points)
            ]
            for distance in MP.linspace(0, reach, points)
        ]
    )
    return float(min(np.diff(mesh, axis=0).min(), np.diff(mesh, axis=1).min()))


def likelihood_peak_residuals() -> tuple[sympy.Expr, ...]:
    """E3: the largest value of `R^{−1/2}e^{−d²/2R}` over the noise `R`.

    Returns:
        Four residuals, each zero. The slope of the logarithm against
        `(d² − R)/2R²`. The value at `R = d²` against `1/(d√e)`, which is the second
        case. The first case less the second at `d = √R_j`, where they meet. The
        second case at `d = 1` against `1/√e`, its share of the third case there.
    """
    variance, gap = sympy.symbols("R d", positive=True)
    logarithm = -sympy.log(variance) / 2 - gap**2 / (2 * variance)
    at_cap = sympy.exp(logarithm)  # the first case, without (2π)^{−1/2}
    at_turn = 1 / (gap * sympy.sqrt(sympy.E))  # the second
    return (
        sympy.simplify(
            sympy.diff(logarithm, variance) - (gap**2 - variance) / (2 * variance**2)
        ),
        sympy.simplify(at_cap.subs(variance, gap**2) - at_turn),
        sympy.simplify((at_cap - at_turn).subs(gap, sympy.sqrt(variance))),
        sympy.simplify(at_turn.subs(gap, 1) - sympy.exp(-sympy.Rational(1, 2))),
    )


def shell_cap(gap: mpmath.mpf, noise_cap: mpmath.mpf) -> mpmath.mpf:
    """E3: `n_j`, the most the likelihood can be for a state in shell `j`.

    Args:
        gap: `d_j`, the least distance from the reading to the shell. It can be
            negative, which the third case covers.
        noise_cap: `R_j`, the largest noise variance in the shell.

    Returns:
        The largest of `(2πR)^{−1/2}e^{−d_j²/2R}` over `1 ≤ R ≤ R_j`, or the cap
        `(2π)^{−1/2}` when `d_j < 1`.
    """
    if gap >= 1 and gap**2 >= noise_cap:  # d_j ≥ √R_j, and R_j ≥ 1
        return lattice_sums.normal_density(gap, MP.mpf(0), noise_cap)
    if gap >= 1:
        return _PEAK / (gap * MP.sqrt(MP.e))
    return _PEAK


def shell_cap_ratio(points: int = 50) -> float:
    """E3: `n_j` against the likelihood, on a grid of caps, noises and gaps.

    The gap runs from `−1` to 15 and the cap `R_j` from 1 to 99. Over the cell the
    gap is at most `9s_p + 0.4` and the cap at most `R_160`, which are under 14.7 and
    98.2 at the largest spread. The reading is as far from the state as the gap,
    where the gap is positive, or up to two units further.

    Args:
        points: how many caps, and how many noises under each cap.

    Returns:
        The largest likelihood over `n_j`. One, to roundoff, where the bound is
        attained.
    """
    largest = 0.0
    for noise_cap in np.linspace(1.0, 99.0, points):
        noises = np.linspace(1.0, noise_cap, points)[:, None]
        for gap in np.linspace(-1.0, 15.0, 65):
            distances = max(gap, 0.0) + np.array([0.0, 0.5, 2.0])
            likelihood = np.exp(-(distances**2) / (2 * noises)) / np.sqrt(
                2 * math.pi * noises
            )
            cap = float(shell_cap(MP.mpf(float(gap)), MP.mpf(float(noise_cap))))
            largest = max(largest, float(likelihood.max()) / cap)
    return largest


@functools.cache
def _shell_masses() -> tuple[mpmath.mpf, ...]:
    """`π_j` for all 160 shells out to 40 prior widths. They do not depend on `σ`."""
    width = lattice_sums.to_precise(outside_readings.SHELL_WIDTH)
    count = int(outside_readings.LAST_EDGE_CAP / outside_readings.SHELL_WIDTH)
    return tuple(
        2
        * (
            lattice_sums.upper_tail((number - 1) * width)
            - lattice_sums.upper_tail(number * width)
        )
        for number in range(1, count + 1)
    )


def density_cap(spread_index: int, distance: mpmath.mpf) -> mpmath.mpf:
    """E3: `p̂(t) = Σ_j π_j·n_j + 2Φ̄(40)·(2π)^{−1/2}`, over all 160 shells.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        distance: `t`, the least distance from the reading to `μ*`.

    Returns:
        The bound on `p*(u)` for every real reading with `|u − μ*| ≥ t`.
    """
    spread = lattice_sums.precise_spread(spread_index)
    width = lattice_sums.to_precise(outside_readings.SHELL_WIDTH)
    terms = []
    for number, mass in enumerate(_shell_masses(), start=1):
        offset = number * width * spread  # ℓ_jσ
        noise_cap = lattice_sums.noise(lattice_sums.RIDGE_MEAN + offset)  # R_j
        terms.append(mass * shell_cap(distance - offset, noise_cap))
    beyond = 2 * lattice_sums.upper_tail(MP.mpf(outside_readings.LAST_EDGE_CAP)) * _PEAK
    return MP.fsum(terms) + beyond


def density_cap_checks(spread_index: int, readings: int = 31) -> tuple[float, float]:
    """E3: `p̂` against `p*` along the real axis, and that `p̂` never rises.

    Together the two give the page's claim, that `p̂(t)` bounds `p*` at every reading
    at least `t` from `μ*`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        readings: how many distances to take, from 0 to `9s_p + 0.4`.

    Returns:
        The largest `p*(μ* ± t)/p̂(t)`, and the largest rise of `p̂` from one distance
        to the next, relative to `p̂`.
    """
    spread = float(cell.SPREADS[spread_index])
    reach = predictive.observation_reach(spread) + float(observation_grid.RADIUS)
    distances = np.linspace(0.0, reach, readings)
    caps = [density_cap(spread_index, MP.mpf(float(value))) for value in distances]
    largest_ratio = max(
        predictive.density(spread, threshold.RIDGE_MEAN + sign * value).real
        / float(cap)
        for value, cap in zip(distances, caps, strict=True)
        for sign in (-1, 1)
    )
    largest_rise = max(
        float((after - before) / before) for before, after in itertools.pairwise(caps)
    )
    return float(largest_ratio), largest_rise


def entropy_term_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """E5: `q|log q|` on `(0, 1]`, where it is `−q log q`.

    Returns:
        Two residuals, each zero. The slope against `−log q − 1`, which is positive
        below `q = 1/e` and negative above it. The value at `q = 1/e` against `1/e`.
    """
    mass = sympy.Symbol("q", positive=True)
    term = -mass * sympy.log(mass)
    return (
        sympy.simplify(sympy.diff(term, mass) + sympy.log(mass) + 1),
        sympy.simplify(term.subs(mass, 1 / sympy.E) - 1 / sympy.E),
    )


@dataclasses.dataclass(frozen=True)
class Sizes:
    """Part E's sizes at one spread.

    Attributes:
        log_ratio_cap: `P̄(9s_p + 0.4, 0.4)`, the most `|P|` can be on `Ω`.
        pull_cap: `S_max = μ* + 9s_p + 0.4 + 1.5812`.
        bracket: `P̄ + 0.4·S_max + 2.15 + π/2`, the factor on `p*` in both numerator
            sizes.
        edge_density: `p̂_e = p̂(9s_p − 0.4)`.
        denominator: `M_Ω(D)`.
        denominator_edge: `M_edge(D)`.
        numerator: `M_Ω(N)`.
        numerator_edge: `M_edge(N)`.
    """

    log_ratio_cap: mpmath.mpf
    pull_cap: mpmath.mpf
    bracket: mpmath.mpf
    edge_density: mpmath.mpf
    denominator: mpmath.mpf
    denominator_edge: mpmath.mpf
    numerator: mpmath.mpf
    numerator_edge: mpmath.mpf


@functools.cache
def sizes(spread_index: int) -> Sizes:
    """E4 and E5: the four sizes, with the page's `1.5812` and `2.15`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The sizes and what they are built from.
    """
    spread = lattice_sums.precise_spread(spread_index)
    reach = lattice_sums.observation_reach(spread)  # 9s_p
    radius = lattice_sums.to_precise(observation_grid.RADIUS)  # r
    growth = MP.exp(radius**2 / 2)  # e^{0.08}
    log_ratio_cap = MP.fsum(log_ratio_cap_rows(spread, reach + radius, radius))
    pull_cap = (
        lattice_sums.RIDGE_MEAN
        + reach
        + radius
        + lattice_sums.to_precise(observation_grid.PAGE_GAP_FILLING["pull_shift"])
    )
    bracket = (
        log_ratio_cap
        + radius * pull_cap
        + lattice_sums.to_precise(observation_grid.LOG_FLOOR_CAP)
        + MP.pi / 2
    )
    edge_density = density_cap(spread_index, reach - radius)
    return Sizes(
        log_ratio_cap=log_ratio_cap,
        pull_cap=pull_cap,
        bracket=bracket,
        edge_density=edge_density,
        denominator=growth * _PEAK,
        denominator_edge=growth * edge_density,
        numerator=growth * (1 / MP.e + _PEAK * bracket),
        numerator_edge=growth * edge_density * (abs(MP.log(edge_density)) + bracket),
    )


def _averaged_log_ratio(
    spread: float, reading: complex
) -> tuple[complex, dict[str, float]]:
    """`P(y)`, and the average over `τ` of each piece's modulus, by float quadrature."""
    mean, variance = predictive.plug_in_moments(spread, reading)
    states = mean + math.sqrt(variance) * predictive.STANDARD_NODES
    pieces = predictive.log_ratio_pieces(states, reading, mean, variance, spread)
    weights = predictive.STANDARD_DENSITY * predictive.STANDARD_STEP
    moduli = {name: float(np.sum(weights * np.abs(pieces[name]))) for name in ROWS}
    return complex(np.sum(weights * sum(pieces.values()))), moduli


def _integrands(
    spread: float, reading: complex, average: complex
) -> tuple[complex, complex]:
    """`f_D` and `f_N` at a complex reading, from `P` there and `D5`'s logarithm."""
    exact = predictive.posterior(spread, reading.real)
    density = predictive.density(spread, reading)  # p*(u + iη)
    turn = 1j * reading.imag * exact.pull_mean  # iηψ̄
    centred = density / math.exp(exact.log_density) * np.exp(turn)  # ρ̃
    logarithm = exact.log_density - turn + np.log(centred)  # L
    return density, complex(density * (average + logarithm))


@dataclasses.dataclass(frozen=True)
class RectangleReport:
    """Part E on a float grid over the rectangle `Ω`, at one spread.

    Attributes:
        ratios: the largest of what is bounded over its bound, on the grid. The five
            rows of `ROWS`, then `average` for `|P| ≤ P̄(t, η)`, `density` for
            `p*(u) ≤ (2π)^{−1/2}`, `denominator` for `|f_D| ≤ M_Ω(D)`, `pointwise`
            for E5's displayed bound on `|f_N|` at the same reading, and `numerator`
            for `|f_N| ≤ M_Ω(N)`. None is over one if its statement holds.
        pointwise_numerator: the largest value of E5's displayed bound, which takes
            `p*` and `P̄` at the same reading. `M_Ω(N)` gives away the rest.
        numerator_size: the largest `|f_N|` on the grid.
    """

    ratios: dict[str, float]
    pointwise_numerator: float
    numerator_size: float


def rectangle_checks(spread_index: int, readings: int = 41) -> RectangleReport:
    """E2, E4 and E5 on a grid over the rectangle `Ω`, in floats.

    The real part runs over `μ* ± (9s_p + 0.4)` and the height from 0 to 0.4.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        readings: how many real parts to take.

    Returns:
        The report.
    """
    spread = float(cell.SPREADS[spread_index])
    precise_spread = lattice_sums.precise_spread(spread_index)
    bound = sizes(spread_index)
    radius = float(observation_grid.RADIUS)
    reach = predictive.observation_reach(spread) + radius
    growth = math.exp(radius**2 / 2)
    log_floor_cap = float(observation_grid.LOG_FLOOR_CAP)
    pull_shift = float(observation_grid.PAGE_GAP_FILLING["pull_shift"])
    largest = dict.fromkeys(RECTANGLE_CHECKS, 0.0)

    def rows_at(distance: mpmath.mpf, height: float) -> list[float]:
        rows = log_ratio_cap_rows(precise_spread, distance, MP.mpf(height))
        return [float(row) for row in rows]

    def widen(name: str, ratio: float) -> None:
        largest[name] = max(largest[name], ratio)

    pointwise_numerator = 0.0
    numerator_size = 0.0
    for real_part in threshold.RIDGE_MEAN + np.linspace(-reach, reach, readings):
        distance = MP.mpf(abs(float(real_part) - threshold.RIDGE_MEAN))  # t
        real_density = predictive.density(spread, float(real_part)).real  # p*(u)
        widen("density", real_density * math.sqrt(2 * math.pi))
        # E5's bracket without P̄: |log p*(u)| + 0.4·S + 2.15 + π/2.
        beside_cap = (
            abs(math.log(real_density))
            + radius * (abs(float(real_part)) + pull_shift)
            + log_floor_cap
            + math.pi / 2
        )
        for height in _HEIGHTS:
            reading = complex(float(real_part), height)
            rows = rows_at(distance, height)
            average, moduli = _averaged_log_ratio(spread, reading)
            for name, row in zip(ROWS, rows, strict=True):
                widen(name, moduli[name] / row)
            widen("average", abs(average) / sum(rows))
            denominator, numerator = _integrands(spread, reading, average)
            displayed = growth * real_density * (sum(rows) + beside_cap)
            widen("denominator", abs(denominator) / float(bound.denominator))
            widen("pointwise", abs(numerator) / displayed)
            widen("numerator", abs(numerator) / float(bound.numerator))
            pointwise_numerator = max(pointwise_numerator, displayed)
            numerator_size = max(numerator_size, abs(numerator))
    return RectangleReport(
        ratios=largest,
        pointwise_numerator=pointwise_numerator,
        numerator_size=numerator_size,
    )


def disc_ratios(spread_index: int, angles: int = 9) -> tuple[float, float]:
    """E4 and E5 on the two end discs, in floats.

    Each disc is sampled at its centre and on the upper halves of the circles of
    radius 0.2 and 0.4. The lower halves hold the conjugate values.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        angles: how many points to take on each half circle.

    Returns:
        The largest `|f_D|/M_edge(D)` and the largest `|f_N|/M_edge(N)` found.
    """
    spread = float(cell.SPREADS[spread_index])
    bound = sizes(spread_index)
    radius = float(observation_grid.RADIUS)
    reach = predictive.observation_reach(spread)
    offsets = [0j] + [
        fraction * radius * np.exp(1j * angle)
        for fraction in (0.5, 1.0)
        for angle in np.linspace(0.0, math.pi, angles)
    ]
    largest_denominator = 0.0
    largest_numerator = 0.0
    for centre in (threshold.RIDGE_MEAN - reach, threshold.RIDGE_MEAN + reach):
        for offset in offsets:
            reading = complex(centre + offset)
            average, _ = _averaged_log_ratio(spread, reading)
            denominator, numerator = _integrands(spread, reading, average)
            largest_denominator = max(
                largest_denominator, abs(denominator) / float(bound.denominator_edge)
            )
            largest_numerator = max(
                largest_numerator, abs(numerator) / float(bound.numerator_edge)
            )
    return largest_denominator, largest_numerator


def trapezoid_bound(
    spread_index: int, edge_size: mpmath.mpf, rectangle_size: mpmath.mpf
) -> observation_grid.ErrorFormula:
    """Part F: Part B's error formula at the order `m` that makes it smallest.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        edge_size: `M_edge` of the integrand.
        rectangle_size: `M_Ω` of the integrand.

    Returns:
        The formula's two halves at the best `m` up to `LARGEST_ORDER`.
    """
    return min(
        (
            observation_grid.error_formula(
                spread_index, order, edge_size, rectangle_size
            )
            for order in range(1, LARGEST_ORDER + 1)
        ),
        key=lambda formula: formula.total,
    )


def denominator_trapezoid_error(spread_index: int) -> mpmath.mpf:
    """Part F: the engine's actual trapezoid error on `f_D = p*`, at sixty digits.

    The integral over the box is taken over states first, where the reading
    integrates to a difference of two Gaussian tails.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        `T_h(p*) − ∫_a^b p*`.
    """
    spread = lattice_sums.precise_spread(spread_index)
    reach = lattice_sums.observation_reach(spread)
    lower = lattice_sums.RIDGE_MEAN - reach  # a
    upper = lattice_sums.RIDGE_MEAN + reach  # b
    values = [
        lattice_sums.predictive_density(spread, node)
        for node in lattice_sums.observation_nodes(spread)
    ]
    trapezoid = lattice_sums.observation_step(spread) * (
        MP.fsum(values) - (values[0] + values[-1]) / 2
    )

    def inside_box(width: mpmath.mpf) -> mpmath.mpf:
        state = lattice_sums.RIDGE_MEAN + spread * width
        deviation = MP.sqrt(lattice_sums.noise(state))
        return lattice_sums.standard_normal(width) * (
            lattice_sums.upper_tail((lower - state) / deviation)
            - lattice_sums.upper_tail((upper - state) / deviation)
        )

    return trapezoid - MP.quad(inside_box, _STATE_CUTS)


def numerator_trapezoid_error(spread_index: int) -> float:
    """Part F: the trapezoid error on `f_N = p*·KL`, as far as floats can measure it.

    The integral is eight-point Gauss–Legendre on each of the 400 intervals. Both
    numbers carry float roundoff of about `1e−15`, which is above the actual error at
    most spreads, so this bounds the error from above and does not resolve it.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        `T_h(f_N) − ∫_a^b f_N`, in floats.
    """
    spread = float(cell.SPREADS[spread_index])
    nodes = [
        float(node)
        for node in lattice_sums.observation_nodes(
            lattice_sums.precise_spread(spread_index)
        )
    ]

    def integrand(reading: float) -> float:
        density = predictive.density(spread, reading).real
        return density * predictive.divergence(spread, reading)

    values = [integrand(node) for node in nodes]
    step = nodes[1] - nodes[0]
    trapezoid = step * (math.fsum(values) - (values[0] + values[-1]) / 2)
    abscissae, weights = np.polynomial.legendre.leggauss(8)
    integral = math.fsum(
        step / 2 * weight * integrand(left + step / 2 * (1 + abscissa))
        for left in nodes[:-1]
        for abscissa, weight in zip(abscissae, weights, strict=True)
    )
    return trapezoid - integral


def _rounded_up(value: mpmath.mpf, figures: int) -> str:
    """A positive number to so many significant figures, the last one rounded up."""
    exponent = int(MP.floor(MP.log10(value)))
    scale = MP.mpf(10) ** (exponent - figures + 1)
    return f"{float(MP.ceil(value / scale) * scale):#.{figures}g}"


def main() -> None:
    """Check pages 44 to 49 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    last_index = len(cell.SPREADS) - 1
    indices = range(len(cell.SPREADS))

    print("=== E1: the state off the real axis ===")
    assert state_parts_residuals() == (0, 0, 0, 0, 0)
    print("  Re x, Im x, Re(y - x), Im(y - x), and Re R(x) - A = kappa (Re x)^2")
    spread = sympy.Symbol("sigma", positive=True)
    assert sympy.simplify(sympy.diff(gain(spread), spread)).is_positive
    largest_gain = gain(cell.LARGEST_SPREAD)
    floor = noise_floor(PAGE_GAIN_CAP, observation_grid.RADIUS)
    print(
        f"  K rises with sigma to {largest_gain} = {float(largest_gain):.6f} <="
        f" {float(PAGE_GAIN_CAP)}, so A >= {float(floor):.6f} >="
        f" {float(PAGE_NOISE_FLOOR)}"
    )
    assert largest_gain == sympy.Rational(49, 249) <= PAGE_GAIN_CAP
    assert floor >= sympy.Rational(99938, 100000) >= PAGE_NOISE_FLOOR

    print("\n=== E2: P-bar, the bound on |P| ===")
    assert averaged_square_residuals() == (0, 0, 0)
    print("  E|x - mu*|^2, E|y - x|^2 and E|x|^2 are the table's brackets")
    growth = min(log_ratio_cap_growth(index) for index in indices)
    print(f"  P-bar's smallest step along t or |eta| on the mesh: {growth:.3g}")
    assert growth >= 0.0

    print("\n=== E3: p-hat, the bound on p* far from the prior mean ===")
    assert likelihood_peak_residuals() == (0, 0, 0, 0)
    print("  the slope in R is (d^2 - R)/2R^2, and the first two cases meet")
    cap_ratio = shell_cap_ratio()
    print(f"  largest likelihood over n_j on the grid: {cap_ratio:.12f}")
    assert 1.0 - _ROUNDOFF < cap_ratio <= 1.0 + _ROUNDOFF
    # No shell is a unit from a reading at mu*, so each takes the crude cap there.
    assert MP.almosteq(density_cap(last_index, MP.mpf(0)), _PEAK)
    print("  the 160 shell masses and the tail sum to one, so p-hat(0) = (2 pi)^-1/2")
    along_axis = [density_cap_checks(index) for index in indices]
    density_ratio = max(ratio for ratio, _ in along_axis)
    rise = max(rise for _, rise in along_axis)
    print(
        f"  largest p*/p-hat on the real axis {density_ratio:.4f}, and p-hat's"
        f" largest rise is {rise:.1g}"
    )
    assert 0.995 < density_ratio < 0.996
    assert density_ratio == along_axis[0][0]
    assert rise <= 0.0

    print("\n=== E4 and E5: the four sizes ===")
    assert entropy_term_residuals() == (0, 0)
    print("  q|log q| has slope -log q - 1 and is 1/e at q = 1/e")
    every = [sizes(index) for index in indices]
    print(
        f"  M_Omega(D) <= {_rounded_up(every[0].denominator, 5)} <="
        f" {float(PAGE_DENOMINATOR_SIZE)}"
    )
    assert _rounded_up(every[0].denominator, 5) == "0.43217"
    assert every[0].denominator <= lattice_sums.to_precise(PAGE_DENOMINATOR_SIZE)
    largest_edge = max(size.edge_density for size in every)
    worked = every[last_index]
    assert largest_edge == worked.edge_density
    assert largest_edge <= lattice_sums.to_precise(PAGE_EDGE_DENSITY_CAP) < 1 / MP.e
    print("  p-hat_e is largest at the last spread and under 2.5e-10 there")
    radius = lattice_sums.to_precise(observation_grid.RADIUS)
    largest_spread = lattice_sums.precise_spread(last_index)
    rows = log_ratio_cap_rows(
        largest_spread, lattice_sums.observation_reach(largest_spread) + radius, radius
    )
    example = {
        "rows of P-bar": ", ".join(_rounded_up(row, 5) for row in rows),
        "P-bar": _rounded_up(worked.log_ratio_cap, 5),
        "S_max": _rounded_up(worked.pull_cap, 5),
        "bracket": _rounded_up(worked.bracket, 4),
        "M_Omega(N)": _rounded_up(worked.numerator, 4),
        "p-hat_e": _rounded_up(worked.edge_density, 4),
        "M_edge(N)": _rounded_up(worked.numerator_edge, 4),
        "M_edge(D)": _rounded_up(worked.denominator_edge, 4),
    }
    print("  worked example, sigma = 0.7, each figure rounded up:")
    for name, figure in example.items():
        print(f"    {name:<14} {figure}")
    assert example == {
        "rows of P-bar": "1.0286, 0.50000, 8.8331, 1.5577, 69.068",
        "P-bar": "80.988",
        "S_max": "19.346",
        "bracket": "92.45",
        "M_Omega(N)": "40.36",
        "p-hat_e": "2.403e-10",
        "M_edge(N)": "2.983e-08",
        "M_edge(D)": "2.603e-10",
    }

    print("\n=== Part E on a grid over the rectangle and the end discs ===")
    worst: dict[str, float] = {}
    pointwise = []
    largest_numerator = 0.0
    for index in indices:
        report = rectangle_checks(index)
        pointwise.append(report.pointwise_numerator)
        largest_numerator = max(largest_numerator, report.numerator_size)
        for name, ratio in report.ratios.items():
            worst[name] = max(worst.get(name, 0.0), ratio)
    for name, ratio in worst.items():
        print(f"  {name:<12} largest ratio to its bound {ratio:.6f}")
        assert ratio <= 1.0 + _ROUNDOFF, (name, ratio)
    assert min(worst[name] for name in ROWS[:3]) > 1.0 - _ROUNDOFF
    assert worst["log_noise"] < 0.5
    assert worst["likelihood"] < 0.96
    assert worst["average"] < 0.93
    assert 0.67 < worst["denominator"] < 0.68
    assert 0.22 < worst["pointwise"] < 0.23
    discs = [disc_ratios(index) for index in indices]
    print(
        "  on the end discs, |f_D|/M_edge(D) <="
        f" {max(pair[0] for pair in discs):.4f} and |f_N|/M_edge(N) <="
        f" {max(pair[1] for pair in discs):.4f}"
    )
    assert max(max(pair) for pair in discs) <= 1.0
    assert 0.85 < discs[0][0] < 0.86
    assert 0.26 < discs[last_index][0] < 0.27
    print(
        f"  factor given away: M_Omega(N) is {_rounded_up(every[0].numerator, 4)} to"
        f" {_rounded_up(worked.numerator, 4)}, the bound taken pointwise peaks at"
        f" {pointwise[0]:.2f} to {pointwise[last_index]:.2f}, and |f_N| itself is"
        f" at most {largest_numerator:.2g}"
    )
    assert _rounded_up(every[0].numerator, 4) == "43.69"
    numerators = [size.numerator for size in every]
    assert numerators == sorted(numerators, reverse=True)
    assert (f"{pointwise[0]:.2f}", f"{pointwise[last_index]:.2f}") == ("3.06", "2.82")
    assert 2.8 < min(pointwise) <= max(pointwise) < 3.1
    assert largest_numerator < 1.2e-3

    print("\n=== Part F: the numbers ===")
    print("  sigma   p-hat_e   M_O(N)  M_edge(N)  m    eps_N     eps_D")
    numerator_bounds = []
    denominator_bounds = []
    table = {}
    for index in indices:
        size = every[index]
        numerator = trapezoid_bound(index, size.numerator_edge, size.numerator)
        denominator = trapezoid_bound(index, size.denominator_edge, size.denominator)
        numerator_bounds.append(numerator)
        denominator_bounds.append(denominator)
        row = (
            _rounded_up(size.edge_density, 2),
            _rounded_up(size.numerator, 4),
            _rounded_up(size.numerator_edge, 2),
            str(numerator.order),
            _rounded_up(numerator.total, 2),
            _rounded_up(denominator.total, 2),
        )
        print(f"  {float(cell.SPREADS[index]):.4f}  " + "   ".join(row))
        table[index] = row
        assert numerator.order == denominator.order < LARGEST_ORDER
    assert {index: table[index] for index in RESULT_TABLE} == RESULT_TABLE
    orders = [formula.order for formula in numerator_bounds]
    assert orders == [19] * 13 + [18, 17]
    totals = [formula.total for formula in numerator_bounds]
    assert totals == sorted(totals)
    totals = [formula.total for formula in denominator_bounds]
    assert totals == sorted(totals)
    worst_numerator = numerator_bounds[last_index]
    halves = (
        _rounded_up(worst_numerator.boundary, 3),
        _rounded_up(worst_numerator.remainder, 3),
    )
    print(f"  at sigma = 0.7: end-point terms {halves[0]}, remainder {halves[1]}")
    assert halves == ("6.29e-11", "1.47e-11")
    shares = [float(formula.remainder / formula.total) for formula in numerator_bounds]
    print(
        "  the remainder's share of eps_N, the only place M_Omega(N) enters:"
        f" {shares[0]:.4f} at the smallest spread, {shares[12]:.2f} at 0.3455,"
        f" {shares[13]:.2f} at 0.4918, {shares[last_index]:.2f} at 0.7"
    )
    assert min(shares[:13]) > 0.94
    assert 0.54 < shares[13] < 0.56
    assert 0.18 < shares[last_index] < 0.2
    room = float(cell.GAP_BAR) / float(worst_numerator.total)
    print(f"  the bar T/k_min is {room:.3g} times eps_N at its largest")
    assert 7.6e5 < room < 7.7e5
    for index in (0, last_index):
        measured = numerator_trapezoid_error(index)
        print(
            f"  float T_h(f_N) - integral at sigma ="
            f" {float(cell.SPREADS[index]):.4f}: {measured:.1e}"
        )
        assert abs(measured) < 1e-14 < numerator_bounds[index].total


if __name__ == "__main__":
    main()
