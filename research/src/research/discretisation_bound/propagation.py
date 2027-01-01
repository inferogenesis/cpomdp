"""Pages 50 to 70 of the derivation: steps 2 and 3, from the engine's sums to its value.

Step 1 bounded every sum the engine forms. Step 2 carries those bounds through the two
formulas the engine uses. Part A takes the divergence at one reading, and Lemma 4 in it
bounds what moving a Gaussian slightly does to the plug-in side. Part B takes the
weighted average over readings, through a division. Part C takes the readings outside
the box. Part D writes the total as a formula and step 3 declares an allowance for
float roundoff. Run::

    uv run --no-sync python -m research.discretisation_bound.propagation

What is checked, in the notes' order:

1. **Part A.** The one-reading divergence, the split and the first two pieces, exactly.
   The closed form of `Γ`, exactly. Lemma 4's proof as identities and as a chain of
   the page's own figures, then the lemma itself on a float grid. The move of the
   engine's Gaussian, exactly and as a chain. `ē_q` at every spread.
2. **Part B.** The weighted reading, its third piece and the division, exactly. The
   page's figures as a chain. `η_N` and `η_D` at every spread. The ceiling on `KL` as
   identities, then on a float grid, and `Ē`.
3. **Part C.** The split of the exact gap, exactly. The second-moment term against the
   mass term at every spread.
4. **Step 3.** `γ_1601`.

No function here evaluates `δ_box`, `δ_out`, `δ_lat` or `δ_ref`. Part D asks for the
formula to be on record before the number is produced, and the number is the owner's
to run. The notes' figures for `δ_box` and `δ_out`, and the shares they quote of each,
are therefore not checked here.

The exact identities are proved. The chains are exact arithmetic on the page's
figures. The spread-by-spread figures are sums at sixty digits, accurate and not
certified. The grids are float quadrature, which corroborates and does not prove.
"""

import math

import mpmath
import numpy as np
import sympy

from research.discretisation_bound import (
    cell,
    integrand_sizes,
    lattice_sums,
    outside_readings,
    posterior_tails,
    predictive,
    prior_tails,
    symbolic,
)
from research.discretisation_bound.lattice_sums import MP
from research.explorations import threshold

__all__ = [
    "JOINT_ERROR",
    "MOVE_WINDOW",
    "RESULT_TABLE",
    "ceiling_margin",
    "ceiling_residuals",
    "divergence_ceiling",
    "engine_gaussian_chain",
    "engine_gaussian_residuals",
    "gap_ceiling",
    "lemma_four_chain",
    "lemma_four_margin",
    "lemma_four_residuals",
    "main",
    "one_reading_residuals",
    "outside_ceiling_ratio",
    "outside_dominance",
    "plug_in_error_bound",
    "plug_in_side_residual",
    "reading_average_chain",
    "reading_average_residuals",
    "reading_sum_bounds",
    "roundoff_factor",
]

JOINT_ERROR = sympy.Rational(16, 10**34)
"""`|δ_J| ≤ 1.6e−33`, step 1.6's bound on the grid error of `p_h`, at every spread."""

MOVE_WINDOW = sympy.Rational(1, 100)
"""Lemma 4's `0.01`, the most `|Δm|` and `|ε_v|` may be."""

RESULT_TABLE = {
    0: ("2.1e-27", "2.6e-13", "2.5e-15"),
    8: ("3.1e-27", "2.7e-13", "2.7e-15"),
    11: ("1.5e-23", "4.4e-13", "4.4e-15"),
    12: ("2.1e-21", "8.1e-13", "8.1e-15"),
    13: ("6.2e-19", "4.0e-12", "3.8e-14"),
    14: ("2.4e-16", "7.8e-11", "7.1e-13"),
}
"""By spread index, `ē_q`, `η_N` and `η_D` as the write-up's RESULT gives them."""

_LARGEST = cell.LARGEST_SPREAD
_LAST_INDEX = len(cell.SPREADS) - 1
_SMALLEST_PREDICTIVE_SPREAD = sympy.sqrt(cell.PLUG_IN_NOISE)  # s_p ≥ √2 at every σ


def _page(figure: str) -> sympy.Rational:
    """A figure as the page writes it, exactly."""
    return sympy.Rational(figure)


def _standard_average(expression: sympy.Expr, variable: sympy.Symbol) -> sympy.Expr:
    """The average of a polynomial of degree two in a standard normal variable."""
    polynomial = sympy.Poly(sympy.expand(expression), variable)
    assert polynomial.degree() <= 2
    return polynomial.coeff_monomial(1) + polynomial.coeff_monomial(variable**2)


def one_reading_residuals() -> tuple[sympy.Expr, ...]:
    """A1, A3 and A4: the divergence at one reading and its split.

    Returns:
        Four residuals, each zero. `KL_grid = C/m_Q − log m_Q + log p_h` against row 5
        with `m_J = p_h/m_π`. `KL_grid − KL` against `e_q + log p_h − log p*`.
        `C/m_Q − P_g` against `(ε_C − ε_Q·P_g)/(1 + ε_Q)`. And `−log(1 − a)` against
        `log(1 + a/(1 − a))`, the negative case of the log inequality.
    """
    cross, mass, prior_mass, joint, exact_density = sympy.symbols(
        "C m_Q m_pi p_h p_star", positive=True
    )
    engine_side, exact_side, mass_error, cross_error = sympy.symbols(
        "P_g P epsilon_Q epsilon_C", real=True
    )
    size = sympy.Symbol("a", positive=True)
    grid_divergence = cross / mass - sympy.log(mass) + sympy.log(joint)
    row_five = (
        (cross + mass * sympy.log(prior_mass)) / mass
        - sympy.log(mass)
        + sympy.log(joint / prior_mass)
    )
    plug_in_error = (
        (cross / mass - engine_side) - sympy.log(mass) + (engine_side - exact_side)
    )  # e_q
    return (
        sympy.simplify(sympy.expand_log(row_five - grid_divergence)),
        sympy.simplify(
            grid_divergence
            - (exact_side + sympy.log(exact_density))
            - (plug_in_error + sympy.log(joint) - sympy.log(exact_density))
        ),
        sympy.simplify(
            (engine_side + cross_error) / (1 + mass_error)
            - engine_side
            - (cross_error - mass_error * engine_side) / (1 + mass_error)
        ),
        sympy.simplify(
            sympy.exp(-sympy.log(1 - size)) - (1 + size / (1 - size)),
        ),
    )


def plug_in_side_residual() -> sympy.Expr:
    """A5: the closed terms of `Γ(m, v)`.

    Returns:
        Zero. The average over `τ` of `log N(x; m, v) − log π(x)`, plus the
        likelihood's `½ log 2π`, less the page's
        `½ log(σ²/v) − ½ + ((m − μ*)² + v)/2σ² + ½ log 2π`. What is left of `Γ` is `Ḡ`.
    """
    mean = sympy.Symbol("m", real=True)
    variance, spread = sympy.symbols("v sigma", positive=True)
    deviate = sympy.Symbol("tau", real=True)
    state = mean + sympy.sqrt(variance) * deviate
    log_gaussian = -sympy.log(2 * sympy.pi * variance) / 2 - deviate**2 / 2
    minus_log_prior = sympy.log(2 * sympy.pi * spread**2) / 2 + (
        state - cell.RIDGE_MEAN
    ) ** 2 / (2 * spread**2)
    averaged = _standard_average(log_gaussian + minus_log_prior, deviate)
    page = (
        sympy.log(spread**2 / variance) / 2
        - sympy.Rational(1, 2)
        + ((mean - cell.RIDGE_MEAN) ** 2 + variance) / (2 * spread**2)
    )
    return sympy.simplify(sympy.expand_log(averaged - page, force=True))


def lemma_four_residuals() -> tuple[sympy.Expr, ...]:
    """Lemma 4's proof: the identities it leans on.

    Returns:
        Seven residuals, each zero. The difference of the two squared offsets against
        `Δm·(2(m_y − μ*) + Δm)`. `v*/2σ²` against `1/s_p²`. The slope of `G45` against
        the page's. `1 + 0.1x² − 2√0.1·x` against `(1 − √0.1·x)²`. `√(1 + ε) − 1`
        against `ε/(√(1 + ε) + 1)`. `E|τ|` against `√(2/π)`. And `E|τ|³` against
        `2√(2/π)`.
    """
    move, offset, state, reading = sympy.symbols("Delta_m c x y", real=True)
    spread = sympy.Symbol("sigma", positive=True)
    relative = sympy.Symbol("epsilon", positive=True)
    deviate = sympy.Symbol("tau", positive=True)
    noise = cell.observation_noise(state)  # R
    noise_slope = sympy.diff(noise, state)  # R'
    two_pieces = sympy.log(noise) / 2 + (reading - state) ** 2 / (2 * noise)  # G45
    density = sympy.exp(-(deviate**2) / 2) / sympy.sqrt(2 * sympy.pi)
    first_moment = 2 * sympy.integrate(deviate * density, (deviate, 0, sympy.oo))
    third_moment = 2 * sympy.integrate(deviate**3 * density, (deviate, 0, sympy.oo))
    root = sympy.sqrt(cell.CURVATURE)  # √0.1
    predictive_variance = spread**2 + cell.PLUG_IN_NOISE  # s_p²
    return (
        sympy.expand((offset + move) ** 2 - offset**2 - move * (2 * offset + move)),
        sympy.simplify(
            (2 * spread**2 / predictive_variance) / (2 * spread**2)
            - 1 / predictive_variance
        ),
        sympy.simplify(
            sympy.diff(two_pieces, state)
            - (
                noise_slope / (2 * noise)
                - (reading - state) / noise
                - (reading - state) ** 2 * noise_slope / (2 * noise**2)
            )
        ),
        sympy.expand(noise - 2 * root * state - (1 - root * state) ** 2),
        sympy.simplify(
            sympy.sqrt(1 + relative) - 1 - relative / (sympy.sqrt(1 + relative) + 1)
        ),
        sympy.simplify(first_moment - sympy.sqrt(2 / sympy.pi)),
        sympy.simplify(third_moment - 2 * sympy.sqrt(2 / sympy.pi)),
    )


def lemma_four_chain() -> dict[str, tuple[sympy.Expr, sympy.Rational]]:
    """Lemma 4's arithmetic, each link from the page's figure for the link before.

    Returns:
        By name, what the proof computes and the figure the page gives for it. The
        first is at most the second wherever the proof holds.
    """
    half_step = _page("0.159")
    root_variance = _page("0.63")
    reach, reach_slope = _page("12.74"), _page("0.64")
    constant, linear, quadratic = _page("38.71"), _page("3.24"), _page("0.066")
    first_moment, third_moment = _page("0.8"), _page("1.6")
    largest_variance = (
        2 * _LARGEST**2 / cell.predictive_spread(_LARGEST) ** 2
    )  # v* at σ = 0.7, its largest
    return {
        "half the log of 1 + eps_v": (
            sympy.Rational(1, 2) / (1 - MOVE_WINDOW),
            _page("0.506"),
        ),
        "9/s_p": (9 / _SMALLEST_PREDICTIVE_SPREAD, _page("6.37")),
        "1/s_p^2": (1 / _SMALLEST_PREDICTIVE_SPREAD**2, _page("0.5")),
        "half of sqrt(0.1)": (sympy.sqrt(cell.CURVATURE) / 2, half_step),
        "sqrt(v*)": (sympy.sqrt(largest_variance), root_variance),
        "18/s_p": (18 / _SMALLEST_PREDICTIVE_SPREAD, _page("12.73")),
        "W's constant": (_page("12.73") + MOVE_WINDOW, reach),
        "W's slope": (root_variance * sympy.sqrt(1 + MOVE_WINDOW), reach_slope),
        "bracket, constant": (half_step + reach + half_step * reach**2, constant),
        "bracket, |tau|": (reach_slope + 2 * half_step * reach * reach_slope, linear),
        "bracket, tau^2": (half_step * reach_slope**2, quadratic),
        "E|tau|": (sympy.sqrt(2 / sympy.pi), first_moment),
        "E|tau|^3": (2 * sympy.sqrt(2 / sympy.pi), third_moment),
        "G-bar, |Delta_m|": (
            constant + linear * first_moment + quadratic,
            _page("41.4"),
        ),
        "G-bar, |eps_v|": (
            root_variance
            * (constant * first_moment + linear + quadratic * third_moment),
            _page("21.7"),
        ),
        "lemma, |Delta_m|": (_page("6.37") + _page("41.4"), _page("47.8")),
        "lemma, |eps_v|": (
            _page("0.506") + _page("0.5") + _page("21.7"),
            _page("22.8"),
        ),
    }


def _plug_in_side(spread: float, reading: float, mean: float, variance: float) -> float:
    """`Γ(m, v)` in floats: the average of `g` under `N(m, v)`."""
    states = mean + math.sqrt(variance) * predictive.STANDARD_NODES
    pieces = predictive.log_ratio_pieces(states, reading, mean, variance, spread)
    return float(
        np.sum(predictive.STANDARD_DENSITY * sum(pieces.values())).real
        * predictive.STANDARD_STEP
    )


def lemma_four_margin(spread_index: int) -> float:
    """Lemma 4 on a float grid: the move of `Γ` over the lemma's bound.

    The readings are the two ends of the box and its centre. The moves are every
    pairing of `Δm` and `ε_v` from `0`, `±0.001` and `±0.01`, but for both zero.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The largest `|Γ(m, v) − Γ(m_y, v*)|` over
        `|Δm|·(47.8 + |Δm|/2σ²) + 22.8·|ε_v|`. Under one where the lemma holds.
    """
    spread = float(cell.SPREADS[spread_index])
    reach = predictive.observation_reach(spread)
    moves = (0.0, 0.001, -0.001, 0.01, -0.01)
    largest = 0.0
    for reading in (threshold.RIDGE_MEAN + side * reach for side in (-1.0, 0.0, 1.0)):
        mean, variance = predictive.plug_in_moments(spread, reading)
        exact = _plug_in_side(spread, reading, mean, variance)
        for mean_move in moves:
            for relative in moves:
                if mean_move == 0.0 and relative == 0.0:
                    continue
                moved = _plug_in_side(
                    spread, reading, mean + mean_move, variance * (1 + relative)
                )
                bound = abs(mean_move) * (
                    47.8 + abs(mean_move) / (2 * spread**2)
                ) + 22.8 * abs(relative)
                largest = max(largest, abs(moved - exact) / bound)
    return largest


def engine_gaussian_residuals() -> tuple[sympy.Expr, ...]:
    """A6: the engine's Gaussian against the exact one, as identities.

    Returns:
        Four residuals, each zero. `(ŝ² + R̂)/(σ² + 2)` against
        `1 + K*ε_s + (1 − K*)ε_R`. `v_q/v*` and `K/K*` against the page's ratios. And
        `m_q − m_y` against `(1 − K)(μ̂ − μ*) + (K − K*)(y − μ*)`.
    """
    spread = sympy.Symbol("sigma", positive=True)
    variance_error, noise_error = sympy.symbols("epsilon_s epsilon_R", real=True)
    grid_mean, reading = sympy.symbols("mu_hat y", real=True)
    grid_variance = spread**2 * (1 + variance_error)  # ŝ²
    grid_noise = cell.PLUG_IN_NOISE * (1 + noise_error)  # R̂
    predictive_variance = spread**2 + cell.PLUG_IN_NOISE  # s_p²
    exact_gain = spread**2 / predictive_variance  # K*
    engine_gain = grid_variance / (grid_variance + grid_noise)  # K
    weighted = 1 + exact_gain * variance_error + (1 - exact_gain) * noise_error
    exact_variance = cell.PLUG_IN_NOISE * spread**2 / predictive_variance  # v*
    engine_mean = grid_mean + engine_gain * (reading - grid_mean)  # m_q
    exact_mean = cell.RIDGE_MEAN + exact_gain * (reading - cell.RIDGE_MEAN)  # m_y
    return (
        sympy.simplify((grid_variance + grid_noise) / predictive_variance - weighted),
        sympy.simplify(
            (1 - engine_gain) * grid_variance / exact_variance
            - (1 + variance_error) * (1 + noise_error) / weighted
        ),
        sympy.simplify(engine_gain / exact_gain - (1 + variance_error) / weighted),
        sympy.simplify(
            engine_mean
            - exact_mean
            - (
                (1 - engine_gain) * (grid_mean - cell.RIDGE_MEAN)
                + (engine_gain - exact_gain) * (reading - cell.RIDGE_MEAN)
            )
        ),
    )


def engine_gaussian_chain() -> dict[str, tuple[sympy.Expr, sympy.Rational]]:
    """A2 and A6: step 1.6's pins, and the arithmetic from them to `2e−27`.

    Returns:
        By name, what is computed and the page's figure for it. The three pins are the
        largest over the fifteen spreads.
    """
    pins = [prior_tails.pin_bounds(spread) for spread in cell.SPREADS]
    relative = _page("3e-30")  # ε
    gain_move, mean_move, variance_move = (
        _page("1e-29"),
        _page("2.9e-29"),
        _page("1.2e-29"),
    )
    gain_reach = (
        9 * _LARGEST**2 / cell.predictive_spread(_LARGEST)
    )  # K*·9s_p at σ = 0.7, its largest
    return {
        "|mu_hat - mu*|": (max(pin["mean"] for pin in pins), _page("6e-32")),
        "|s_hat^2/sigma^2 - 1|": (max(pin["variance"] for pin in pins), relative),
        "|R_hat - R_bar|": (max(pin["noise"] for pin in pins), _page("4e-32")),
        "|eps_R|": (_page("4e-32") / cell.PLUG_IN_NOISE, _page("2e-32")),
        "|eps_v|": (
            (3 * relative + relative**2) / (1 - relative),
            variance_move,
        ),
        "|K/K* - 1|": (2 * relative / (1 - relative), gain_move),
        "K*.9s_p": (gain_reach, _page("2.8")),
        "|m_q - m_y|": (_page("6e-32") + gain_move * _page("2.8"), mean_move),
        "|P_g - P|": (
            mean_move * _page("47.8") + _page("22.8") * variance_move,
            _page("2e-27"),
        ),
        "|Delta_m|^2/2sigma^2": (
            mean_move**2 / (2 * cell.SPREADS[0] ** 2),
            _page("1e-52"),
        ),
        "e_q-bar at 0.7": (
            (_page("1.6e-16") + 186 * _page("4.5e-19")) / (1 - _page("4.5e-19"))
            + _page("2e-27"),
            _page("2.5e-16"),
        ),
    }


def plug_in_error_bound(spread: sympy.Expr) -> mpmath.mpf:
    """A7: `ē_q = (ε̄_C + 186·ε̄_Q)/(1 − ε̄_Q) + 2e−27`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The bound on `|e_q(y)|` at every reading in the box, from step 1.6's tail
        bounds on the two posterior-side sums.
    """
    tails = posterior_tails.tail_bounds(spread)
    mass_error = lattice_sums.to_precise(tails["plug_in_mass"])  # ε̄_Q
    cross_error = lattice_sums.to_precise(tails["cross"])  # ε̄_C
    return (cross_error + 186 * mass_error) / (1 - mass_error) + MP.mpf("2e-27")


def reading_average_residuals() -> tuple[sympy.Expr, ...]:
    """B1, B2's third piece, B4 and C1, as identities.

    Returns:
        Four residuals, each zero. `p_h·KL_grid − p*·KL` against its three pieces.
        `p_h log p_h − p* log p*` against `δ_J·log p* + p_h·log(1 + ε_h)`.
        `value − E_box` against `[(N_g − N_box) − E_box(D_g − D_box)]/D_g`. And
        `E − E_box` against `N_out − E_box·P_out`.
    """
    exact_density, relative = sympy.symbols("p_star one_plus_epsilon_h", positive=True)
    exact_side, plug_in_error = sympy.symbols("P e_q", real=True)
    numerator, denominator, box_numerator, box_denominator = sympy.symbols(
        "N_g D_g N_box D_box", positive=True
    )
    outside, outside_mass = sympy.symbols("N_out P_out", positive=True)
    joint = exact_density * relative  # p_h = p*(1 + ε_h)
    joint_error = joint - exact_density  # δ_J
    log_pieces = joint * sympy.log(joint) - exact_density * sympy.log(exact_density)
    box_average = box_numerator / box_denominator  # E_box
    return (
        sympy.expand(
            joint * (exact_side + plug_in_error + sympy.log(joint))
            - exact_density * (exact_side + sympy.log(exact_density))
            - (joint_error * exact_side + joint * plug_in_error + log_pieces)
        ),
        sympy.simplify(
            sympy.expand_log(
                log_pieces
                - (joint_error * sympy.log(exact_density) + joint * sympy.log(relative))
            )
        ),
        sympy.simplify(
            numerator / denominator
            - box_average
            - (
                (numerator - box_numerator)
                - box_average * (denominator - box_denominator)
            )
            / denominator
        ),
        sympy.simplify(
            (box_numerator + outside)
            - box_numerator / (1 - outside_mass)
            - (outside - box_numerator / (1 - outside_mass) * outside_mass)
        ),
    )


def divergence_ceiling(spread: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """B5: `a_0` and `a_2` of the ceiling `KL(y) ≤ a_0 + a_2·t²`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `a_0 = ½ log(πs_p²) + ½ + 1/s_p² + 0.55v*` and
        `a_2 = (σ² + 4)/2s_p⁴ + 0.1K*²`, exact.
    """
    predictive_variance = cell.predictive_spread(spread) ** 2  # s_p²
    exact_gain = spread**2 / predictive_variance  # K*
    exact_variance = cell.PLUG_IN_NOISE * exact_gain  # v*
    return (
        sympy.log(sympy.pi * predictive_variance) / 2
        + sympy.Rational(1, 2)
        + 1 / predictive_variance
        + sympy.Rational(55, 100) * exact_variance,
        (spread**2 + 4) / (2 * predictive_variance**2) + cell.CURVATURE * exact_gain**2,
    )


def gap_ceiling(spread: sympy.Expr) -> sympy.Expr:
    """B5: `Ē = a_0 + a_2·(2 + 1.1σ²)`, the ceiling on the exact gap `E`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `Ē`, exact.
    """
    constant, quadratic = divergence_ceiling(spread)
    return constant + quadratic * (2 + sympy.Rational(11, 10) * spread**2)


def ceiling_residuals() -> tuple[sympy.Expr, ...]:
    """B5: the table's rows, their sum, the second moment and the slope of `Ē`.

    Returns:
        Seven residuals, each zero. The averages of `(x − μ*)²`, `(y − x)²` and `x²`
        against the table's. `2μ*² + 2K*²t²` less `(μ* + K*t)²` against the square
        `(μ* − K*t)²`. The five rows' sum against `a_0 + a_2·t²`. The reading's second
        moment about `μ*` against `2 + 1.1σ²`. And `dĒ/dw` against the page's.
    """
    spread, distance = sympy.symbols("sigma t", positive=True)
    square = sympy.Symbol("w", positive=True)  # w = σ²
    deviate = sympy.Symbol("tau", real=True)
    predictive_variance = spread**2 + cell.PLUG_IN_NOISE  # s_p²
    exact_gain = spread**2 / predictive_variance  # K*
    exact_variance = cell.PLUG_IN_NOISE * exact_gain  # v*
    offset = exact_gain * distance  # m_y − μ*, for a reading above μ*
    state = cell.RIDGE_MEAN + offset + sympy.sqrt(exact_variance) * deviate
    reading = cell.RIDGE_MEAN + distance
    rows = (
        sympy.log(sympy.pi * predictive_variance) / 2,
        -sympy.Rational(1, 2),
        (exact_gain**2 * distance**2 + exact_variance) / (2 * spread**2),
        1 + cell.CURVATURE * exact_gain**2 * distance**2 + exact_variance / 20,
        ((1 - exact_gain) ** 2 * distance**2 + exact_variance) / 2,
    )
    constant, quadratic = divergence_ceiling(spread)
    prior_state = cell.RIDGE_MEAN + spread * deviate
    second_moment = _standard_average(
        (prior_state - cell.RIDGE_MEAN) ** 2 + cell.observation_noise(prior_state),
        deviate,
    )
    page_slope = (11 * square**3 + 116 * square**2 + 300 * square + 280) / (
        100 * (square + 2) ** 3
    )
    return (
        sympy.simplify(
            _standard_average((state - cell.RIDGE_MEAN) ** 2, deviate)
            - (exact_gain**2 * distance**2 + exact_variance)
        ),
        sympy.simplify(
            _standard_average((reading - state) ** 2, deviate)
            - ((1 - exact_gain) ** 2 * distance**2 + exact_variance)
        ),
        sympy.simplify(
            _standard_average(state**2, deviate)
            - ((cell.RIDGE_MEAN + offset) ** 2 + exact_variance)
        ),
        sympy.expand(
            2 * cell.RIDGE_MEAN**2
            + 2 * offset**2
            - (cell.RIDGE_MEAN + offset) ** 2
            - (cell.RIDGE_MEAN - offset) ** 2
        ),
        sympy.simplify(sum(rows) - (constant + quadratic * distance**2)),
        sympy.simplify(second_moment - (2 + sympy.Rational(11, 10) * spread**2)),
        sympy.simplify(
            sympy.diff(gap_ceiling(sympy.sqrt(square)), square) - page_slope
        ),
    )


def ceiling_margin(spread_index: int, readings: int = 61) -> tuple[float, float]:
    """B5 on a float grid: `0 ≤ KL(y) ≤ a_0 + a_2·t²`, inside the box and past it.

    The readings run to `30s_p` either side of `μ*`. Part C uses the ceiling outside
    the box, which ends at `9s_p`. Much further out the float `p*` underflows.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        readings: how many distances to take.

    Returns:
        The smallest `KL(y)`, and the largest `KL(y)` over its ceiling.
    """
    spread = float(cell.SPREADS[spread_index])
    constant, quadratic = (
        float(value) for value in divergence_ceiling(cell.SPREADS[spread_index])
    )
    reach = 30.0 * float(cell.predictive_spread(cell.SPREADS[spread_index]))
    smallest, largest = math.inf, 0.0
    for distance in np.linspace(0.0, reach, readings):
        for side in (-1.0, 1.0):
            divergence = predictive.divergence(
                spread, threshold.RIDGE_MEAN + side * float(distance)
            )
            smallest = min(smallest, divergence)
            largest = max(largest, divergence / (constant + quadratic * distance**2))
    return smallest, largest


def reading_average_chain() -> dict[str, tuple[sympy.Expr, sympy.Rational]]:
    """B2 to B5 and C5: the page's figures, each link from the one before.

    Returns:
        By name, what is computed and the page's figure for it.
    """
    floor = _page("1.64e-31")
    relative = _page("0.01")  # the cap on |ε_h|
    box_width = _page("28.41")
    outside_mass = _page("7.6e-11")
    return {
        "|eps_h|": (JOINT_ERROR / floor, relative),
        "|log p*|": (sympy.log(1 / floor), _page("71")),
        "(1 + eps_h)/(1 - |eps_h|)": ((1 + relative) / (1 - relative), _page("1.03")),
        "third piece": (_page("71") + _page("1.03"), _page("72.1")),
        "the three pieces": (
            _page("186") + _page("72.1") + _page("2.5e-16"),
            _page("259"),
        ),
        "b - a": (18 * cell.predictive_spread(_LARGEST), box_width),
        "state term of eta_N": (259 * JOINT_ERROR * box_width, _page("1.2e-29")),
        "state term of eta_D": (JOINT_ERROR * box_width, _page("4.6e-32")),
        "state grid's part of eta_N": (
            _page("2.5e-16") * (1 + _page("7.1e-13")) + _page("1.2e-29"),
            _page("2.6e-16"),
        ),
        "|P|": (185 + _page("2e-27"), _page("186")),
        "division factor, less 1": (1 / (1 - _page("7.7e-11")) - 1, _page("1e-10")),
        "E-bar": (gap_ceiling(_LARGEST), _page("3.08")),
        "E_box": (_page("3.08") / (1 - outside_mass), _page("3.1")),
        "162 over 81 s_p^2": (
            162 / (81 * _SMALLEST_PREDICTIVE_SPREAD**2),
            _page("1"),
        ),
    }


def reading_sum_bounds(spread_index: int) -> tuple[mpmath.mpf, mpmath.mpf]:
    """B3: `η_N = ε_N + ē_q·(1 + ε_D) + 1.2e−29` and `η_D = ε_D + 4.6e−32`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        `η_N` and `η_D`, from step 1.8's unrounded `ε_N` and `ε_D`.
    """
    size = integrand_sizes.sizes(spread_index)
    numerator = integrand_sizes.trapezoid_bound(
        spread_index, size.numerator_edge, size.numerator
    ).total  # ε_N
    denominator = integrand_sizes.trapezoid_bound(
        spread_index, size.denominator_edge, size.denominator
    ).total  # ε_D
    plug_in_error = plug_in_error_bound(cell.SPREADS[spread_index])
    return (
        numerator + plug_in_error * (1 + denominator) + MP.mpf("1.2e-29"),
        denominator + MP.mpf("4.6e-32"),
    )


def outside_dominance(spread_index: int) -> mpmath.mpf:
    """C5: the second-moment term `a_2·M̄_2` over the mass term `3.1·P̄_out`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The ratio, which the page says is over 20 at every spread.
    """
    shell_bounds = outside_readings.bounds(spread_index)
    _, quadratic = divergence_ceiling(cell.SPREADS[spread_index])
    return (
        lattice_sums.to_precise(quadratic)
        * shell_bounds.second_moment
        / (MP.mpf("3.1") * shell_bounds.probability)
    )


def outside_ceiling_ratio() -> float:
    """C3 in floats at `σ = 0.7`: `N_out` over `a_0·P_out + a_2·M_2`, by quadrature.

    These are the quantities themselves and not step 1.7's bounds on them, so this is
    the ceiling integrated outside the box and not `δ_out`. Below the largest spread
    the float density reaches zero inside the quadrature's range.

    Returns:
        The ratio, under one where the ceiling holds outside the box.
    """
    spread = float(_LARGEST)
    constant, quadratic = (float(value) for value in divergence_ceiling(_LARGEST))
    moments = outside_readings.moments_over_readings(spread)
    dropped = sum(outside_readings.dropped_divergence(spread))  # N_out
    return dropped / (
        constant * float(moments.probability) + quadratic * float(moments.second_moment)
    )


def roundoff_factor(terms: int) -> sympy.Rational:
    """Step 3: `γ_n = n·u/(1 − n·u)`, with `u = 2^−53`.

    Args:
        terms: `n`, how many floats the sum has.

    Returns:
        The standard error factor, exact.
    """
    unit_roundoff = sympy.Rational(1, 2**53)  # u
    return terms * unit_roundoff / (1 - terms * unit_roundoff)


def _print_chain(chain: dict[str, tuple[sympy.Expr, sympy.Rational]]) -> None:
    for name, (value, figure) in chain.items():
        print(f"  {name:<28} {float(sympy.N(value, 30)):<14.6g} <= {float(figure):g}")
        assert sympy.N(figure - value, 50) >= 0, name


def main() -> None:
    """Check pages 50 to 70 and assert each claim, without evaluating a total."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    indices = range(len(cell.SPREADS))

    print("=== Part A: the plug-in reading ===")
    assert one_reading_residuals() == (0, 0, 0, 0)
    print("  A1, A3 and A4 hold as identities")
    assert plug_in_side_residual() == 0
    print("  A5: the closed terms of Gamma(m, v) are the page's")
    assert lemma_four_residuals() == (0, 0, 0, 0, 0, 0, 0)
    print("  Lemma 4's seven identities hold. Its arithmetic:")
    _print_chain(lemma_four_chain())
    margins = [lemma_four_margin(index) for index in indices]
    print(
        "  Lemma 4 on a float grid, largest move over its bound:"
        f" {max(margins):.4f}, smallest of the fifteen {min(margins):.4f}"
    )
    assert 0.85 < margins[0] == max(margins) < 0.87
    assert margins[_LAST_INDEX] == min(margins) < 0.1
    assert engine_gaussian_residuals() == (0, 0, 0, 0)
    print("  A6's four identities hold. Its arithmetic:")
    _print_chain(engine_gaussian_chain())
    bounds = [plug_in_error_bound(spread) for spread in cell.SPREADS]  # ē_q
    totals = posterior_tails.state_grid_totals(_LARGEST)
    assert totals["plug_in_mass"] <= 4.5e-19
    assert totals["cross"] <= 1.6e-16
    assert all(
        prior_tails.tail_bounds(spread)["joint"] <= JOINT_ERROR
        for spread in cell.SPREADS
    )
    print("  A7: e_q-bar at each spread, and Lemma 4's share of it")
    shares = [float(MP.mpf("2e-27") / bound) for bound in bounds]
    for index in indices:
        print(
            f"    {float(cell.SPREADS[index]):.4f}"
            f"  {integrand_sizes._rounded_up(bounds[index], 3)}"
            f"  {shares[index]:.3f}"
        )
    assert bounds == sorted(bounds)
    assert min(shares[:9]) > 0.5 > max(shares[9:])
    assert 0.64 < shares[8] < 0.65
    assert 0.14 < shares[9] < 0.16
    assert integrand_sizes._rounded_up(bounds[_LAST_INDEX], 3) == "2.36e-16"
    assert bounds[_LAST_INDEX] <= MP.mpf("2.5e-16")

    print("\n=== Part B: the average over readings ===")
    assert reading_average_residuals() == (0, 0, 0, 0)
    print("  B1, the third piece, B4 and C1 hold as identities")
    floors = [posterior_tails.predictive_floor(spread) for spread in cell.SPREADS]
    assert min(floors, key=symbolic.to_float) == floors[_LAST_INDEX]
    assert sympy.N(floors[_LAST_INDEX] - _page("1.64e-31"), 50) > 0
    print("  the floor on p* is smallest at the last spread, and over 1.64e-31 there")
    _print_chain(reading_average_chain())
    outside_mass = max(outside_readings.bounds(index).probability for index in indices)
    sums = [reading_sum_bounds(index) for index in indices]  # η_N, η_D
    print(
        f"  largest P_out-bar {integrand_sizes._rounded_up(outside_mass, 3)} <= 7.6e-11"
    )
    assert outside_mass <= MP.mpf("7.6e-11")
    assert outside_mass + max(pair[1] for pair in sums) <= MP.mpf("7.7e-11")
    print("  B3's two worked lines, each figure rounded up:")
    for index, page in (
        (_LAST_INDEX, ("7.7542e-11", "2.4e-16", "7.8e-11")),
        (_LAST_INDEX - 1, ("3.9952e-12", "6.2e-19", "4.0e-12")),
    ):
        size = integrand_sizes.sizes(index)
        trapezoid = integrand_sizes.trapezoid_bound(
            index, size.numerator_edge, size.numerator
        ).total
        line = (
            integrand_sizes._rounded_up(trapezoid, 5),
            integrand_sizes._rounded_up(bounds[index], 2),
            integrand_sizes._rounded_up(sums[index][0], 2),
        )
        print(
            f"    {float(cell.SPREADS[index]):.4f}  {' + '.join(line[:2])} <= {line[2]}"
        )
        assert line == page, line
    print("  e_q-bar, eta_N and eta_D, each rounded up:")
    for index, row in RESULT_TABLE.items():
        figures = tuple(
            integrand_sizes._rounded_up(value, 2)
            for value in (bounds[index], *sums[index])
        )
        print(f"    {float(cell.SPREADS[index]):.4f}  {'  '.join(figures)}")
        assert figures == row, (index, figures)
    for column in zip(*sums, strict=True):
        assert list(column) == sorted(column)
    assert all(
        row[1:] == integrand_sizes.RESULT_TABLE[index][4:]
        for index, row in RESULT_TABLE.items()
    )
    state_share = max(
        bound * (1 + pair[1]) + MP.mpf("1.2e-29")
        for bound, pair in zip(bounds, sums, strict=True)
    )
    assert state_share <= MP.mpf("2.6e-16")
    assert ceiling_residuals() == (0, 0, 0, 0, 0, 0, 0)
    print("  B5: the table's rows, their sum, 2 + 1.1 sigma^2 and dE-bar/dw hold")
    ceilings = [gap_ceiling(spread) for spread in cell.SPREADS]
    assert ceilings == sorted(ceilings)
    on_grid = [ceiling_margin(index) for index in indices]
    smallest = min(pair[0] for pair in on_grid)
    largest = max(pair[1] for pair in on_grid)
    print(
        f"  on a float grid the smallest KL is {smallest:.3g} and the largest KL"
        f" over its ceiling is {largest:.4f}"
    )
    assert smallest >= 0.0
    assert largest < 0.66
    gap, _, _ = threshold.measure_gap(float(_LARGEST), threshold.DECLARED)
    slack = float(ceilings[_LAST_INDEX]) / gap
    print(
        f"  at sigma = 0.7 the engine's gap is {gap:.5f}, and E-bar is"
        f" {slack:.0f} times it"
    )
    assert f"{gap:.4f}" == "0.0073"
    assert round(slack) == 421

    print("\n=== Part C: readings outside the box ===")
    dominance = [float(outside_dominance(index)) for index in indices]
    print(
        "  a_2.M2-bar over 3.1.P_out-bar runs from"
        f" {min(dominance):.2f} to {max(dominance):.2f}"
    )
    assert 25.0 < min(dominance) <= max(dominance) < 27.0
    outside = outside_ceiling_ratio()
    print(f"  at sigma = 0.7, N_out over the ceiling integrated outside: {outside:.4f}")
    assert 0.0 < outside < 0.003

    print("\n=== Step 3: rounding off ===")
    assert threshold.DECLARED.state_nodes == 1601
    factor = roundoff_factor(1601)
    print(f"  gamma_1601 = {float(factor):.6g} <= 1.78e-13 <= 2e-13")
    assert factor <= _page("1.78e-13") <= _page("2e-13")


if __name__ == "__main__":
    main()
