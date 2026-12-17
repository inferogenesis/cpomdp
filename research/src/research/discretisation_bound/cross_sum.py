"""Pages 13 to 19 of the derivation: Route B on the cross sum (step 1.5).

The last state-lattice sum is the one inside the divergence,

    Σ_x q (log q − log J) = Σ_x q·g + m_Q·log m_π,
    g(x) = log q(x) − log π(x) − log N(y; x, R(x)),

and Route B is applied to `f = q·g`. The integrand holds `log R` and `1/R`, which fail
where `R` vanishes, so the strip has to stay clear of `±i√(R₀/κ)`. Run::

    uv run --no-sync python -m research.discretisation_bound.cross_sum

What is checked, in the notes' order:

1. **The split.** Termwise, with `J = π N/m_π`.
2. **Step 1, `g` in five pieces.** `G1` to `G5` sum to `log q − log π − log N`.
3. **Step 2, the strip.** `Re R(u + iv) ≥ R₀ − κa² = A₀`, from `likelihood_strip`.
   `A₀ = 0.75036` at the `a = 1.58` the page uses and `3/4` at the declared `√10/2`.
4. **Step 3, the three facts.** `F1` is the growth fact from `route_b`. `F2` and `F3`
   are SymPy identities, `F3` by integration.
5. **The bounds `B1` to `B5` lean on.** Eight inequalities on the engine's quantities.
   The scan cites them as a table it does not carry. `R̂ ≥ 1` holds by the form of
   `R`. The other seven are read off the engine's own grid moments at every
   observation node and every spread, and the two that need an argument are identities
   with a non-negative remainder.
6. **Step 4, each `B_k`.** `∫q(u)|G_k(u + iv)| du ≤ B_k` along lines in the strip, by
   quadrature. Corroboration only. The inequalities are the page's algebra.
7. **Step 5, the table.** Every entry as written, at `a = 1.58`, and again at the
   declared cap. Nine of the page's figures round the unsafe way and are asserted to.
8. **Why two columns cover fifteen spreads.** `B` on the range where `a = 10σ`, and the
   log-error nondecreasing in `σ` on both sides of the crossover, on a dense grid.
9. **Against a measured error**, at steps coarse enough for the trapezoid error on
   `q·g` to be visible.
"""

import math

import numpy as np
import sympy
from scipy.integrate import quad

from research.discretisation_bound import (
    cell,
    likelihood_strip,
    predictive,
    prior_sums,
    route_b,
)
from research.explorations import threshold

__all__ = [
    "AS_WRITTEN_CAP",
    "AS_WRITTEN_CROSSOVER",
    "PAGE_NINETEEN",
    "PIECES",
    "VISIBLE_STEPS",
    "approximate_turning_point",
    "covering_scan",
    "engine_row_slacks",
    "gain_cap_residual",
    "growth_exponent",
    "line_integral_bound",
    "log_error_bound",
    "main",
    "mean_identity_residuals",
    "noise_floor",
    "offset_second_moment_residual",
    "piece_bounds",
    "piece_integral_ratios",
    "pieces",
    "pieces_residual",
    "precision_cap_residual",
    "split_residual",
    "strip_as_written",
    "table_column",
    "unsafe_page_figures",
    "visible_trapezoid_error",
]

PIECES = ("constant", "posterior", "prior", "log_noise", "likelihood")
"""`G1` to `G5`, in the notes' order."""

AS_WRITTEN_CAP = sympy.Rational(158, 100)
"""The strip cap the page computes with, `1.58`. The declared cap is `√10/2`."""

AS_WRITTEN_CROSSOVER = AS_WRITTEN_CAP / cell.STRIP_IN_SPREADS
"""`σ = 0.158`, where `10σ` reaches the page's cap. Not a declared spread."""

VISIBLE_STEPS = (1.0, 1.25, 1.5)
"""Steps, in prior spreads at `σ = 0.7`, where the trapezoid error is measurable."""

PAGE_NINETEEN = {
    "below": {
        "constant": 1.27,
        "posterior": 101.75,
        "prior": 176.7,
        "log_noise": 2.66,
        "likelihood": 145.7,
        "total": 428.0,
        "growth": 101.25,
        "rate": 4189.0,
        "log_error": -4080.0,
    },
    "largest": {
        "constant": 1.38,
        "posterior": 6.84,
        "prior": 246.5,
        "log_noise": 18.4,
        "likelihood": 342.7,
        "total": 616.0,
        "growth": 6.34,
        "rate": 945.5,
        "log_error": -932.0,
    },
}
"""Step 5's table as the scan has it: `σ ≤ 0.158 (worst)` and `σ = 0.7`."""

_ROUND_UP = (*PIECES, "total", "growth")
"""The table's rows that bound from above. `rate` is a decay rate and rounds down."""


def split_residual() -> sympy.Expr:
    """`q(log q − log J)` against `q·g + q·log m_π`, termwise.

    With `J = π N/m_π`, `log J` carries the constant `−log m_π`. Summing over the
    lattice turns the second term into `m_Q·log m_π`.

    Returns:
        The residual, simplified. It is zero.
    """
    plug_in, prior, likelihood, prior_mass = sympy.symbols("q pi N m_pi", positive=True)
    joint = prior * likelihood / prior_mass  # J
    log_ratio = sympy.log(plug_in) - sympy.log(prior) - sympy.log(likelihood)  # g
    residual = plug_in * (sympy.log(plug_in) - sympy.log(joint)) - (
        plug_in * log_ratio + plug_in * sympy.log(prior_mass)
    )
    return sympy.simplify(sympy.expand_log(residual, force=True))


def pieces(
    state: sympy.Expr,
    observation: sympy.Expr,
    plug_in_mean: sympy.Expr,
    plug_in_variance: sympy.Expr,
    spread: sympy.Expr,
) -> dict[str, sympy.Expr]:
    """Step 1's five pieces of `g`, at a real or a complex state.

    Args:
        state: `x`, or `z = u + iv` off the axis.
        observation: `y`.
        plug_in_mean: `m_q`.
        plug_in_variance: `v_q`.
        spread: the prior spread `σ`.

    Returns:
        `G1` to `G5` by name. `G2` carries its minus sign.
    """
    noise = cell.observation_noise(state)
    return {
        "constant": sympy.log(2 * sympy.pi * spread**2 / plug_in_variance) / 2,
        "posterior": -((state - plug_in_mean) ** 2) / (2 * plug_in_variance),
        "prior": (state - cell.RIDGE_MEAN) ** 2 / (2 * spread**2),
        "log_noise": sympy.log(noise) / 2,
        "likelihood": (observation - state) ** 2 / (2 * noise),
    }


def pieces_residual() -> sympy.Expr:
    """`log q − log π − log N(y; x, R)` against `G1 + … + G5`, on the real axis.

    Returns:
        The residual, simplified. It is zero.
    """
    state, observation, plug_in_mean = sympy.symbols("x y m_q", real=True)
    plug_in_variance, spread = sympy.symbols("v_q sigma", positive=True)
    noise = cell.observation_noise(state)

    def log_normal(point, centre, variance):
        return -sympy.log(2 * sympy.pi * variance) / 2 - (point - centre) ** 2 / (
            2 * variance
        )

    direct = (
        log_normal(state, plug_in_mean, plug_in_variance)
        - log_normal(state, cell.RIDGE_MEAN, spread**2)
        - log_normal(observation, state, noise)
    )
    assembled = sum(
        pieces(state, observation, plug_in_mean, plug_in_variance, spread).values()
    )
    return sympy.simplify(sympy.expand_log(direct - assembled, force=True))


def noise_floor(strip_half_width: sympy.Expr) -> sympy.Expr:
    """`A₀ = R₀ − κa²`, the smallest real part of `R` in the strip.

    Args:
        strip_half_width: `a`.

    Returns:
        `A₀`.
    """
    return cell.BASE_NOISE - cell.CURVATURE * strip_half_width**2


def strip_as_written(spread: sympy.Expr) -> sympy.Expr:
    """`a = min(10σ, 1.58)`, the strip the page's numbers use.

    Args:
        spread: the prior spread `σ`, a number.

    Returns:
        The strip's half-width.
    """
    return sympy.Min(cell.STRIP_IN_SPREADS * spread, AS_WRITTEN_CAP)


def offset_second_moment_residual() -> sympy.Expr:
    """`F3`: `∫q(u)(u − c)² du − (v_q + (m_q − c)²)`, integrated.

    Returns:
        The residual, simplified. It is zero.
    """
    u, mean, centre = sympy.symbols("u m_q c", real=True)
    variance = sympy.Symbol("v_q", positive=True)
    density = sympy.exp(-((u - mean) ** 2) / (2 * variance)) / sympy.sqrt(
        2 * sympy.pi * variance
    )
    integral = sympy.integrate(
        density * (u - centre) ** 2, (u, -sympy.oo, sympy.oo), conds="none"
    )
    return sympy.simplify(integral - (variance + (mean - centre) ** 2))


def mean_identity_residuals() -> tuple[sympy.Expr, sympy.Expr]:
    """`y − m_q = (1 − K)(y − μ̂)` and `m_q − μ* = (1 − K)(μ̂ − μ*) + K(y − μ*)`.

    Returns:
        The two residuals, expanded. Both are zero.
    """
    observation, estimate, ridge, gain = sympy.symbols("y muhat mustar K", real=True)
    mean = estimate + gain * (observation - estimate)  # m_q
    first = sympy.expand(observation - mean - (1 - gain) * (observation - estimate))
    second = sympy.expand(
        mean - ridge - ((1 - gain) * (estimate - ridge) + gain * (observation - ridge))
    )
    return first, second


def gain_cap_residual() -> sympy.Expr:
    """`2σ²/(1 + 2σ²) − K`, against a form that is non-negative by inspection.

    The form is `(2σ²(R̂ − 1) + (2σ² − ŝ²)) / ((1 + 2σ²)(ŝ² + R̂))`. Both terms on top
    are non-negative once `R̂ ≥ 1` and `ŝ² ≤ 2σ²`.

    Returns:
        The residual, simplified. It is zero.
    """
    spread, variance, noise = sympy.symbols("sigma shat2 Rhat", positive=True)
    gain = variance / (variance + noise)  # K
    gap = 2 * spread**2 / (1 + 2 * spread**2) - gain
    manifest = (2 * spread**2 * (noise - 1) + (2 * spread**2 - variance)) / (
        (1 + 2 * spread**2) * (variance + noise)
    )
    return sympy.simplify(gap - manifest)


def precision_cap_residual() -> sympy.Expr:
    """`(2 + σ²)/σ² − 1/v_q`, against `(2/σ² − 1/ŝ²) + (1 − 1/R̂)`.

    Both brackets are non-negative once `ŝ² ≥ σ²/2` and `R̂ ≥ 1`.

    Returns:
        The residual, simplified. It is zero.
    """
    spread, variance, noise = sympy.symbols("sigma shat2 Rhat", positive=True)
    gain = variance / (variance + noise)  # K
    plug_in_variance = (1 - gain) * variance  # v_q
    gap = (2 + spread**2) / spread**2 - 1 / plug_in_variance
    manifest = (2 / spread**2 - 1 / variance) + (1 - 1 / noise)
    return sympy.simplify(gap - manifest)


def _gain_cap(spread: sympy.Expr) -> sympy.Expr:
    return 2 * spread**2 / (1 + 2 * spread**2)


def _mean_offset_cap(spread: sympy.Expr) -> sympy.Expr:
    """`|m_q − μ*| ≤ 12σ + K·9s_p`, with `K` at its cap."""
    return cell.STATE_HALF_WIDTH * spread + _gain_cap(
        spread
    ) * cell.OBSERVATION_HALF_WIDTH * cell.predictive_spread(spread)


def piece_bounds(
    spread: sympy.Expr, strip_half_width: sympy.Expr
) -> dict[str, sympy.Expr]:
    """Step 4's `B1` to `B5`, exact.

    Each bounds `∫q(u)|G_k(u + iv)| du` for every `|v| < a` and every observation
    node. `K` enters at its cap `2σ²/(1 + 2σ²)`.

    Args:
        spread: the prior spread `σ`.
        strip_half_width: `a`.

    Returns:
        The five bounds by name.
    """
    floor = noise_floor(strip_half_width)  # A₀
    offset = _mean_offset_cap(spread)
    reading_offset = (
        cell.OBSERVATION_HALF_WIDTH * cell.predictive_spread(spread)
        + cell.STATE_HALF_WIDTH * spread
    )
    return {
        "constant": sympy.log(2 * sympy.pi * (2 + spread**2)) / 2,
        "posterior": sympy.Rational(1, 2)
        + strip_half_width**2 * (2 + spread**2) / (2 * spread**2),
        "prior": (2 * spread**2 + offset**2 + strip_half_width**2) / (2 * spread**2),
        "log_noise": (
            -sympy.log(floor)
            + sympy.pi / 2
            + cell.CURVATURE
            * (2 * spread**2 + (cell.RIDGE_MEAN + offset) ** 2 + strip_half_width**2)
        )
        / 2,
        "likelihood": (2 * spread**2 + reading_offset**2 + strip_half_width**2)
        / (2 * floor),
    }


def growth_exponent(spread: sympy.Expr, strip_half_width: sympy.Expr) -> sympy.Expr:
    """`a²/σ² + a²/2`, the cap on `a²/2v_q` from `1/v_q ≤ (2 + σ²)/σ²`.

    Args:
        spread: the prior spread `σ`.
        strip_half_width: `a`.

    Returns:
        The exponent `F1`'s growth factor is bounded by.
    """
    return strip_half_width**2 * (2 + spread**2) / (2 * spread**2)


def line_integral_bound(spread: sympy.Expr, strip_half_width: sympy.Expr) -> sympy.Expr:
    """`M`, the H2 constant for `q·g`: `e^{a²/σ² + a²/2}·(B1 + … + B5)`.

    Args:
        spread: the prior spread `σ`.
        strip_half_width: `a`.

    Returns:
        The bound on `∫|f(u + iv)| du` along every line in the strip.
    """
    return sympy.exp(growth_exponent(spread, strip_half_width)) * sympy.Add(
        *piece_bounds(spread, strip_half_width).values()
    )


def log_error_bound(spread: sympy.Expr, strip_half_width: sympy.Expr) -> sympy.Expr:
    """Route B on `q·g` at the declared state step, in log space.

    Args:
        spread: the prior spread `σ`.
        strip_half_width: `a`.

    Returns:
        The log of `2M/(e^{2πa/h_x} − 1)`.
    """
    return route_b.log_error_bound(
        line_integral_bound(spread, strip_half_width),
        strip_half_width,
        cell.STATE_STEP * spread,
    )


def table_column(spread: sympy.Expr, strip_half_width: sympy.Expr) -> dict[str, float]:
    """One column of step 5's table.

    Args:
        spread: the prior spread `σ`.
        strip_half_width: `a`.

    Returns:
        The five `B_k`, their total, the growth exponent, `2πa/h_x` and the log of the
        error bound, as floats.
    """
    bounds = piece_bounds(spread, strip_half_width)
    column = {name: float(value.evalf(30)) for name, value in bounds.items()}
    column["total"] = float(sympy.Add(*bounds.values()).evalf(30))
    column["growth"] = float(growth_exponent(spread, strip_half_width).evalf(30))
    column["rate"] = float(
        (2 * sympy.pi * strip_half_width / (cell.STATE_STEP * spread)).evalf(30)
    )
    column["log_error"] = float(log_error_bound(spread, strip_half_width).evalf(30))
    return column


def unsafe_page_figures() -> list[tuple[str, str]]:
    """Which figures in the page's table round the unsafe way.

    A bound on `B_k`, on `B` or on the growth has to round up, and the decay rate
    `2πa/h_x` has to round down. The two error lines are checked apart, since they
    are inequalities on the page and not rounded figures.

    Returns:
        The `(column, row)` pairs of `PAGE_NINETEEN` whose figure sits on the wrong
        side of the value recomputed at `a = 1.58`, sorted.
    """
    columns = {
        "below": table_column(AS_WRITTEN_CROSSOVER, AS_WRITTEN_CAP),
        "largest": table_column(cell.LARGEST_SPREAD, AS_WRITTEN_CAP),
    }
    return sorted(
        (column, row)
        for column, recomputed in columns.items()
        for row in (*_ROUND_UP, "rate")
        if (recomputed[row] > PAGE_NINETEEN[column][row]) == (row in _ROUND_UP)
    )


def approximate_turning_point() -> float:
    """Where the page's `−662/σ + 2.5/σ²` stops falling and starts to rise.

    The form is the log-error above the crossover with only its two largest terms,
    `−2πa/(0.015σ) + a²/σ²` at `a = 1.58`. Its slope changes sign at
    `σ = 2a²·0.015/(2πa)`.

    Returns:
        The turning point. The page gives `0.005`.
    """
    rate = 2 * sympy.pi * AS_WRITTEN_CAP / cell.STATE_STEP  # the 662
    return float(2 * AS_WRITTEN_CAP**2 / rate)


def _engine_moments(spread: float) -> tuple[float, float]:
    from cpomdp._lab.reference.quadrature import gaussian_on

    prior = gaussian_on(
        cell.state_grid(spread), [threshold.RIDGE_MEAN], [[spread**2]]
    ).normalise()
    mean, covariance = prior.moments
    return float(mean[0]), float(covariance[0, 0])


def engine_row_slacks(spread: float) -> dict[str, float]:
    """What `B1` to `B5` lean on, as eight slacks on the engine's values.

    Step 1.5 uses eight inequalities. `R̂ ≥ 1` has no row, because
    `R(x) = 1 + 0.1x²` cannot break it. The other seven make eight rows, since
    `σ²/2 ≤ ŝ² ≤ 2σ²` has two sides.

    `μ̂` and `ŝ²` are the engine's grid moments. `K`, `v_q` and `m_q` follow step 4 of
    the prelims, at every declared observation node. Each slack is the bound minus
    the quantity, relative to the bound, at the node where it is smallest.

    Args:
        spread: the prior spread `σ`, one of the declared spreads.

    Returns:
        The smallest relative slack of each row, by name. None is negative if the
        row holds.
    """
    estimate, variance = _engine_moments(spread)  # μ̂, ŝ²
    frozen_noise = float(predictive.noise(np.asarray(estimate)))  # R̂
    gain = variance / (variance + frozen_noise)  # K
    plug_in_variance = (1 - gain) * variance  # v_q
    reach = predictive.observation_reach(spread)  # 9s_p
    offset = float(cell.STATE_HALF_WIDTH) * spread  # 12σ
    observations = np.linspace(
        threshold.RIDGE_MEAN - reach,
        threshold.RIDGE_MEAN + reach,
        threshold.DECLARED.observation_nodes,
    )
    means = estimate + gain * (observations - estimate)  # m_q

    def slack(bound, quantity):
        return float(np.min((bound - quantity) / bound))

    return {
        "prior_offset": slack(offset, abs(estimate - threshold.RIDGE_MEAN)),
        "variance_floor": slack(variance, spread**2 / 2),
        "variance_cap": slack(2 * spread**2, variance),
        "gain": slack(2 * spread**2 / (1 + 2 * spread**2), gain),
        "plug_in_variance": slack(2 * spread**2, plug_in_variance),
        "plug_in_precision": slack((2 + spread**2) / spread**2, 1 / plug_in_variance),
        "reading_offset": slack(reach + offset, np.abs(observations - means)),
        "mean_offset": slack(
            offset + gain * reach, np.abs(means - threshold.RIDGE_MEAN)
        ),
    }


def piece_integral_ratios(
    spread: float, observation: float, height_fraction: float
) -> dict[str, float]:
    """`∫q(u)|G_k(u + iv)| du / B_k` for each piece, and the whole of H2.

    The plug-in Gaussian is the exact one, from `(μ*, σ², R̄)`. The declared lattice's
    own `ŝ²` and `K` sit within `1e−29` of the exact ones, relatively, which step 1.6's
    Part B pins. The strip and the bounds are the page's, with `a = min(10σ, 1.58)`.

    Args:
        spread: the prior spread `σ`, one of the declared spreads.
        observation: `y`, inside the observation box.
        height_fraction: `v/a`, strictly inside `(−1, 1)`.

    Returns:
        The five ratios by piece name, and under `"strip"` the ratio
        `∫|f(u + iv)| du / (e^{a²/σ² + a²/2}·B)`. Each is at most one if its bound
        holds on this line.

    Raises:
        ValueError: if the line is not strictly inside the strip. The bounds are
            claimed for `|v| < a` only, so a ratio outside it would mean nothing.
    """
    if not abs(height_fraction) < 1.0:
        raise ValueError(
            f"v/a is {height_fraction}, and the line has to be strictly inside the"
            " strip"
        )
    exact_spread = sympy.nsimplify(spread)
    width = float(strip_as_written(exact_spread))
    height = height_fraction * width
    bounds = {
        name: float(value)
        for name, value in piece_bounds(
            exact_spread, strip_as_written(exact_spread)
        ).items()
    }
    mean, variance = predictive.plug_in_moments(spread, observation)
    deviation = math.sqrt(variance)

    def density(u):
        return math.exp(-((u - mean) ** 2) / (2 * variance)) / math.sqrt(
            2 * math.pi * variance
        )

    def integrate(integrand):
        value, _ = quad(
            integrand,
            mean - 40.0 * deviation,
            mean + 40.0 * deviation,
            points=[mean - 6.0 * deviation, mean, mean + 6.0 * deviation],
            epsabs=0.0,
            epsrel=1e-11,
            limit=400,
        )
        return value

    def piece_values(u):
        return predictive.log_ratio_pieces(
            np.asarray(u + 1j * height), observation, mean, variance, spread
        )

    ratios = {
        name: integrate(lambda u, name=name: density(u) * abs(piece_values(u)[name]))
        / bounds[name]
        for name in PIECES
    }
    growth = math.exp(height**2 / (2 * variance))
    whole = integrate(
        lambda u: density(u) * growth * abs(sum(piece_values(u).values()))
    )
    ratios["strip"] = whole / float(
        line_integral_bound(exact_spread, strip_as_written(exact_spread))
    )
    return ratios


def visible_trapezoid_error(step_in_spreads: float) -> tuple[float, float]:
    """The trapezoid error on `q·g` at a coarse step, and Route B's bound on it.

    `σ = 0.7`, `y = μ* + s_p/2`, and an offset that puts no node on `m_q`.

    Args:
        step_in_spreads: `h/σ`.

    Returns:
        The measured error and the bound.
    """
    spread = float(cell.LARGEST_SPREAD)
    step = step_in_spreads * spread
    observation = threshold.RIDGE_MEAN + 0.5 * float(
        cell.predictive_spread(cell.LARGEST_SPREAD)
    )
    mean, variance = predictive.plug_in_moments(spread, observation)
    deviation = math.sqrt(variance)

    def integrand(state):
        state = np.asarray(state, dtype=float)
        values = predictive.log_ratio_pieces(state, observation, mean, variance, spread)
        return (
            np.exp(-((state - mean) ** 2) / (2 * variance))
            / math.sqrt(2 * math.pi * variance)
            * sum(values.values())
        )

    exact, _ = quad(
        integrand,
        mean - 40.0 * deviation,
        mean + 40.0 * deviation,
        points=[mean],
        epsabs=1e-15,
        epsrel=1e-13,
        limit=400,
    )
    measured = abs(
        route_b.lattice_sum(integrand, mean + 0.3 * step, step, mean, 40.0 * deviation)
        - exact
    )
    bound = math.exp(
        float(
            route_b.log_error_bound(
                line_integral_bound(cell.LARGEST_SPREAD, AS_WRITTEN_CAP),
                AS_WRITTEN_CAP,
                sympy.nsimplify(step_in_spreads) * cell.LARGEST_SPREAD,
            ).evalf(30)
        )
    )
    return measured, bound


def covering_scan(
    cap: sympy.Expr, lower: float, upper: float, count: int
) -> tuple[np.ndarray, np.ndarray]:
    """`B` and the log-error on an even grid of spreads, with the strip `min(10σ, cap)`.

    The log-error leaves out `−ln(1 − e^{−2πa/h_x})`. With `2πa/h_x` at least 945 that
    term is below `1e−400`, which no float can hold.

    Args:
        cap: the strip cap, `1.58` as written or the declared `√10/2`.
        lower: the smallest spread.
        upper: the largest spread.
        count: how many spreads.

    Returns:
        `B` at each spread, then `ln(2M) − 2πa/h_x` at each.
    """
    spread = sympy.Symbol("sigma", positive=True)
    strip = sympy.Symbol("a", positive=True)
    total = sympy.lambdify(
        (spread, strip), sympy.Add(*piece_bounds(spread, strip).values()), "numpy"
    )
    growth = sympy.lambdify((spread, strip), growth_exponent(spread, strip), "numpy")
    spreads = np.linspace(lower, upper, count)
    strips = np.minimum(float(cell.STRIP_IN_SPREADS) * spreads, float(cap))
    totals = total(spreads, strips)
    rates = 2 * np.pi * strips / (float(cell.STATE_STEP) * spreads)
    return totals, math.log(2.0) + growth(spreads, strips) + np.log(totals) - rates


def main() -> None:
    """Check pages 13 to 19 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15

    print("=== The split, and step 1: g in five pieces ===")
    assert split_residual() == 0
    print("  sum q (log q - log J) = sum q g + m_Q log m_pi, termwise")
    assert pieces_residual() == 0
    print("  log q - log pi - log N = G1 + G2 + G3 + G4 + G5")

    print("\n=== Step 2: the strip stays clear of the zeros of R ===")
    real_part, imaginary_part = likelihood_strip.noise_parts_residuals()
    assert real_part == 0
    assert imaginary_part == 0
    assert likelihood_strip.real_part_floor_residual() == 0
    written_floor = noise_floor(AS_WRITTEN_CAP)
    declared_floor = noise_floor(cell.STRIP_CAP)
    print(
        f"  A0 = 1 - 0.1 a^2: {float(written_floor):.5f} at a = 1.58,"
        f" {sympy.sstr(declared_floor)} at a = sqrt(10)/2"
    )
    assert written_floor == sympy.Rational(18759, 25000)
    assert written_floor >= sympy.Rational(3, 4)
    assert declared_floor == sympy.Rational(3, 4)

    print("\n=== Step 3: the three facts ===")
    assert route_b.gaussian_growth_residual() == 0
    assert prior_sums.squared_modulus_residual() == 0
    assert offset_second_moment_residual() == 0
    print("  F1 the growth fact, F2 the squared modulus, F3 by integration")

    print("\n=== The bounds B1 to B5 lean on ===")
    first, second = mean_identity_residuals()
    assert first == 0
    assert second == 0
    assert gain_cap_residual() == 0
    assert precision_cap_residual() == 0
    print("  K <= 2s^2/(1 + 2s^2) and 1/v_q <= (2 + s^2)/s^2, as manifest remainders")
    worst = dict.fromkeys(engine_row_slacks(threshold.SPREADS[0]), math.inf)
    for spread in threshold.SPREADS:
        for name, slack in engine_row_slacks(spread).items():
            worst[name] = min(worst[name], slack)
    for name, slack in worst.items():
        print(f"  {name:<18} smallest relative slack {slack:.3g}")
        assert slack >= 0.0, (name, slack)
    print(
        "  all hold on the engine's moments,"
        f" {threshold.DECLARED.observation_nodes} nodes,"
        f" {len(threshold.SPREADS)} spreads"
    )

    print("\n=== Step 4: each B_k against its line integral ===")
    worst_ratio = dict.fromkeys((*PIECES, "strip"), 0.0)
    for spread in threshold.SPREADS:
        reach = predictive.observation_reach(spread)
        for offset in (-reach, 0.0, reach):
            for fraction in (0.0, 0.5, 0.999, -0.999):
                ratios = piece_integral_ratios(
                    spread, threshold.RIDGE_MEAN + offset, fraction
                )
                for name, ratio in ratios.items():
                    worst_ratio[name] = max(worst_ratio[name], ratio)
    for name, ratio in worst_ratio.items():
        print(f"  {name:<11} worst line integral / bound = {ratio:.4f}")
        assert ratio <= 1.0, (name, ratio)
    assert [f"{worst_ratio[name]:.2f}" for name in PIECES] == [
        "0.75",
        "0.54",
        "0.40",
        "0.27",
        "0.50",
    ]
    assert f"{worst_ratio['strip']:.3f}" == "0.006"

    print("\n=== Step 5: the table, as written (a = 1.58) ===")
    written = {
        "below": table_column(AS_WRITTEN_CROSSOVER, AS_WRITTEN_CAP),
        "largest": table_column(cell.LARGEST_SPREAD, AS_WRITTEN_CAP),
    }
    declared = {
        "below": table_column(cell.CROSSOVER_SPREAD, cell.STRIP_CAP),
        "largest": table_column(cell.LARGEST_SPREAD, cell.STRIP_CAP),
    }
    print(f"  {'':<11}{'s = 0.158':>12}{'page':>9}{'s = 0.7':>12}{'page':>9}")
    for name in (*PIECES, "total", "growth", "rate", "log_error"):
        print(
            f"  {name:<11}{written['below'][name]:>12.4f}"
            f"{PAGE_NINETEEN['below'][name]:>9g}{written['largest'][name]:>12.4f}"
            f"{PAGE_NINETEEN['largest'][name]:>9g}"
        )
    for column in ("below", "largest"):
        for name, drafted in PAGE_NINETEEN[column].items():
            assert math.isclose(written[column][name], drafted, rel_tol=5e-3), (
                column,
                name,
            )
    unsafe = unsafe_page_figures()
    print(f"  figures on the page that round the unsafe way: {len(unsafe)}")
    assert unsafe == [
        ("below", "constant"),
        ("below", "likelihood"),
        ("below", "log_noise"),
        ("below", "rate"),
        ("below", "total"),
        ("largest", "growth"),
        ("largest", "likelihood"),
        ("largest", "posterior"),
        ("largest", "rate"),
    ], unsafe
    assert written["below"]["log_error"] < PAGE_NINETEEN["below"]["log_error"]
    assert written["largest"]["log_error"] < PAGE_NINETEEN["largest"]["log_error"]
    assert -4081.0 < written["below"]["log_error"] < -4080.0
    assert -932.02 < written["largest"]["log_error"] < -932.0
    print(
        "  both error lines hold: ln err ="
        f" {written['below']['log_error']:.3f} and"
        f" {written['largest']['log_error']:.3f}"
    )
    print(
        "  in decades:"
        f" 10^{written['below']['log_error'] / math.log(10):.2f} and"
        f" 10^{written['largest']['log_error'] / math.log(10):.2f}"
    )
    assert math.floor(written["below"]["log_error"] / math.log(10)) == -1773
    assert math.floor(written["largest"]["log_error"] / math.log(10)) == -405

    print("\n=== The same table at the declared cap, a = sqrt(10)/2 ===")
    for name in (*PIECES, "total", "growth", "rate", "log_error"):
        print(
            f"  {name:<11}{declared['below'][name]:>12.4f}"
            f"{declared['largest'][name]:>12.4f}"
        )
    assert declared["below"]["posterior"] == 101.75
    assert declared["below"]["growth"] == 101.25
    assert f"{declared['largest']['total']:.2f}" == "615.96"
    assert f"{declared['largest']['rate']:.2f}" == "946.15"
    assert -932.69 < declared["largest"]["log_error"] < -932.68
    assert -4080.79 < declared["below"]["log_error"] < -4080.78

    print(f"\n=== Why two columns cover {len(cell.SPREADS)} spreads ===")
    crossover = float(AS_WRITTEN_CROSSOVER)
    smallest = float(cell.SPREADS[0])
    totals, below_errors = covering_scan(AS_WRITTEN_CAP, smallest, crossover, 4001)
    _, above_errors = covering_scan(AS_WRITTEN_CAP, crossover, 0.7, 4001)
    on_declared = [
        table_column(value, strip_as_written(value))
        for value in cell.SPREADS
        if value * cell.STRIP_IN_SPREADS <= AS_WRITTEN_CAP
    ]
    declared_totals = [column["total"] for column in on_declared]
    print(
        f"  B where a = 10 sigma: {min(declared_totals):.2f} to"
        f" {max(declared_totals):.2f} on the {len(on_declared)} declared spreads there,"
        f" {totals.min():.2f} to {totals.max():.2f} on [{smallest:g}, {crossover:g}]"
    )
    assert len(on_declared) == 10
    assert 309.0 <= min(declared_totals) <= max(declared_totals) <= 428.0
    assert np.all(np.diff(totals) > 0.0)
    assert totals.min() >= 309.0
    assert 428.0 < totals.max() <= 428.2
    print("  B grows with sigma there. At 0.158 it is 428.11, just over the page's 428")
    assert np.all(np.diff(below_errors) >= 0.0)
    assert np.all(np.diff(above_errors) >= 0.0)
    by_spread = [
        table_column(value, strip_as_written(value))["log_error"]
        for value in cell.SPREADS
    ]
    assert by_spread == sorted(by_spread)
    assert max(by_spread) == by_spread[-1]
    print("  the log-error is nondecreasing on both sides of the crossover")
    turning = approximate_turning_point()
    print(
        f"  -662/sigma + 2.5/sigma^2 turns upward at sigma = {turning:.4f},"
        " not 0.005. That regime starts at 0.158"
    )
    assert f"{turning:.4f}" == "0.0075"

    print("\n=== Against a measured error ===")
    for step_in_spreads in VISIBLE_STEPS:
        measured, bound = visible_trapezoid_error(step_in_spreads)
        print(
            f"  h = {step_in_spreads:.2f} sigma: measured {measured:.2e} <="
            f" bound {bound:.2e}"
        )
        assert 1e-11 < measured <= bound, (step_in_spreads, measured, bound)


if __name__ == "__main__":
    main()
