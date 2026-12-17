"""The engine's state-lattice sums, rebuilt at sixty digits.

The tail terms of the derivation sit near `1e−30`. Float roundoff is `1e−16`, so the
engine's own sums cannot show them and neither can a float copy of the lattice. This
module rebuilds steps 1 to 5 of the prelims in `mpmath` at sixty digits, on the declared
lattice with exact spacing and the engine's weights (`h`, halved at both ends). At that
precision an error of `1e−33` is read to about twenty-five figures.

It is a rebuild and not the engine. It checks the derivation's claims about the sums the
engine's formulas define. `engine_departure` measures how far the float engine sits
from those sums, which is roundoff and belongs to the roundoff disclosure.

The exact integrals each sum stands for come from `mpmath.quad` at the same precision.
That is adaptive quadrature, so it is an accurate number and not a certified one.
Run::

    uv run --no-sync python -m research.discretisation_bound.lattice_sums

to compare the rebuild with the engine at three spreads.
"""

import dataclasses
import math

import mpmath
import sympy

from research.discretisation_bound import cell
from research.explorations import threshold

__all__ = [
    "DIGITS",
    "MP",
    "PLUG_IN_NOISE",
    "RIDGE_MEAN",
    "NodeSums",
    "PriorSums",
    "engine_departure",
    "main",
    "noise",
    "normal_density",
    "observation_nodes",
    "observation_reach",
    "observation_step",
    "precise_spread",
    "predictive_density",
    "predictive_spread",
    "rebuild_node_sums",
    "rebuild_prior_sums",
    "standard_normal",
    "state_reach",
    "to_precise",
    "upper_tail",
]

DIGITS = 60
"""The working precision, in decimal digits."""

MP = mpmath.mp.clone()
"""A private `mpmath` context held at `DIGITS`, so no caller's precision is changed."""
MP.dps = DIGITS

_QUADRATURE_CUTS = (-80, -40, -20, -12, -6, -3, -1, 0, 1, 3, 6, 12, 20, 40, 80)
"""Break points for `mpmath.quad`, in widths of the Gaussian factor, either side."""


def to_precise(value: sympy.Expr | int | str) -> mpmath.mpf:
    """An exact number as an `mpmath` float at the working precision.

    A decimal string is read as the rational it spells, so `"5.8"` is `29/5` and not
    the nearest float.

    Args:
        value: an exact number, as SymPy holds it, or a decimal string.

    Returns:
        The same number in `MP`.

    Raises:
        TypeError: if the value is not a real number, or is a float or holds one. A
            float carries sixteen digits, so the result would not be the number it
            looks like.
    """
    exact = sympy.Rational(value) if isinstance(value, str) else sympy.sympify(value)
    if not exact.is_number or exact.is_real is False or exact.has(sympy.Float):
        raise TypeError(
            f"{value!r} is not an exact real number. Pass a rational, an exact SymPy"
            " number or a decimal string."
        )
    return MP.mpf(str(sympy.N(exact, DIGITS + 20)))


RIDGE_MEAN = to_precise(cell.RIDGE_MEAN)
"""`μ* = √10`, at the working precision."""

PLUG_IN_NOISE = to_precise(cell.PLUG_IN_NOISE)
"""`R̄ = R(μ*) = 2`, at the working precision."""

_CURVATURE = to_precise(cell.CURVATURE)  # κ
_BASE_NOISE = to_precise(cell.BASE_NOISE)  # R₀


def precise_spread(spread_index: int) -> mpmath.mpf:
    """The declared spread `0.005 · 140^(spread_index/14)` at the working precision.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        `σ`.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    return to_precise(cell.SPREADS[spread_index])


def predictive_spread(spread: mpmath.mpf) -> mpmath.mpf:
    """`s_p = √(σ² + R̄)`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The plug-in predictive spread.
    """
    return MP.sqrt(spread**2 + PLUG_IN_NOISE)


def state_reach(spread: mpmath.mpf) -> mpmath.mpf:
    """`12σ`, the state box's half-width.

    Args:
        spread: the prior spread `σ`.

    Returns:
        How far the state box runs either side of `μ*`.
    """
    return to_precise(cell.STATE_HALF_WIDTH) * spread


def observation_reach(spread: mpmath.mpf) -> mpmath.mpf:
    """`9s_p`, the observation box's half-width.

    Args:
        spread: the prior spread `σ`.

    Returns:
        How far the observation box runs either side of `μ*`.
    """
    return to_precise(cell.OBSERVATION_HALF_WIDTH) * predictive_spread(spread)


def observation_step(spread: mpmath.mpf) -> mpmath.mpf:
    """`h_y = 0.045s_p`, the spacing of the observation nodes.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The reading-grid spacing.
    """
    return to_precise(cell.OBSERVATION_STEP) * predictive_spread(spread)


def noise(state: mpmath.mpf) -> mpmath.mpf:
    """`R(x) = R₀ + κx²`.

    Args:
        state: `x`.

    Returns:
        The noise variance there.
    """
    return _BASE_NOISE + _CURVATURE * state**2


def standard_normal(point: mpmath.mpf) -> mpmath.mpf:
    """`φ(t) = e^{−t²/2}/√(2π)`.

    Args:
        point: `t`.

    Returns:
        The standard normal density there.
    """
    return MP.exp(-(point**2) / 2) / MP.sqrt(2 * MP.pi)


def upper_tail(point: mpmath.mpf) -> mpmath.mpf:
    """`Φ̄(t) = P(Z > t)` for a standard normal `Z`.

    Args:
        point: `t`.

    Returns:
        `erfc(t/√2)/2`.
    """
    return MP.erfc(point / MP.sqrt(2)) / 2


def normal_density(
    point: mpmath.mpf, mean: mpmath.mpf, variance: mpmath.mpf
) -> mpmath.mpf:
    """`N(point; mean, variance)`.

    Args:
        point: where to evaluate.
        mean: the Gaussian's mean.
        variance: its variance.

    Returns:
        The density.
    """
    return MP.exp(-((point - mean) ** 2) / (2 * variance)) / MP.sqrt(
        2 * MP.pi * variance
    )


def observation_nodes(spread: mpmath.mpf) -> tuple[mpmath.mpf, ...]:
    """The 401 observation nodes `μ* − 9s_p + k·h_y`.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The nodes, in order.
    """
    start = RIDGE_MEAN - observation_reach(spread)
    step = observation_step(spread)
    return tuple(
        start + number * step for number in range(threshold.DECLARED.observation_nodes)
    )


def predictive_density(spread: mpmath.mpf, observation: mpmath.mpf) -> mpmath.mpf:
    """`p*(y) = ∫π(x) N(y; x, R(x)) dx`, by adaptive quadrature.

    Args:
        spread: the prior spread `σ`.
        observation: `y`.

    Returns:
        The exact predictive density, to quadrature accuracy.
    """

    def integrand(state):
        return normal_density(state, RIDGE_MEAN, spread**2) * normal_density(
            observation, state, noise(state)
        )

    return MP.quad(integrand, [RIDGE_MEAN + spread * cut for cut in _QUADRATURE_CUTS])


@dataclasses.dataclass(frozen=True)
class PriorSums:
    """Steps 1, 2 and 4 of the prelims at one spread: the sums that ignore the reading.

    Attributes:
        spread: `σ`.
        nodes: the 1601 state nodes `x_i`.
        weights: the trapezoid weights `w_i`.
        prior: `π(x_i)`.
        mass: `m_π = Σ_x π`.
        first: `Σ_x xπ`.
        second: `Σ_x (x − μ̂)²π`.
    """

    spread: mpmath.mpf
    nodes: tuple[mpmath.mpf, ...]
    weights: tuple[mpmath.mpf, ...]
    prior: tuple[mpmath.mpf, ...]
    mass: mpmath.mpf
    first: mpmath.mpf
    second: mpmath.mpf

    @property
    def mean(self) -> mpmath.mpf:
        """`μ̂ = Σ_x xπ / m_π`."""
        return self.first / self.mass

    @property
    def variance(self) -> mpmath.mpf:
        """`ŝ² = Σ_x (x − μ̂)²π / m_π`."""
        return self.second / self.mass

    @property
    def frozen_noise(self) -> mpmath.mpf:
        """`R̂ = R(μ̂)`."""
        return noise(self.mean)

    @property
    def gain(self) -> mpmath.mpf:
        """`K = ŝ²/(ŝ² + R̂)`."""
        return self.variance / (self.variance + self.frozen_noise)

    @property
    def plug_in_variance(self) -> mpmath.mpf:
        """`v_q = (1 − K)ŝ²`."""
        return (1 - self.gain) * self.variance

    @property
    def mass_error(self) -> mpmath.mpf:
        """`e₀ = m_π − 1`."""
        return self.mass - 1

    @property
    def first_error(self) -> mpmath.mpf:
        """`e₁ = Σ_x xπ − μ*`."""
        return self.first - RIDGE_MEAN

    @property
    def second_error(self) -> mpmath.mpf:
        """`e₂ = Σ_x (x − μ̂)²π − (σ² + (μ̂ − μ*)²)`."""
        return self.second - (self.spread**2 + (self.mean - RIDGE_MEAN) ** 2)


def rebuild_prior_sums(spread: mpmath.mpf) -> PriorSums:
    """The three prior sums on the declared state lattice.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The sums, with the moments and the plug-in quantities derived from them.
    """
    count = threshold.DECLARED.state_nodes
    step = to_precise(cell.STATE_STEP) * spread
    start = RIDGE_MEAN - state_reach(spread)
    nodes = tuple(start + number * step for number in range(count))
    weights = (step / 2, *([step] * (count - 2)), step / 2)
    prior = tuple(normal_density(node, RIDGE_MEAN, spread**2) for node in nodes)
    mass = MP.fsum(weight * value for weight, value in zip(weights, prior, strict=True))
    first = MP.fsum(
        weight * value * node
        for weight, value, node in zip(weights, prior, nodes, strict=True)
    )
    mean = first / mass
    second = MP.fsum(
        weight * value * (node - mean) ** 2
        for weight, value, node in zip(weights, prior, nodes, strict=True)
    )
    return PriorSums(spread, nodes, weights, prior, mass, first, second)


@dataclasses.dataclass(frozen=True)
class NodeSums:
    """Steps 3 to 5 of the prelims at one observation node, with what each stands for.

    Attributes:
        observation: `y`.
        plug_in_mean: `m_q = μ̂ + K(y − μ̂)`.
        plug_in_mass: `m_Q = Σ_x q`.
        joint: `Σ_x π N(y; x, R(x))`, the numerator of `m_J`.
        predictive: `p*(y)`, the integral `joint` stands for.
        cross: `Σ_x q·g`, the cross sum.
        cross_integral: `∫q·g`, the integral `cross` stands for.
        edge_distance: how many plug-in posterior widths separate `m_q` from the
            nearer edge of the state box.
    """

    observation: mpmath.mpf
    plug_in_mean: mpmath.mpf
    plug_in_mass: mpmath.mpf
    joint: mpmath.mpf
    predictive: mpmath.mpf
    cross: mpmath.mpf
    cross_integral: mpmath.mpf
    edge_distance: mpmath.mpf

    @property
    def joint_error(self) -> mpmath.mpf:
        """`Σ_x π N(y; x, R(x)) − p*(y)`."""
        return self.joint - self.predictive

    @property
    def plug_in_mass_error(self) -> mpmath.mpf:
        """`m_Q − 1`."""
        return self.plug_in_mass - 1

    @property
    def cross_error(self) -> mpmath.mpf:
        """`Σ_x q·g − ∫q·g`."""
        return self.cross - self.cross_integral

    @property
    def divergence(self) -> mpmath.mpf:
        """`KL_grid(y) = cross/m_Q − log m_Q + log Σf_y`.

        Step 5 of the prelims, with the constant `log m_π` cancelled between the cross
        sum's term and `log m_J`.
        """
        return (
            self.cross / self.plug_in_mass
            - MP.log(self.plug_in_mass)
            + MP.log(self.joint)
        )


def rebuild_node_sums(sums: PriorSums, observation: mpmath.mpf) -> NodeSums:
    """The three sums that depend on the reading, and the integrals behind them.

    The cross sum's integrand is `q·g` with `g = log q − log π − log N(y; ·, R)`,
    written as the five pieces of step 1.5 with the grid's own `m_q` and `v_q`.

    Args:
        sums: the prior sums at this spread.
        observation: `y`.

    Returns:
        The node's sums.
    """
    spread = sums.spread
    variance = sums.plug_in_variance  # v_q
    mean = sums.mean + sums.gain * (observation - sums.mean)  # m_q
    deviation = MP.sqrt(variance)
    constant = MP.log(2 * MP.pi * spread**2 / variance) / 2

    def log_ratio(state):  # g
        return (
            constant
            - (state - mean) ** 2 / (2 * variance)
            + (state - RIDGE_MEAN) ** 2 / (2 * spread**2)
            + MP.log(noise(state)) / 2
            + (observation - state) ** 2 / (2 * noise(state))
        )

    plug_in = [normal_density(node, mean, variance) for node in sums.nodes]
    plug_in_mass = MP.fsum(
        weight * value for weight, value in zip(sums.weights, plug_in, strict=True)
    )
    joint = MP.fsum(
        weight * value * normal_density(observation, node, noise(node))
        for weight, value, node in zip(
            sums.weights, sums.prior, sums.nodes, strict=True
        )
    )
    cross = MP.fsum(
        weight * value * log_ratio(node)
        for weight, value, node in zip(sums.weights, plug_in, sums.nodes, strict=True)
    )
    cross_integral = MP.quad(
        lambda state: normal_density(state, mean, variance) * log_ratio(state),
        [mean + deviation * cut for cut in _QUADRATURE_CUTS],
    )
    reach = state_reach(spread)
    edge_distance = (
        min(RIDGE_MEAN + reach - mean, mean - (RIDGE_MEAN - reach)) / deviation
    )
    return NodeSums(
        observation=observation,
        plug_in_mean=mean,
        plug_in_mass=plug_in_mass,
        joint=joint,
        predictive=predictive_density(spread, observation),
        cross=cross,
        cross_integral=cross_integral,
        edge_distance=edge_distance,
    )


def engine_departure(spread_index: int, readings: int = 5) -> dict[str, float]:
    """How far the float engine sits from this rebuild, at one spread.

    The engine is built as `research.explorations.threshold.measure_gap` builds it, on
    the declared state lattice. Its prior moments are compared with the sixty-digit
    ones, and so is its divergence at readings spaced evenly across the observation
    box, edges included. The engine's divergence at a reading does not depend on which
    other readings it is swept with, so a handful stand for the declared 401 at a
    hundredth of the cost.

    `cpomdp` is imported here rather than at the top, as `cell.state_grid` does.

    Args:
        spread_index: which declared spread, from 0.
        readings: how many readings to compare at, at least two.

    Returns:
        The relative departure of `μ̂` and of `ŝ²`, and the largest absolute departure
        of `KL_grid` in nats, by name. The divergence is compared absolutely because
        it is itself as small as `1e−9` nats at the smallest spread.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `readings` is under two, which cannot span the box, or if the
            engine returns a value that is not finite. The engine marks a reading its
            rule declined with NaN, and there is nothing to compare there.
    """
    cell.require_spread_index(spread_index)
    if readings < 2:
        raise ValueError(f"readings must be at least two, got {readings}")
    from cpomdp._lab.reference.gap import averaged_inference_gap
    from cpomdp._lab.reference.ladder import PLUG_IN_RUNG
    from cpomdp._lab.reference.likelihood import StateDependentNoiseLikelihood
    from cpomdp._lab.reference.quadrature import QuadratureGrid, gaussian_on

    spread = threshold.SPREADS[spread_index]
    likelihood = StateDependentNoiseLikelihood(
        [[1.0]],
        observation_noise_fn=threshold.quadratic_noise,
        observation_noise_params=(threshold.BASE_NOISE, threshold.KAPPA),
    )
    reach = threshold.DECLARED.observation_half_width * float(
        cell.predictive_spread(cell.SPREADS[spread_index])
    )
    observations = QuadratureGrid(
        lower=[threshold.RIDGE_MEAN - reach],
        upper=[threshold.RIDGE_MEAN + reach],
        counts=[readings],
    )
    prior = gaussian_on(cell.state_grid(spread), [threshold.RIDGE_MEAN], [[spread**2]])
    gap = averaged_inference_gap(
        prior, likelihood, PLUG_IN_RUNG.build(likelihood), observations
    )
    mean, covariance = prior.normalise().moments
    engine_values = [
        float(mean[0]),
        float(covariance[0, 0]),
        *(float(value) for value in gap.divergences),
    ]
    if not all(math.isfinite(value) for value in engine_values):
        raise ValueError(
            f"the engine returned a value that is not finite at spread {spread_index},"
            " so there is nothing to compare"
        )

    sums = rebuild_prior_sums(precise_spread(spread_index))
    precise_reach = observation_reach(sums.spread)

    def relative(engine_value, rebuilt) -> float:
        return float(abs(MP.mpf(float(engine_value)) - rebuilt) / abs(rebuilt))

    divergence = 0.0
    for number in range(readings):
        fraction = MP.mpf(2 * number) / (readings - 1) - 1
        rebuilt = rebuild_node_sums(
            sums, RIDGE_MEAN + fraction * precise_reach
        ).divergence
        engine_value = MP.mpf(float(gap.divergences[number]))
        divergence = max(divergence, float(abs(engine_value - rebuilt)))
    return {
        "mean": relative(mean[0], sums.mean),
        "variance": relative(covariance[0, 0], sums.variance),
        "divergence": divergence,
    }


def main() -> None:
    """Compare the rebuild with the float engine and assert they agree to roundoff."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    print("=== The sixty-digit rebuild against the float engine ===")
    for spread_index in (0, 7, len(cell.SPREADS) - 1):
        departures = engine_departure(spread_index)
        print(
            f"  sigma = {float(cell.SPREADS[spread_index]):.4f}: muhat"
            f" {departures['mean']:.1e} and shat^2 {departures['variance']:.1e}"
            f" relative, KL per node {departures['divergence']:.1e} nats"
        )
        assert max(departures.values()) < 1e-12, departures


if __name__ == "__main__":
    main()
