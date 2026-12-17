"""The exact predictive `p*` and posterior in floats, by quadrature on a fixed grid.

Steps 1.5 to 1.8 of the derivation compare bounds with the quantities they bound:
`p*(y)` on and off the real axis, averages under the exact posterior `p(x | u)`, and the
exact divergence `KL(y)`. Each is an integral over the state against a Gaussian. In
standard units that Gaussian is `φ`, and the integrand is analytic with a width of order
one, so a trapezoid sum at a step of `0.01` over forty units either side is accurate to
roundoff.

The module also holds the float forms several steps share: the noise, the observation
box's reach, the exact plug-in moments, and the five pieces of `g`.

Everything here is a float and corroborates. Nothing here is certified.
"""

import dataclasses
import math
import typing

import numpy as np

from research.discretisation_bound import cell
from research.explorations import threshold

__all__ = [
    "STANDARD_DENSITY",
    "STANDARD_NODES",
    "STANDARD_STEP",
    "Posterior",
    "density",
    "divergence",
    "log_ratio_pieces",
    "noise",
    "observation_reach",
    "plug_in_moments",
    "posterior",
]

STANDARD_NODES = np.linspace(-40.0, 40.0, 8001)
"""The quadrature nodes, in units of the Gaussian's own standard deviation."""

STANDARD_STEP = float(STANDARD_NODES[1] - STANDARD_NODES[0])
"""The spacing of `STANDARD_NODES`, `0.01`."""

STANDARD_DENSITY = np.exp(-(STANDARD_NODES**2) / 2) / math.sqrt(2 * math.pi)
"""`φ` at each node."""


@typing.overload
def noise(states: float) -> float: ...
@typing.overload
def noise(states: complex) -> complex: ...
@typing.overload
def noise(states: np.ndarray) -> np.ndarray: ...
def noise(states: complex | np.ndarray) -> complex | np.ndarray:
    """`R(x) = R₀ + κx²`, at real or complex states.

    Args:
        states: `x`, or `z = u + iv` off the real axis. One state or an array.

    Returns:
        The noise variance at each state.
    """
    return threshold.BASE_NOISE + threshold.KAPPA * states**2


def observation_reach(spread: float) -> float:
    """`9s_p`, the observation box's half-width.

    Args:
        spread: the prior spread `σ`.

    Returns:
        How far the observation box runs either side of `μ*`.
    """
    return float(cell.OBSERVATION_HALF_WIDTH) * math.sqrt(
        spread**2 + float(cell.PLUG_IN_NOISE)
    )


@typing.overload
def plug_in_moments(spread: float, reading: float) -> tuple[float, float]: ...
@typing.overload
def plug_in_moments(spread: float, reading: complex) -> tuple[complex, float]: ...
@typing.overload
def plug_in_moments(spread: float, reading: np.ndarray) -> tuple[np.ndarray, float]: ...
def plug_in_moments(
    spread: float, reading: complex | np.ndarray
) -> tuple[complex | np.ndarray, float]:
    """The exact plug-in Gaussian's mean and variance, from `(μ*, σ², R̄)`.

    The declared lattice has its own `ŝ²` and `K`, from sums and not integrals. Step
    1.6's Part B pins each to within `1e−29` of the exact one, relatively, so its
    plug-in Gaussian is this one to that order. The float engine adds its roundoff.

    Args:
        spread: the prior spread `σ`.
        reading: `y`, real or complex. One reading or an array.

    Returns:
        `m_y = μ* + K(y − μ*)` and `v = (1 − K)σ²`, with `K = σ²/(σ² + R̄)`.
    """
    gain = spread**2 / (spread**2 + float(cell.PLUG_IN_NOISE))  # K
    return (
        threshold.RIDGE_MEAN + gain * (reading - threshold.RIDGE_MEAN),
        (1 - gain) * spread**2,
    )


def log_ratio_pieces(
    states: np.ndarray,
    reading: complex | np.ndarray,
    mean: complex | np.ndarray,
    variance: float,
    spread: float,
) -> dict[str, np.ndarray]:
    """Step 1.5's five pieces of `g = log q − log π − log N(y; ·, R)`.

    Args:
        states: `x`, or `z = u + iv` off the real axis.
        reading: `y`. An array of readings has to broadcast against `states`.
        mean: the plug-in Gaussian's mean, `m_q`, one for each reading.
        variance: its variance, `v_q`.
        spread: the prior spread `σ`.

    Returns:
        `G1` to `G5` at each state, under the names `constant`, `posterior`, `prior`,
        `log_noise` and `likelihood`. `G2` carries its minus sign, so the pieces sum to
        `g`. Each is a float or complex array, whatever dtype `states` has.
    """
    variance_at = noise(states)
    constant = math.log(2 * math.pi * spread**2 / variance) / 2  # G1
    return {
        "constant": np.full(
            np.shape(states), constant, dtype=np.result_type(states, float)
        ),
        "posterior": -((states - mean) ** 2) / (2 * variance),
        "prior": (states - threshold.RIDGE_MEAN) ** 2 / (2 * spread**2),
        "log_noise": np.log(variance_at) / 2,
        "likelihood": (reading - states) ** 2 / (2 * variance_at),
    }


def density(spread: float, reading: complex) -> complex:
    """`p*(y) = ∫π(x) N(y; x, R(x)) dx`, at a real or a complex reading.

    Args:
        spread: the prior spread `σ`.
        reading: `y`, or `u + iη` off the real axis.

    Returns:
        The predictive density. Its imaginary part is zero at a real reading.
    """
    states = threshold.RIDGE_MEAN + spread * STANDARD_NODES
    variance_at = noise(states)
    likelihood = np.exp(-((reading - states) ** 2) / (2 * variance_at)) / np.sqrt(
        2 * math.pi * variance_at
    )
    return complex(np.sum(STANDARD_DENSITY * likelihood) * STANDARD_STEP)


@dataclasses.dataclass(frozen=True)
class Posterior:
    """The exact posterior `p(x | u)` at a real reading, on the quadrature nodes.

    Attributes:
        weights: the posterior's mass at each node. They sum to one.
        pull: `ψ(x) = (u − x)/R(x)` at each node.
        noise: `R(x)` at each node.
        log_density: `log p*(u)`.
    """

    weights: np.ndarray
    pull: np.ndarray
    noise: np.ndarray
    log_density: float

    def mean(self, values: np.ndarray) -> float:
        """The posterior average of a function given at the nodes.

        Args:
            values: the function's value at each node.

        Returns:
            `E_{x|u}[values]`.
        """
        return float(np.sum(self.weights * values))

    @property
    def pull_mean(self) -> float:
        """`ψ̄(u)`, the posterior mean of the pull."""
        return self.mean(self.pull)

    @property
    def pull_variance(self) -> float:
        """`V(u)`, the posterior variance of the pull."""
        return self.mean((self.pull - self.pull_mean) ** 2)


def posterior(spread: float, reading: float) -> Posterior:
    """The exact posterior at a real reading.

    The weights are built from the log of the integrand and its peak is taken out
    before exponentiating, so a reading at the box's edge does not underflow.

    Args:
        spread: the prior spread `σ`.
        reading: `u`, real.

    Returns:
        The posterior on the quadrature nodes.
    """
    states = threshold.RIDGE_MEAN + spread * STANDARD_NODES
    variance_at = noise(states)
    log_weight = (
        -(STANDARD_NODES**2) / 2
        - np.log(variance_at) / 2
        - (reading - states) ** 2 / (2 * variance_at)
    )
    peak = float(log_weight.max())
    weight = np.exp(log_weight - peak)
    total = float(weight.sum())
    return Posterior(
        weights=weight / total,
        pull=(reading - states) / variance_at,
        noise=variance_at,
        log_density=peak + math.log(total * STANDARD_STEP) - math.log(2 * math.pi),
    )


def divergence(spread: float, reading: float) -> float:
    """`KL(y)` between the exact plug-in Gaussian `q_y` and the exact posterior.

    `KL(y) = E_τ[g(m_y + √v·τ)] + log p*(y)`, with `τ` standard normal and `g` the
    five pieces of step 1.5 at the exact plug-in moments.

    Args:
        spread: the prior spread `σ`.
        reading: `y`, real.

    Returns:
        The divergence, in nats.
    """
    mean, variance = plug_in_moments(spread, reading)
    states = mean + math.sqrt(variance) * STANDARD_NODES
    pieces = log_ratio_pieces(states, reading, mean, variance, spread)
    average = float(
        np.sum(STANDARD_DENSITY * sum(pieces.values())).real * STANDARD_STEP
    )
    return average + math.log(density(spread, reading).real)
