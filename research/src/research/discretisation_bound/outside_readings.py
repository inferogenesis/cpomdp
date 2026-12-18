"""Pages 30 to 36 of the derivation: readings outside the observation box (step 1.7).

The engine averages over readings with `|y − μ*| ≤ 9s_p` and drops the rest. Two
quantities bound what is dropped: the probability a reading lands outside,
`P_out = P(W > w₀)`, and the tail second moment `M₂ = E[W²·1{W > w₀}]`, with
`W = |Y − μ*|` and `w₀ = 9s_p`. The predictive `p*` is a mixture of Gaussians whose
noise grows away from `μ*`, so its tail is heavier than any one Gaussian's. The notes
sort the states into shells of width `0.25σ` and bound each shell by its worst state.
Run::

    uv run --no-sync python -m research.discretisation_bound.outside_readings

What is checked, in the notes' order:

1. **Part A.** `P_out` as an integral over states equals the integral of `p*` over the
   readings outside the box, by quadrature both ways.
2. **Part B, one state in shell `j`.** The noise cap, the event inclusion and the
   squared-distance bound on seeded samples. The `m_j` expansion by integration. The
   two tail moments it uses are step 1.6's `L2b` and `L2c`, which are asserted again.
3. **Part C, adding the shells.** The conditional second moment, the `3 + 1.2σ²t²`
   line as an identity with a square for a remainder, the integral past the last
   shell, and the shell counts.
4. **Part D, the numbers.** The bound and the quadrature at all fifteen spreads, the
   page's table, shell 17 by its own arithmetic, the single split the shells are
   compared with, and the integral of `p*·KL` the engine drops.

The quadrature is adaptive and not certified. The notes say the same of their "true"
column. The shell bound is closed form in `erfc`, so its value does not rest on it.
"""

import dataclasses
import functools
import itertools
import math
import random
import typing

import mpmath
import sympy
from scipy.integrate import quad

from research.discretisation_bound import (
    cell,
    lattice_sums,
    predictive,
    prior_tails,
    symbolic,
)
from research.discretisation_bound.lattice_sums import MP
from research.explorations import threshold

__all__ = [
    "LAST_EDGE_CAP",
    "MOMENT_LINE_CONSTANT",
    "MOMENT_LINE_QUADRATIC",
    "PAGE_TABLE",
    "QUADRATURE_DIGITS",
    "SHELL_WIDTH",
    "OutsideMoments",
    "Shell",
    "SplitRatio",
    "beyond_last_shell_residual",
    "bounds",
    "conditional_second_moment_residual",
    "dropped_divergence",
    "full_count_threshold",
    "heaviest_shell",
    "main",
    "moments_over_readings",
    "moments_over_states",
    "noise_cap_residual",
    "page_bounds_rounding_down",
    "sampled_inclusions",
    "shell_second_moment_residual",
    "shell_share",
    "shells",
    "single_split_ratio",
    "single_split_ratios",
]

SHELL_WIDTH = sympy.Rational(1, 4)
"""`Δ`, the shell width in prior widths."""

LAST_EDGE_CAP = 40
"""The last shell edge `ℓ_J` is at most this many prior widths."""

MOMENT_LINE_CONSTANT = sympy.Integer(3)
"""The `3` of Part C's line, `(x − μ*)² + R(x) ≤ 3 + 1.2σ²t²`."""

MOMENT_LINE_QUADRATIC = sympy.Rational(6, 5)
"""The `1.2` of the same line. The squared offset is `σ²t²` and the noise's cap adds
`0.2σ²t²`."""

QUADRATURE_DIGITS = 25
"""The precision the integrals over states are taken at, for speed."""

_STATE_CUTS = (-40, -20, -10, -6, -3, 0, 3, 6, 10, 20, 40)
"""Break points for the integrals over states, in prior widths."""


class OutsideMoments(typing.NamedTuple):
    """What the readings outside the observation box carry, or a bound on it.

    Attributes:
        probability: `P_out = P(W > w₀)`.
        second_moment: `M₂ = E[W²·1{W > w₀}]`.
    """

    probability: mpmath.mpf | float
    second_moment: mpmath.mpf | float


class SplitRatio(typing.NamedTuple):
    """A single-split bound on `P_out`, against the quadrature.

    Attributes:
        split: `L`, where the states are split, in prior widths.
        ratio: the bound at that split over the quadrature's `P_out`.
    """

    split: float
    ratio: float


PAGE_TABLE = {
    0: {
        "bound": OutsideMoments(2.47e-19, 4.10e-17),
        "true": OutsideMoments(2.26e-19, 3.75e-17),
    },
    6: {
        "bound": OutsideMoments(5.21e-19, 8.65e-17),
        "true": OutsideMoments(2.62e-19, 4.35e-17),
    },
    9: {
        "bound": OutsideMoments(4.74e-18, 7.93e-16),
        "true": OutsideMoments(1.03e-18, 1.72e-16),
    },
    11: {
        "bound": OutsideMoments(4.81e-16, 8.28e-14),
        "true": OutsideMoments(7.74e-17, 1.33e-14),
    },
    13: {
        "bound": OutsideMoments(1.31e-12, 2.49e-10),
        "true": OutsideMoments(1.88e-13, 3.58e-11),
    },
    14: {
        "bound": OutsideMoments(7.59e-11, 1.62e-8),
        "true": OutsideMoments(1.07e-11, 2.29e-9),
    },
}
"""Part D's table by spread index: the shell bound, and the page's "true" column."""


@dataclasses.dataclass(frozen=True)
class Shell:
    """One shell of states, and what Part B charges every state in it.

    Attributes:
        index: `j`, from 1.
        edge: `ℓ_j = jΔ`, the shell's outer edge in prior widths.
        mass: `π_j`, the prior mass of the shell.
        noise_cap: `R_j`, the largest noise variance in the shell.
        gap: `g_j`, what the noise has to cover from the shell, in noise widths.
        probability: `p_j = 2Φ̄(g_j)`.
        second_moment: `m_j`.
    """

    index: int
    edge: mpmath.mpf
    mass: mpmath.mpf
    noise_cap: mpmath.mpf
    gap: mpmath.mpf
    probability: mpmath.mpf
    second_moment: mpmath.mpf

    @property
    def probability_term(self) -> mpmath.mpf:
        """`π_j·p_j`, the shell's term in the bound on `P_out`."""
        return self.mass * self.probability


def _tail_second_moment(
    offset: mpmath.mpf, deviation: mpmath.mpf, gap: mpmath.mpf
) -> mpmath.mpf:
    """`E[(offset + deviation·Z)²·1{Z > gap}]`, from the three Gaussian tail moments."""
    tail = lattice_sums.upper_tail(gap)
    density = lattice_sums.standard_normal(gap)
    return (
        offset**2 * tail
        + 2 * offset * deviation * density
        + deviation**2 * (gap * density + tail)
    )


@functools.cache
def shells(spread_index: int) -> tuple[Shell, ...]:
    """Parts B and C: the shells at one spread.

    `ℓ_J` is the largest multiple of `Δ` that is at most 40 and keeps `ℓ_Jσ < w₀`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The shells, innermost first.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    spread = lattice_sums.precise_spread(spread_index)
    half_width = lattice_sums.observation_reach(spread)  # w₀
    width = lattice_sums.to_precise(SHELL_WIDTH)
    count = int(LAST_EDGE_CAP / SHELL_WIDTH)
    while count * width * spread >= half_width:
        count -= 1
    built = []
    for number in range(1, count + 1):
        edge = number * width  # ℓ_j
        offset = edge * spread  # ℓ_jσ
        noise_cap = lattice_sums.noise(lattice_sums.RIDGE_MEAN + offset)  # R_j
        deviation = MP.sqrt(noise_cap)
        gap = (half_width - offset) / deviation  # g_j
        built.append(
            Shell(
                index=number,
                edge=edge,
                mass=2
                * (
                    lattice_sums.upper_tail(edge - width)
                    - lattice_sums.upper_tail(edge)
                ),
                noise_cap=noise_cap,
                gap=gap,
                probability=2 * lattice_sums.upper_tail(gap),
                second_moment=2 * _tail_second_moment(offset, deviation, gap),
            )
        )
    return tuple(built)


def bounds(spread_index: int) -> OutsideMoments:
    """Part C: the shell bounds on `P_out` and `M₂`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The bound on each.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    spread = lattice_sums.precise_spread(spread_index)
    built = shells(spread_index)
    last = built[-1].edge  # ℓ_J
    beyond = lattice_sums.upper_tail(last)
    past_last_shell = 2 * (
        lattice_sums.to_precise(MOMENT_LINE_CONSTANT) * beyond
        + lattice_sums.to_precise(MOMENT_LINE_QUADRATIC)
        * spread**2
        * (last * lattice_sums.standard_normal(last) + beyond)
    )
    return OutsideMoments(
        probability=MP.fsum(shell.probability_term for shell in built) + 2 * beyond,
        second_moment=MP.fsum(shell.mass * shell.second_moment for shell in built)
        + past_last_shell,
    )


def _state_integrands(spread_index: int):
    """The integrands of `P_out` and of `M₂` over the prior, at a position `t`."""
    spread = lattice_sums.precise_spread(spread_index)
    half_width = lattice_sums.observation_reach(spread)  # w₀

    def offset_and_deviation(point):
        offset = spread * point  # x − μ*
        return offset, MP.sqrt(lattice_sums.noise(lattice_sums.RIDGE_MEAN + offset))

    def probability(point):
        offset, deviation = offset_and_deviation(point)
        return lattice_sums.standard_normal(point) * (
            lattice_sums.upper_tail((half_width - offset) / deviation)
            + lattice_sums.upper_tail((half_width + offset) / deviation)
        )

    def second_moment(point):
        offset, deviation = offset_and_deviation(point)
        above = _tail_second_moment(
            offset, deviation, (half_width - offset) / deviation
        )
        below = _tail_second_moment(
            -offset, deviation, (half_width + offset) / deviation
        )
        return lattice_sums.standard_normal(point) * (above + below)

    return probability, second_moment


@functools.cache
def moments_over_states(spread_index: int) -> OutsideMoments:
    """Part A's two integrals over states, by adaptive quadrature.

    Given the state, the reading is Gaussian, so each conditional expectation is closed
    form in `erfc` and only the integral over the prior is numerical.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        `P_out` and `M₂`. Accurate numbers, not certified ones.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    integrands = _state_integrands(spread_index)
    # mpmath integrates to an absolute tolerance and these integrals are as small as
    # 2e-19. Each integrand is divided by its shell bound, which is within a factor
    # of about seven of the integral, so the quadrature works on a number near one.
    scales = bounds(spread_index)
    with MP.workdps(QUADRATURE_DIGITS):
        cuts = [-MP.inf, *_STATE_CUTS, MP.inf]
        return OutsideMoments(
            *(
                scale * MP.quad(lambda point, f=integrand, c=scale: f(point) / c, cuts)
                for integrand, scale in zip(integrands, scales, strict=True)
            )
        )


def shell_share(spread_index: int, shell: Shell) -> mpmath.mpf:
    """The part of `P_out` that comes from the states in one shell, by quadrature.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        shell: the shell, one of `shells(spread_index)`.

    Returns:
        The integral of `P_out`'s integrand over both halves of the shell.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if the shell is not one of that spread's.
    """
    cell.require_spread_index(spread_index)
    if shell not in shells(spread_index):
        raise ValueError(
            f"shell {shell.index} is not one of the shells at spread {spread_index}"
        )
    probability, _ = _state_integrands(spread_index)
    inner = shell.edge - lattice_sums.to_precise(SHELL_WIDTH)
    scale = shell.probability_term  # the shell's bound, so the integrand is near one

    def scaled(point: mpmath.mpf) -> mpmath.mpf:
        return probability(point) / scale

    with MP.workdps(QUADRATURE_DIGITS):
        return scale * (
            MP.quad(scaled, [inner, shell.edge])
            + MP.quad(scaled, [-shell.edge, -inner])
        )


def heaviest_shell(spread_index: int) -> Shell:
    """Part D: the shell with the largest term in the bound on `P_out`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The shell whose `π_j·p_j` is largest.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
    """
    cell.require_spread_index(spread_index)
    return max(shells(spread_index), key=lambda shell: shell.probability_term)


def _outside(spread: float, integrand) -> tuple[float, float]:
    """`∫ integrand(y) dy` above the box and below it, separately.

    Each side stops 60 past the box's edge. At the largest spread `p*` has fallen
    from `3e−11` at the edge to under `1e−90` there, so the cut leaves out nothing
    the integral can show.
    """
    half_width = predictive.observation_reach(spread)  # w₀
    sides = []
    for sign in (1.0, -1.0):
        total = 0.0
        edges = (0.0, 1.0, 3.0, 8.0, 20.0, 60.0)
        for start, stop in itertools.pairwise(edges):
            value, _ = quad(
                lambda distance, sign=sign: integrand(
                    threshold.RIDGE_MEAN + sign * (half_width + distance)
                ),
                start,
                stop,
                epsabs=0.0,
                epsrel=1e-10,
                limit=200,
            )
            total += value
        sides.append(total)
    return sides[0], sides[1]


def moments_over_readings(spread: float) -> OutsideMoments:
    """Part A: the same two quantities, integrating `p*` over the readings outside.

    Args:
        spread: the prior spread `σ`.

    Returns:
        `∫p*(y) dy` and `∫p*(y)(y − μ*)² dy` over the readings outside the box.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")

    def density(observation):
        return predictive.density(spread, observation).real

    return OutsideMoments(
        probability=sum(_outside(spread, density)),
        second_moment=sum(
            _outside(
                spread,
                lambda observation: (
                    density(observation) * (observation - threshold.RIDGE_MEAN) ** 2
                ),
            )
        ),
    )


def dropped_divergence(spread: float) -> tuple[float, float]:
    """Part D: `∫p*(y)·KL(y) dy` over the readings outside the box.

    Args:
        spread: the prior spread `σ`.

    Returns:
        The part above the box, then the part below it.

    Raises:
        ValueError: if `spread` is zero or negative.
    """
    cell.require_positive(spread, "the prior spread")
    return _outside(
        spread,
        lambda observation: (
            predictive.density(spread, observation).real
            * predictive.divergence(spread, observation)
        ),
    )


def shell_second_moment_residual() -> sympy.Expr:
    """Part B: `m_j` against `2∫_g^∞ (ℓσ + √R·z)²φ(z) dz`.

    Returns:
        The residual, simplified. It is zero.
    """
    draw, gap, offset, deviation = sympy.symbols("z g a b", positive=True)
    at_gap = symbolic.standard_normal(gap)
    tail = symbolic.upper_tail(gap)
    direct = 2 * sympy.integrate(
        (offset + deviation * draw) ** 2 * symbolic.standard_normal(draw),
        (draw, gap, sympy.oo),
    )
    claimed = 2 * (
        offset**2 * tail
        + 2 * offset * deviation * at_gap
        + deviation**2 * (gap * at_gap + tail)
    )
    return sympy.simplify((direct - claimed).rewrite(sympy.erf))


def conditional_second_moment_residual() -> sympy.Expr:
    """Part C: `E[(Y − μ*)² | x] − ((x − μ*)² + R(x))`, with `Y = x + √R·Z`.

    Returns:
        The residual, simplified. It is zero.
    """
    draw = sympy.Symbol("z", real=True)
    offset, deviation = sympy.symbols("a b", positive=True)
    moment = sympy.integrate(
        (offset + deviation * draw) ** 2 * symbolic.standard_normal(draw),
        (draw, -sympy.oo, sympy.oo),
    )
    return sympy.simplify(moment - (offset**2 + deviation**2))


def noise_cap_residual() -> sympy.Expr:
    """Part C: `3 + 0.2σ²t² − R(μ* + σt) − κ(μ* − σt)²`.

    The remainder is a square, so `R(x) ≤ 3 + 0.2σ²t²` at every state, and
    `(x − μ*)² + R(x) ≤ 3 + 1.2σ²t²`.

    Returns:
        The residual, expanded. It is zero.
    """
    spread = sympy.Symbol("sigma", positive=True)
    point = sympy.Symbol("t", real=True)
    return sympy.expand(
        MOMENT_LINE_CONSTANT
        + (MOMENT_LINE_QUADRATIC - 1) * spread**2 * point**2
        - cell.observation_noise(cell.RIDGE_MEAN + spread * point)
        - cell.CURVATURE * (cell.RIDGE_MEAN - spread * point) ** 2
    )


def beyond_last_shell_residual() -> sympy.Expr:
    """Part C: `∫_{|t| > ℓ} (3 + 1.2σ²t²)φ dt` against the notes' closed form.

    Returns:
        The residual, simplified. It is zero.
    """
    point, last, spread = sympy.symbols("t ell sigma", positive=True)
    direct = 2 * sympy.integrate(
        (MOMENT_LINE_CONSTANT + MOMENT_LINE_QUADRATIC * spread**2 * point**2)
        * symbolic.standard_normal(point),
        (point, last, sympy.oo),
    )
    tail = symbolic.upper_tail(last)
    claimed = 2 * (
        MOMENT_LINE_CONSTANT * tail
        + MOMENT_LINE_QUADRATIC
        * spread**2
        * (last * symbolic.standard_normal(last) + tail)
    )
    return sympy.simplify((direct - claimed).rewrite(sympy.erf))


def full_count_threshold() -> sympy.Expr:
    """Part C: the spread below which every shell out to `ℓ = 40` fits in the box.

    `40σ < 9s_p` is `1600σ² < 81(σ² + R̄)`.

    Returns:
        `√(162/1519)`.
    """
    reach = cell.OBSERVATION_HALF_WIDTH**2
    return sympy.sqrt(reach * cell.PLUG_IN_NOISE / (LAST_EDGE_CAP**2 - reach))


def sampled_inclusions(
    spread_index: int, count: int, seed: int
) -> tuple[dict[str, int], int]:
    """Part B's three per-state claims, on seeded samples.

    Each sample draws a shell, a state inside it and a noise draw. The draw is spread
    four times wider than a standard normal, so readings outside the box are common
    enough to exercise the inclusion.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        count: how many samples.
        seed: the generator's seed.

    Returns:
        How many samples broke each claim, by name: `noise_cap` for `R(x) ≤ R_j`,
        `event_inclusion` for a reading outside the box needing `|Z| > g_j`, and
        `squared_distance` for `(Y − μ*)² ≤ (ℓ_jσ + √R_j·|Z|)²`. Then how many samples
        landed outside the box.

    Raises:
        IndexError: if `spread_index` is not one of the declared spreads'.
        ValueError: if `count` is under one. No sample breaks a claim, which would
            read as every claim holding.
    """
    cell.require_spread_index(spread_index)
    if count < 1:
        raise ValueError(f"count has to be at least one sample, got {count}")
    generator = random.Random(seed)
    spread = threshold.SPREADS[spread_index]
    half_width = predictive.observation_reach(spread)  # w₀
    built = shells(spread_index)
    broken = {"noise_cap": 0, "event_inclusion": 0, "squared_distance": 0}
    outside = 0
    for _ in range(count):
        shell = generator.choice(built)
        edge = float(shell.edge)
        inner = edge - float(SHELL_WIDTH)
        distance = generator.uniform(inner, edge) * generator.choice((-1.0, 1.0))
        offset = distance * spread  # x − μ*
        draw = generator.gauss(0.0, 4.0)  # Z
        noise = float(predictive.noise(threshold.RIDGE_MEAN + offset))
        noise_cap = float(shell.noise_cap)
        reading_offset = offset + math.sqrt(noise) * draw  # Y − μ*
        broken["noise_cap"] += noise > noise_cap
        if abs(reading_offset) > half_width:
            outside += 1
            broken["event_inclusion"] += abs(draw) <= float(shell.gap)
        cap = (edge * spread + math.sqrt(noise_cap) * abs(draw)) ** 2
        broken["squared_distance"] += reading_offset**2 > cap
    return broken, outside


def _single_split_bounds(spread: mpmath.mpf):
    """The two single-split bounds on `P_out`, as functions of the split `L`."""
    half_width = lattice_sums.observation_reach(spread)  # w₀

    def one_shell(split):
        noise_cap = lattice_sums.noise(lattice_sums.RIDGE_MEAN + split * spread)
        gap = (half_width - split * spread) / MP.sqrt(noise_cap)
        prior_tail = 2 * lattice_sums.upper_tail(split)
        return (1 - prior_tail) * 2 * lattice_sums.upper_tail(gap) + prior_tail

    def noise_cap_only(split):
        noise_cap = lattice_sums.noise(lattice_sums.RIDGE_MEAN + split * spread)
        return 2 * lattice_sums.upper_tail(
            half_width / MP.sqrt(spread**2 + noise_cap)
        ) + 2 * lattice_sums.upper_tail(split)

    return {"one_shell": one_shell, "noise_cap_only": noise_cap_only}


def single_split_ratios() -> dict[str, SplitRatio]:
    """Part D: a single split at `Lσ`, two ways, against the quadrature at `σ = 0.7`.

    States past `Lσ` are charged probability one either way. Inside, the first way is
    the shell bound with one shell: every state gets the worst offset and the worst
    noise. The second caps only the noise at `R(μ* + Lσ)` and keeps the offset's own
    Gaussian spread, so the reading is `N(μ*, σ² + R_L)`.

    Returns:
        For each way, the best `L` on a grid of `0.005` from 1 to 19.995, and the bound
        there over the quadrature's `P_out`.
    """
    last_index = len(cell.SPREADS) - 1
    exact = moments_over_states(last_index).probability
    splits = [MP.mpf(step) / 200 for step in range(200, 4000)]
    ratios = {}
    for name, bound in _single_split_bounds(
        lattice_sums.precise_spread(last_index)
    ).items():
        value, split = min((bound(split), split) for split in splits)
        ratios[name] = SplitRatio(split=float(split), ratio=float(value / exact))
    return ratios


def single_split_ratio(name: str, split: sympy.Rational) -> float:
    """Part D: one of the single-split bounds at a given `L`, over the quadrature.

    Args:
        name: `"one_shell"` or `"noise_cap_only"`.
        split: `L`, exact and positive.

    Returns:
        The bound at that split over the quadrature's `P_out`, at `σ = 0.7`.

    Raises:
        ValueError: if `split` is not positive. The states are split at `|t| = L`.
    """
    cell.require_positive(split, "the split L")
    last_index = len(cell.SPREADS) - 1
    bound = _single_split_bounds(lattice_sums.precise_spread(last_index))[name]
    return float(
        bound(lattice_sums.to_precise(split))
        / moments_over_states(last_index).probability
    )


def page_bounds_rounding_down() -> list[tuple[int, str]]:
    """Part D: which of the page's twelve bound figures sit below the bound.

    A bound has to round up. A figure below the value it rounds is not a bound.

    Returns:
        The `(spread index, field)` of each such figure in `PAGE_TABLE`, in order.
    """
    return [
        (spread_index, field)
        for spread_index, row in PAGE_TABLE.items()
        for field in OutsideMoments._fields
        if getattr(row["bound"], field) < getattr(bounds(spread_index), field)
    ]


def _three_figures(value: mpmath.mpf | float) -> float:
    return float(f"{float(value):.3g}")


def main() -> None:
    """Check pages 30 to 36 and assert each claim."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    last_index = len(cell.SPREADS) - 1
    largest_label = f"{float(cell.LARGEST_SPREAD):g}"

    print("=== Part A: both quantities as integrals over states ===")
    for spread_index in (0, 11, last_index):
        over_states = moments_over_states(spread_index)
        spread = threshold.SPREADS[spread_index]
        over_readings = moments_over_readings(spread)
        print(
            f"  sigma = {spread:.4f}: P_out = {float(over_states.probability):.6e}"
            f" over states, {over_readings.probability:.6e} over readings. M_2 ="
            f" {float(over_states.second_moment):.6e} and"
            f" {over_readings.second_moment:.6e}"
        )
        for by_state, by_reading in zip(over_states, over_readings, strict=True):
            assert math.isclose(float(by_state), by_reading, rel_tol=1e-9)
    gaussian = float(
        2
        * lattice_sums.upper_tail(lattice_sums.to_precise(cell.OBSERVATION_HALF_WIDTH))
    )
    exact_largest = float(moments_over_states(last_index).probability)
    print(
        f"  one Gaussian of spread s_p puts {gaussian:.3e} outside. The truth at"
        f" {largest_label}"
        f" is {exact_largest:.3e}, {exact_largest / gaussian:.2e} times"
    )
    assert f"{gaussian:.1e}" == "2.3e-19"
    assert f"{exact_largest:.4e}" == "1.0708e-11"
    assert 4e7 < exact_largest / gaussian < 5e7

    print("\n=== Part B: one state in shell j ===")
    assert prior_tails.tail_moment_residuals() == (0, 0)
    assert shell_second_moment_residual() == 0
    print("  the tail moments (step 1.6's L2b and L2c) and the m_j expansion")
    samples = 0
    landed = 0
    for spread_index in (0, 8, 12, last_index):
        broken, outside = sampled_inclusions(spread_index, 4000, seed=spread_index)
        assert not any(broken.values()), (spread_index, broken)
        samples += 4000
        landed += outside
    print(
        f"  noise cap, event inclusion and squared distance hold on {samples} samples,"
        f" {landed} of them outside the box"
    )
    assert samples == 16000
    assert landed > 100

    print("\n=== Part C: adding the shells ===")
    assert conditional_second_moment_residual() == 0
    assert noise_cap_residual() == 0
    assert beyond_last_shell_residual() == 0
    # R(mu* + s t) <= R0 + 2 kappa mu*^2 + 2 kappa s^2 t^2, which is the line's 3 and,
    # with the squared offset added, its 1.2.
    assert (
        cell.BASE_NOISE + 2 * cell.CURVATURE * cell.RIDGE_MEAN**2
        == MOMENT_LINE_CONSTANT
    )
    assert 1 + 2 * cell.CURVATURE == MOMENT_LINE_QUADRATIC
    print("  R(x) <= 3 + 0.2 s^2 t^2, with a square for the remainder")
    counts = [len(shells(spread_index)) for spread_index in range(len(cell.SPREADS))]
    print(f"  shells per spread: {counts}")
    assert counts == [160] * 12 + [151, 109, 81]
    assert shells(last_index)[-1].edge == lattice_sums.to_precise("20.25")
    assert shells(12)[-1].edge == lattice_sums.to_precise("37.75")
    threshold_spread = full_count_threshold()
    assert threshold_spread == sympy.sqrt(sympy.Rational(162, 1519))
    print(
        f"  {counts[0]} shells needs sigma < {float(threshold_spread):.4f}, not 0.35."
        f" The spread {float(cell.SPREADS[12]):.4f} has {counts[12]}"
    )
    assert cell.SPREADS[11] < threshold_spread < cell.SPREADS[12]

    print("\n=== Part D: the numbers ===")
    print(
        f"  {'sigma':<9}{'P_out bound':>13}{'quadrature':>13}{'M_2 bound':>13}"
        f"{'quadrature':>13}{'ratio':>7}"
    )
    ratios = []
    for spread_index in range(len(cell.SPREADS)):
        bound = bounds(spread_index)
        exact = moments_over_states(spread_index)
        assert bound.probability >= exact.probability
        assert bound.second_moment >= exact.second_moment
        ratios += [
            float(bound.probability / exact.probability),
            float(bound.second_moment / exact.second_moment),
        ]
        print(
            f"  {float(cell.SPREADS[spread_index]):<9.4f}"
            f"{float(bound.probability):>13.5e}{float(exact.probability):>13.5e}"
            f"{float(bound.second_moment):>13.5e}{float(exact.second_moment):>13.5e}"
            f"{ratios[-2]:>7.3f}"
        )
        if spread_index in PAGE_TABLE:
            page = PAGE_TABLE[spread_index]
            for drafted, value in zip(
                (*page["bound"], *page["true"]), (*bound, *exact), strict=True
            ):
                assert math.isclose(drafted, float(value), rel_tol=3e-3), (
                    spread_index,
                    page,
                )
    rounding_down = page_bounds_rounding_down()
    print(
        f"  bound over quadrature: {min(ratios):.3f} to {max(ratios):.3f}."
        f" {len(rounding_down)} of the page's twelve bound figures round down"
    )
    assert 1.09 < min(ratios) < 1.1
    assert 7.0 < max(ratios) < 7.1
    assert len(rounding_down) == 7
    assert float(bounds(last_index).probability) >= cell.MEASURED_BOX_DEFICIT
    assert f"{exact_largest:.1e}" == f"{cell.MEASURED_BOX_DEFICIT:.1e}"
    assert exact_largest < cell.MEASURED_BOX_DEFICIT

    heaviest = heaviest_shell(last_index)
    print(
        f"  the largest term at {largest_label} is shell {heaviest.index}, edge"
        f" {float(heaviest.edge):g}: pi = {float(heaviest.mass):.4e}, R ="
        f" {float(heaviest.noise_cap):.4f}, g = {float(heaviest.gap):.4f}, p ="
        f" {float(heaviest.probability):.4e}, product ="
        f" {float(heaviest.probability_term):.4e}"
    )
    assert heaviest.index == 17
    assert _three_figures(lattice_sums.upper_tail(MP.mpf(4))) == 3.17e-5
    assert _three_figures(lattice_sums.upper_tail(heaviest.edge)) == 1.07e-5
    assert _three_figures(heaviest.mass) == 4.20e-5
    assert f"{float(heaviest.noise_cap):.3f}" == "4.767"
    half_width = lattice_sums.observation_reach(lattice_sums.precise_spread(last_index))
    assert f"{float(half_width):.3f}" == "14.202"
    assert f"{float(heaviest.gap):.3f}" == "5.142"
    assert _three_figures(lattice_sums.upper_tail(heaviest.gap)) == 1.36e-7
    assert _three_figures(heaviest.probability) == 2.72e-7
    assert _three_figures(heaviest.probability_term) == 1.14e-11
    in_shell = float(shell_share(last_index, heaviest))
    print(f"  that term is a bound. Shell 17's own share of P_out is {in_shell:.3e}")
    assert 1.5e-12 < in_shell < 1.7e-12

    split = single_split_ratios()
    for name, (best, ratio) in split.items():
        print(f"  single split, {name}: best L = {best:g}, {ratio:.4g} times the truth")
    assert 3.5e5 < split["one_shell"].ratio < 3.7e5
    assert 4.1e3 < split["noise_cap_only"].ratio < 4.3e3
    page_split = single_split_ratio("noise_cap_only", sympy.Rational(58, 10))
    print(f"  noise_cap_only at L = 5.8: {page_split:.1f} times, the page's 4500")
    assert f"{page_split:.0f}" == "4500"

    spread = threshold.SPREADS[last_index]
    above, below = dropped_divergence(spread)
    print(
        f"  the dropped integral of p* KL at {largest_label}: {above:.4e} above the"
        " box,"
        f" {below:.1e} below. Measured: {cell.MEASURED_ERROR:g}"
    )
    assert 1.8e-12 < above + below < 2.0e-12
    assert below < 1e-5 * above
    edge_divergence = predictive.divergence(
        spread, threshold.RIDGE_MEAN + predictive.observation_reach(spread)
    )
    print(f"  KL at the box's upper edge is {edge_divergence:.3f} nats")
    assert f"{edge_divergence:.2f}" == "0.18"


if __name__ == "__main__":
    main()
