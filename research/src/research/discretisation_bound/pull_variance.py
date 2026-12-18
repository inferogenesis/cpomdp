"""Page 42 of the derivation: the certified grid values behind Lemma 3 (step 1.8, D4).

Lemma 3 keeps `p*` away from zero on a rectangle around the observation box. Its
argument needs `V(u) ≤ 10` at every real reading `u` in the rectangle, where `V` is the
variance of the reading's pull `ψ(x) = (u − x)/R(x)` under the exact posterior
`p(x | u)`. The notes get that in two parts. Ball arithmetic certifies `V` at points
`0.04` apart, and a bound on `|V′|` covers the gaps. This module is the first part.
Run::

    uv run --no-sync python -m research.discretisation_bound.pull_variance

With `x = μ* + σt`,

    V = I₂/I₀ − (I₁/I₀)²,      I_k = ∫ e^{−t²/2} R(x)^{−½} e^{−(u−x)²/2R(x)} ψ(x)^k dt.

What makes the values certified:

- **The integrals over `|t| ≤ 16`** come from Arb's rigorous integrator, through
  python-flint. It returns a ball that contains the integral, provided the integrand
  says where it stops being analytic. The only branch cut is the square root's, and
  `rsqrt` is called with the integrator's `analytic` flag.
- **The rest of the line** is bounded by hand. The weight is at most `e^{−t²/2}`,
  since `R ≥ 1` and the likelihood's exponent is never positive, and
  `|ψ| ≤ |u| + 1/(2√κ)`. So the part of `I_k` past `|t| = 16` is at most
  `√(2π)·erfc(16/√2)·(|u| + 1/(2√κ))^k`, which is added to each ball's radius.
- **Every later operation is on balls**, so `V`'s ball contains the true `V`.

All fifteen spreads take longer than the suite's slow threshold. `observation_grid`
holds the rest of the lemma.
"""

import dataclasses

import flint
import sympy

from research.discretisation_bound import cell, observation_grid

__all__ = [
    "KEPT_WIDTHS",
    "PRECISION",
    "Certificate",
    "certified_readings",
    "certify",
    "enclosure",
    "main",
]

PRECISION = 64
"""The working precision of the ball arithmetic, in bits."""

KEPT_WIDTHS = 16
"""The prior widths either side of `μ*` that the rigorous integrator covers."""


def _ball(rational: sympy.Expr) -> flint.arb:
    """An exact SymPy rational as a ball."""
    numerator, denominator = sympy.fraction(rational)
    return flint.arb(int(numerator)) / int(denominator)


def _spread(spread_index: int) -> flint.arb:
    """The declared spread `0.005 · 140^(spread_index/14)`, as a ball.

    Most of the fifteen are irrational, so the ball is built from the two rational
    ends of the declared range and the exponent. The formula would give a number at
    any index, so one outside the fifteen is refused.
    """
    cell.require_spread_index(spread_index)
    last_index = len(cell.SPREADS) - 1
    smallest, largest = cell.SPREADS[0], cell.SPREADS[last_index]
    return _ball(smallest) * _ball(largest / smallest) ** (
        flint.arb(spread_index) / last_index
    )


def _ridge_mean() -> flint.arb:
    """`μ* = √(R₀/κ)`, as a ball."""
    return (_ball(cell.BASE_NOISE) / _ball(cell.CURVATURE)).sqrt()


def certified_readings(spread_index: int) -> list[flint.arb]:
    """The readings `V` is certified at, for one spread.

    The rectangle's real range is `μ* ± (9s_p + 0.4)`. The points start one step below
    its lower end and run in steps of `0.04` to the first point at or past its upper
    end, and then one more. So every reading in the range is within `0.02` of a point.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The readings, in order.

    Raises:
        IndexError: if `spread_index` is not one of the fifteen.
        ArithmeticError: if the number of steps cannot be decided at this precision.
    """
    with flint.ctx.workprec(PRECISION):
        spread = _spread(spread_index)
        predictive_spread = (spread * spread + _ball(cell.PLUG_IN_NOISE)).sqrt()  # s_p
        reach = _ball(cell.OBSERVATION_HALF_WIDTH) * predictive_spread + _ball(
            observation_grid.RADIUS
        )
        step = _ball(observation_grid.CERTIFIED_STEP)
        lower = _ridge_mean() - reach
        steps = (2 * reach / step).ceil().unique_fmpz()
        if steps is None:
            raise ArithmeticError(f"the grid at spread {spread_index} is undecided")
        return [lower + step * number for number in range(-1, int(steps) + 2)]


def enclosure(spread_index: int, reading: flint.arb) -> flint.arb:
    """A ball that contains `V(u)`.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.
        reading: `u`, a real reading.

    Returns:
        The enclosure of the pull's posterior variance.

    Raises:
        IndexError: if `spread_index` is not one of the fifteen.
    """
    with flint.ctx.workprec(PRECISION):
        spread = _spread(spread_index)
        ridge = _ridge_mean()
        base_noise = _ball(cell.BASE_NOISE)  # R₀
        curvature = _ball(cell.CURVATURE)  # κ

        def moment(power: int) -> flint.arb:
            def integrand(point: flint.acb, analytic: bool) -> flint.acb:
                state = ridge + spread * point
                noise = base_noise + curvature * state * state
                weight = (
                    -(point * point) / 2 - (reading - state) ** 2 / (2 * noise)
                ).exp() * noise.rsqrt(analytic=analytic)
                return weight * ((reading - state) / noise) ** power

            value = flint.acb.integral(
                integrand,
                -KEPT_WIDTHS,
                KEPT_WIDTHS,
                rel_tol=flint.arb(2) ** -30,
                abs_tol=flint.arb(10) ** -300,
            )
            return value.real

        pull_cap = abs(reading) + 1 / (2 * curvature.sqrt())  # |ψ| ≤ |u| + 1/(2√κ)
        beyond = (flint.arb(KEPT_WIDTHS) / flint.arb(2).sqrt()).erfc() * (
            2 * flint.arb.pi()
        ).sqrt()
        unit = flint.arb(0, 1)  # the ball [−1, 1]
        mass, first, second = (
            moment(power) + beyond * pull_cap**power * unit for power in range(3)
        )
        mean = first / mass
        return second / mass - mean * mean


@dataclasses.dataclass(frozen=True)
class Certificate:
    """What the certified grid establishes at one spread.

    Attributes:
        points: how many readings were certified.
        largest_upper: the largest upper end of any `V` ball, rounded to a float.
        largest_at: the reading it was found at.
        widest_radius: the widest ball's radius.
        under_cap: whether every ball lies wholly below the notes' cap,
            `observation_grid.CERTIFIED_CAP`. This is the certified statement. The
            floats beside it are for reading.
    """

    points: int
    largest_upper: float
    largest_at: float
    widest_radius: float
    under_cap: bool


def certify(spread_index: int) -> Certificate:
    """Enclose `V` at every grid reading of one spread.

    Args:
        spread_index: which of the fifteen declared spreads, from 0.

    Returns:
        The certificate.

    Raises:
        IndexError: if `spread_index` is not one of the fifteen.
        ArithmeticError: if the grid's number of steps cannot be decided.
    """
    cap = _ball(observation_grid.CERTIFIED_CAP)
    largest_upper = 0.0
    largest_at = 0.0
    widest_radius = 0.0
    under_cap = True
    readings = certified_readings(spread_index)
    for reading in readings:
        ball = enclosure(spread_index, reading)
        under_cap = under_cap and bool(ball < cap)
        upper = float(ball.upper())
        if upper > largest_upper:
            largest_upper, largest_at = upper, float(reading.mid())
        widest_radius = max(widest_radius, float(ball.rad()))
    return Certificate(
        points=len(readings),
        largest_upper=largest_upper,
        largest_at=largest_at,
        widest_radius=widest_radius,
        under_cap=under_cap,
    )


def main() -> None:
    """Certify `V` at every grid reading of all fifteen spreads."""
    cell.require_assertions()
    assert cell.departure_from_declared() < 1e-15
    print("=== Lemma 3, D4: certified enclosures of V on the grid ===")
    total = 0
    largest = 0.0
    widest = 0.0
    for spread_index in range(len(cell.SPREADS)):
        certificate = certify(spread_index)
        total += certificate.points
        largest = max(largest, certificate.largest_upper)
        widest = max(widest, certificate.widest_radius)
        print(
            f"  sigma = {float(cell.SPREADS[spread_index]):.4f}:"
            f" {certificate.points} points,"
            f" largest upper end {certificate.largest_upper:.6f} at u ="
            f" {certificate.largest_at:.3f}, widest radius"
            f" {certificate.widest_radius:.1e}"
        )
        assert certificate.under_cap, spread_index
    print(
        f"  {total} points, largest upper end {largest:.6f}, widest radius {widest:.1e}"
    )
    assert total == 10047
    assert f"{largest:.6f}" == "0.308863"
    assert widest < 4e-7
    outermost = float(certified_readings(len(cell.SPREADS) - 1)[-1].mid())
    print(f"  the outermost point, at the largest spread, is u = {outermost:.2f}")
    assert f"{outermost:.2f}" == "17.84"


if __name__ == "__main__":
    main()
