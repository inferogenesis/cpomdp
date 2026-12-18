"""Page 42 of the discretisation-bound hand derivation: the certified values of `V`.

Lemma 3's proof by exhaustion rests on ball-arithmetic enclosures of the pull's
posterior variance at 10,047 readings. The whole grid is over the suite's slow
threshold, so it runs with the slow gates. The largest spread, where the largest value
sits, and the smallest run with the fast tests.
"""

import itertools
import math

import flint
import pytest

from research.discretisation_bound import (
    cell,
    observation_grid,
    predictive,
    pull_variance,
)
from research.explorations import threshold

SPREAD_INDICES = range(len(cell.SPREADS))
LAST_INDEX = len(cell.SPREADS) - 1
STEP = float(observation_grid.CERTIFIED_STEP)


class TestTheGrid:
    def test_the_points_add_to_the_notes_count(self):
        counts = [
            len(pull_variance.certified_readings(spread_index))
            for spread_index in SPREAD_INDICES
        ]
        assert sum(counts) == 10047
        assert counts[0] == 660
        assert counts[LAST_INDEX] == 734

    @pytest.mark.parametrize("spread_index", [0, LAST_INDEX])
    def test_it_covers_the_rectangle_with_a_point_to_spare(self, spread_index):
        reach = predictive.observation_reach(threshold.SPREADS[spread_index]) + float(
            observation_grid.RADIUS
        )
        lower = threshold.RIDGE_MEAN - reach
        upper = threshold.RIDGE_MEAN + reach
        readings = [
            float(reading.mid())
            for reading in pull_variance.certified_readings(spread_index)
        ]
        assert math.isclose(readings[0], lower - STEP, abs_tol=1e-9)
        assert math.isclose(readings[1], lower, abs_tol=1e-9)
        assert upper - 1e-9 <= readings[-2] < upper + STEP
        assert readings[-1] >= upper + STEP - 1e-9
        steps = {
            round(after - before, 9) for before, after in itertools.pairwise(readings)
        }
        assert steps == {STEP}

    @pytest.mark.parametrize("spread_index", SPREAD_INDICES)
    def test_the_lower_end_is_the_declared_one_at_every_spread(self, spread_index):
        # The spread's ball is built from the cell's two rational ends, so this ties
        # it to the float the threshold module declares.
        lower_end = pull_variance.certified_readings(spread_index)[1]
        declared = threshold.RIDGE_MEAN - (
            predictive.observation_reach(threshold.SPREADS[spread_index])
            + float(observation_grid.RADIUS)
        )
        assert math.isclose(float(lower_end.mid()), declared, rel_tol=1e-14)

    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_an_index_outside_the_declared_spreads_is_refused(self, spread_index):
        # The spread's formula has a value at any index. Only fifteen are declared.
        with pytest.raises(IndexError, match="declared spreads"):
            pull_variance.certified_readings(spread_index)
        with pytest.raises(IndexError, match="declared spreads"):
            pull_variance.enclosure(spread_index, flint.arb(0))

    def test_the_outermost_point_is_past_the_range_the_slope_bound_assumes(self):
        # 17.84 against the 17.79 of D4. The gap-filling argument never walks there.
        outermost = pull_variance.certified_readings(LAST_INDEX)[-1]
        assert f"{float(outermost.mid()):.2f}" == "17.84"


class TestTheEnclosure:
    @pytest.mark.parametrize("offset", [-14.0, -8.76, 0.0, 6.0, 14.0])
    def test_the_float_quadrature_lands_inside_the_ball(self, offset):
        # Two computations that share nothing but the formula.
        reading = threshold.RIDGE_MEAN + offset
        ball = pull_variance.enclosure(LAST_INDEX, flint.arb(reading))
        floated = predictive.posterior(threshold.SPREADS[-1], reading).pull_variance
        assert float(ball.rad()) < 4e-7
        assert ball.contains(flint.arb(floated))

    def test_the_ball_is_a_ball(self):
        ball = pull_variance.enclosure(LAST_INDEX, flint.arb(-5.6))
        assert ball.is_finite()
        assert float(ball.rad()) > 0.0


class TestTheCertificate:
    def test_the_largest_spread(self):
        certificate = pull_variance.certify(LAST_INDEX)
        assert certificate.points == 734
        assert certificate.under_cap
        assert f"{certificate.largest_upper:.6f}" == "0.308863"
        assert f"{certificate.largest_at:.2f}" == "-5.60"
        assert certificate.widest_radius < 4e-7

    def test_the_smallest_spread(self):
        certificate = pull_variance.certify(0)
        assert certificate.under_cap
        assert f"{certificate.largest_upper:.6f}" == "0.000167"

    @pytest.mark.slow
    def test_all_fifteen_spreads(self, capsys):
        pull_variance.main()
        printed = capsys.readouterr().out
        assert "10047 points, largest upper end 0.308863" in printed
