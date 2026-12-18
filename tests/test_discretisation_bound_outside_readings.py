"""Pages 30 to 36 of the discretisation-bound hand derivation: readings outside the box.

Every number the RESULT and CLARIFICATION of 2026-12-16 in
`research/discretisation_bound_hand_derivation.md` give for step 1.7 is asserted here,
so the write-up cannot drift from the run.

The shell bound is closed form in `erfc`. What it is compared with is adaptive
quadrature, which is accurate and not certified, as the notes say of their own "true"
column.
"""

import math

import pytest
import sympy

from research.discretisation_bound import (
    cell,
    lattice_sums,
    outside_readings,
    predictive,
)
from research.explorations import threshold

SPREAD_INDICES = range(len(cell.SPREADS))
LAST_INDEX = len(cell.SPREADS) - 1


def test_it_runs_and_its_assertions_hold(capsys):
    outside_readings.main()
    printed = capsys.readouterr().out
    assert "7 of the page's twelve bound figures round down" in printed
    assert "160 shells needs sigma < 0.3266, not 0.35" in printed


def test_the_quadrature_leaves_the_working_precision_alone():
    outside_readings.moments_over_states.cache_clear()
    outside_readings.moments_over_states(0)
    assert lattice_sums.MP.dps == lattice_sums.DIGITS


class TestPartATwoWaysToTheSameIntegral:
    @pytest.mark.parametrize("spread_index", [0, 11, LAST_INDEX])
    def test_states_first_and_readings_first_agree(self, spread_index):
        # Two routes to each number. The second moment's is the one that would
        # notice a slip in the closed-form conditional moment.
        over_states = outside_readings.moments_over_states(spread_index)
        over_readings = outside_readings.moments_over_readings(
            threshold.SPREADS[spread_index]
        )
        assert math.isclose(
            float(over_states.probability), over_readings.probability, rel_tol=1e-9
        )
        assert math.isclose(
            float(over_states.second_moment), over_readings.second_moment, rel_tol=1e-9
        )

    def test_the_outside_probability_at_the_largest_spread(self):
        exact = outside_readings.moments_over_states(LAST_INDEX)
        assert f"{float(exact.probability):.6e}" == "1.070824e-11"
        assert f"{float(exact.second_moment):.5e}" == "2.28526e-09"

    def test_one_gaussian_puts_far_less_outside(self):
        gaussian = float(
            2
            * lattice_sums.upper_tail(
                lattice_sums.to_precise(cell.OBSERVATION_HALF_WIDTH)
            )
        )
        probability = outside_readings.moments_over_states(LAST_INDEX).probability
        assert f"{gaussian:.4e}" == "2.2572e-19"
        assert f"{float(probability) / gaussian:.2e}" == "4.74e+07"


class TestPartBOneStateInAShell:
    def test_the_shell_second_moment_expansion(self):
        assert outside_readings.shell_second_moment_residual() == 0

    @pytest.mark.parametrize("spread_index", [0, 8, 12, LAST_INDEX])
    def test_the_three_inclusions_hold_on_samples(self, spread_index):
        broken, outside = outside_readings.sampled_inclusions(
            spread_index, 4000, seed=spread_index
        )
        assert broken == {
            "noise_cap": 0,
            "event_inclusion": 0,
            "squared_distance": 0,
        }
        # The inclusion is only exercised by a sample that lands outside the box.
        assert outside > 20

    def test_no_samples_is_refused(self):
        # With nothing drawn, nothing breaks a claim, which would read as a pass.
        with pytest.raises(ValueError, match="at least one sample"):
            outside_readings.sampled_inclusions(LAST_INDEX, 0, seed=1)

    def test_the_noise_cap_is_the_noise_at_the_shell_outer_edge(self):
        shell = outside_readings.shells(LAST_INDEX)[16]
        outer_edge = threshold.RIDGE_MEAN + 4.25 * threshold.SPREADS[-1]
        expected = threshold.BASE_NOISE + threshold.KAPPA * outer_edge**2
        assert shell.index == 17
        assert math.isclose(float(shell.noise_cap), expected, rel_tol=1e-12)


class TestASpreadIndexOutsideTheDeclaredOnes:
    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_it_is_refused(self, spread_index):
        # Python would read -1 as the last spread and answer for the wrong one.
        shell = outside_readings.shells(LAST_INDEX)[0]
        for check in (
            lambda: outside_readings.shells(spread_index),
            lambda: outside_readings.bounds(spread_index),
            lambda: outside_readings.moments_over_states(spread_index),
            lambda: outside_readings.shell_share(spread_index, shell),
            lambda: outside_readings.heaviest_shell(spread_index),
            lambda: outside_readings.sampled_inclusions(spread_index, 10, seed=1),
        ):
            with pytest.raises(IndexError, match="declared spreads"):
                check()


class TestPartCAddingTheShells:
    def test_the_conditional_second_moment(self):
        assert outside_readings.conditional_second_moment_residual() == 0

    def test_the_noise_line_has_a_square_for_a_remainder(self):
        assert outside_readings.noise_cap_residual() == 0

    def test_the_integral_past_the_last_shell(self):
        assert outside_readings.beyond_last_shell_residual() == 0

    def test_the_shell_counts(self):
        counts = [
            len(outside_readings.shells(spread_index))
            for spread_index in SPREAD_INDICES
        ]
        assert counts == [160] * 12 + [151, 109, 81]

    def test_every_shell_fits_below_a_spread_between_two_declared_ones(self):
        limit = outside_readings.full_count_threshold()
        assert limit == sympy.sqrt(sympy.Rational(162, 1519))
        assert cell.SPREADS[11] < limit < cell.SPREADS[12]
        assert f"{float(limit):.4f}" == "0.3266"

    @pytest.mark.parametrize("spread_index", SPREAD_INDICES)
    def test_the_last_edge_stays_inside_the_box(self, spread_index):
        spread = lattice_sums.precise_spread(spread_index)
        last = outside_readings.shells(spread_index)[-1].edge
        half_width = lattice_sums.observation_reach(spread)
        width = lattice_sums.to_precise(outside_readings.SHELL_WIDTH)
        assert last * spread < half_width
        assert (
            last == outside_readings.LAST_EDGE_CAP
            or (last + width) * spread >= half_width
        )

    def test_the_shell_masses_and_the_tail_make_one(self):
        built = outside_readings.shells(LAST_INDEX)
        total = lattice_sums.MP.fsum(shell.mass for shell in built)
        beyond = 2 * lattice_sums.upper_tail(built[-1].edge)
        assert abs(total + beyond - 1) < lattice_sums.MP.mpf(10) ** -50


class TestPartDTheNumbers:
    @pytest.mark.parametrize("spread_index", SPREAD_INDICES)
    def test_the_bound_sits_above_the_quadrature(self, spread_index):
        bound = outside_readings.bounds(spread_index)
        exact = outside_readings.moments_over_states(spread_index)
        assert 1.0 < float(bound.probability / exact.probability) < 7.1
        assert 1.0 < float(bound.second_moment / exact.second_moment) < 7.1

    def test_the_bound_is_loosest_at_the_largest_spread(self):
        ratios = [
            float(bound / exact)
            for spread_index in SPREAD_INDICES
            for bound, exact in zip(
                outside_readings.bounds(spread_index),
                outside_readings.moments_over_states(spread_index),
                strict=True,
            )
        ]
        assert f"{min(ratios):.3f}" == "1.093"
        assert f"{max(ratios):.3f}" == "7.092"
        # "At small sigma the bound sits within 10% of the truth" holds at one spread.
        within_ten_percent = [
            index // 2 for index, ratio in enumerate(ratios) if ratio <= 1.1
        ]
        assert set(within_ten_percent) == {0}
        assert f"{ratios[2]:.3f}" == "1.134"
        assert f"{ratios[12]:.2f}" == "1.99"
        assert ratios.index(min(ratios)) // 2 == 0
        assert ratios.index(max(ratios)) // 2 == LAST_INDEX

    @pytest.mark.parametrize(
        ("spread_index", "probability", "second_moment"),
        [
            (0, "2.47226e-19", "4.10304e-17"),
            (6, "5.20509e-19", "8.64966e-17"),
            (9, "4.73466e-18", "7.93325e-16"),
            (11, "4.80781e-16", "8.28132e-14"),
            (13, "1.31106e-12", "2.49392e-10"),
            (14, "7.58762e-11", "1.62061e-08"),
        ],
    )
    def test_the_bounds_the_page_tabulates(
        self, spread_index, probability, second_moment
    ):
        bound = outside_readings.bounds(spread_index)
        assert f"{float(bound.probability):.5e}" == probability
        assert f"{float(bound.second_moment):.5e}" == second_moment

    @pytest.mark.parametrize(
        ("spread_index", "probability", "second_moment"),
        [
            (0, 2.48e-19, 4.11e-17),
            (6, 5.21e-19, 8.65e-17),
            (9, 4.74e-18, 7.94e-16),
            (11, 4.81e-16, 8.29e-14),
            (13, 1.32e-12, 2.50e-10),
            (14, 7.59e-11, 1.63e-8),
        ],
    )
    def test_the_bounds_rounded_up(self, spread_index, probability, second_moment):
        bound = outside_readings.bounds(spread_index)
        assert float(bound.probability) <= probability
        assert float(bound.second_moment) <= second_moment

    def test_the_spreads_the_page_tabulates(self):
        labels = [
            f"{float(cell.SPREADS[spread_index]):.3f}"
            for spread_index in outside_readings.PAGE_TABLE
        ]
        assert labels == ["0.005", "0.042", "0.120", "0.243", "0.492", "0.700"]

    def test_seven_of_the_page_bound_figures_round_down(self):
        assert outside_readings.page_bounds_rounding_down() == [
            (0, "probability"),
            (0, "second_moment"),
            (9, "second_moment"),
            (11, "second_moment"),
            (13, "probability"),
            (13, "second_moment"),
            (14, "second_moment"),
        ]

    def test_shell_seventeen_is_the_largest_term(self):
        heaviest = outside_readings.heaviest_shell(LAST_INDEX)
        assert heaviest.index == 17
        assert f"{float(heaviest.mass):.3e}" == "4.197e-05"
        assert f"{float(heaviest.noise_cap):.3f}" == "4.767"
        assert f"{float(heaviest.gap):.3f}" == "5.142"
        assert f"{float(heaviest.probability):.3e}" == "2.715e-07"
        assert f"{float(heaviest.probability_term):.4e}" == "1.1395e-11"

    def test_the_shell_term_bounds_the_shell_s_own_share(self):
        heaviest = outside_readings.heaviest_shell(LAST_INDEX)
        share = outside_readings.shell_share(LAST_INDEX, heaviest)
        assert share < heaviest.probability_term
        assert f"{float(share):.3e}" == "1.596e-12"
        assert f"{float(share):.2e}" == "1.60e-12"

    def test_a_shell_from_another_spread_is_refused(self):
        other = outside_readings.shells(0)[16]
        with pytest.raises(ValueError, match="not one of the shells"):
            outside_readings.shell_share(LAST_INDEX, other)

    def test_the_shares_of_every_shell_make_up_the_outside_probability(self):
        # The shells stop at 20.25 prior widths here, and the mass beyond is 1e-91.
        shares = lattice_sums.MP.fsum(
            outside_readings.shell_share(LAST_INDEX, shell)
            for shell in outside_readings.shells(LAST_INDEX)
        )
        exact = outside_readings.moments_over_states(LAST_INDEX).probability
        assert math.isclose(float(shares), float(exact), rel_tol=1e-12)

    def test_the_bound_covers_the_measured_box_deficit(self):
        bound = outside_readings.bounds(LAST_INDEX).probability
        exact = outside_readings.moments_over_states(LAST_INDEX).probability
        assert float(bound) >= cell.MEASURED_BOX_DEFICIT
        # The page writes "P_out >= 1.1e-11". The quadrature is 1.07e-11, so that
        # line holds of the bound and not of P_out.
        assert float(exact) < cell.MEASURED_BOX_DEFICIT

    def test_the_single_split_two_ways(self):
        ratios = outside_readings.single_split_ratios()
        assert ratios["one_shell"].split == 4.8
        assert f"{ratios['one_shell'].ratio:.3e}" == "3.579e+05"
        assert ratios["noise_cap_only"].split == 5.685
        assert f"{ratios['noise_cap_only'].ratio:.0f}" == "4178"

    def test_the_page_s_4500_is_the_noise_cap_split_at_5_8(self):
        split = sympy.Rational(58, 10)
        ratio = outside_readings.single_split_ratio("noise_cap_only", split)
        assert f"{ratio:.1f}" == "4500.0"
        assert outside_readings.single_split_ratio("one_shell", split) > 1e6

    @pytest.mark.parametrize("split", [sympy.Integer(0), sympy.Rational(-29, 5)])
    def test_a_split_that_is_not_positive_is_refused(self, split):
        with pytest.raises(ValueError, match="positive"):
            outside_readings.single_split_ratio("noise_cap_only", split)

    def test_the_readings_integral_is_cut_where_nothing_is_left(self):
        # The integral over readings stops 60 past each edge.
        spread = threshold.SPREADS[-1]
        edge = threshold.RIDGE_MEAN + predictive.observation_reach(spread)
        assert f"{predictive.density(spread, edge).real:.0e}" == "3e-11"
        assert predictive.density(spread, edge + 60.0).real < 1e-90

    @pytest.mark.parametrize("spread", [0.0, -0.7, float("nan")])
    def test_a_spread_that_is_not_positive_is_refused(self, spread):
        with pytest.raises(ValueError, match="positive"):
            outside_readings.moments_over_readings(spread)
        with pytest.raises(ValueError, match="positive"):
            outside_readings.dropped_divergence(spread)

    def test_the_dropped_divergence_matches_the_measured_field(self):
        above, below = outside_readings.dropped_divergence(threshold.SPREADS[-1])
        assert f"{above:.3e}" == "1.910e-12"
        assert below < 1e-17
        assert math.isclose(above + below, cell.MEASURED_ERROR, rel_tol=0.1)

    def test_the_divergence_at_the_upper_box_edge(self):
        spread = threshold.SPREADS[-1]
        edge = threshold.RIDGE_MEAN + predictive.observation_reach(spread)
        assert f"{predictive.divergence(spread, edge):.2f}" == "0.18"
