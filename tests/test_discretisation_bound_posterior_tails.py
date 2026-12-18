"""Pages 26 to 29 of the discretisation-bound hand derivation: the posterior-side tails.

Every number the RESULT and CLARIFICATION of 2026-12-16 in
`research/discretisation_bound_hand_derivation.md` give for step 1.6, parts D to F, is
asserted here, so the write-up cannot drift from the run.

Each bound is asserted as an inequality in its own direction. Where a test fixes a
figure for one, an upper bound's figure is the computed value rounded up and a lower
bound's is rounded down.
"""

import math

import pytest
import sympy

from research.discretisation_bound import (
    cell,
    lattice_sums,
    posterior_tails,
    prior_tails,
)
from research.discretisation_bound.symbolic import to_float
from research.explorations import threshold

LAST_INDEX = len(cell.SPREADS) - 1


def test_it_runs_and_its_assertions_hold(capsys):
    posterior_tails.main()
    printed = capsys.readouterr().out
    assert "the page's 4.4e-19, 1.5e-16 and 2.7e-30 round down" in printed
    assert "4.1 decades under the measured 1.8e-12 and 11.6 under the bar" in printed


class TestPartDThePosteriorSideTails:
    def test_the_envelope_slope_is_as_the_notes_write_it(self):
        assert posterior_tails.cross_envelope_slope_residual() == 0

    def test_the_precise_envelope_is_the_symbolic_one(self):
        position = sympy.Rational("8.9348")
        by_symbol = lattice_sums.to_precise(posterior_tails.cross_envelope(position))
        by_function = posterior_tails.precise_cross_envelope()(
            lattice_sums.to_precise(position)
        )
        assert abs(by_function / by_symbol - 1) < lattice_sums.MP.mpf(10) ** -50

    @pytest.mark.parametrize("spread_index", [0, 7, LAST_INDEX])
    def test_the_envelope_node_sum_lies_below_its_integral(self, spread_index):
        # In posterior widths, at that spread's own step and nearest edge. The module
        # runs all fifteen.
        spread = cell.SPREADS[spread_index]
        margin = prior_tails.lemma_one_margin(
            posterior_tails.precise_cross_envelope(),
            lattice_sums.to_precise(prior_tails.edge_distance(spread)),
            lattice_sums.to_precise(posterior_tails.posterior_step(spread)),
        )
        assert margin > 0

    def test_the_posterior_step_and_the_page_cap_on_half_of_it(self):
        steps = [
            to_float(posterior_tails.posterior_step(spread)) for spread in cell.SPREADS
        ]
        assert steps == sorted(steps)
        assert f"{steps[-1]:.5f}" == "0.01674"
        assert steps[-1] / 2 <= float(posterior_tails.POSTERIOR_HALF_STEP)

    @pytest.mark.parametrize("spread", threshold.SPREADS)
    def test_every_row_of_the_table_holds(self, spread):
        slacks = posterior_tails.log_ratio_rows(spread)
        assert set(slacks) == {
            "constant",
            "prior",
            "log_noise",
            "likelihood",
            "whole",
        }
        assert min(slacks.values()) >= 0.0, slacks

    @pytest.mark.parametrize("spread", [0.0, -0.7, float("nan")])
    def test_the_rows_refuse_a_spread_that_is_not_positive(self, spread):
        with pytest.raises(ValueError, match="positive"):
            posterior_tails.log_ratio_rows(spread)

    def test_the_rows_add_up_under_the_envelope(self):
        caps = posterior_tails.ROW_CAPS.values()
        constants = sum(constant for constant, _ in caps)
        coefficients = sum(coefficient for _, coefficient in caps)
        assert constants == sympy.Rational(18298, 100)
        assert coefficients == sympy.Rational(194, 100)
        assert constants <= posterior_tails.LOG_RATIO_CAP_CONSTANT
        assert coefficients <= posterior_tails.LOG_RATIO_CAP_QUADRATIC

    def test_the_likelihood_row_through_the_square(self):
        # 324/s_p^2 <= 162 holds. The page's route, 18/s_p <= 12.73, squares to 162.05.
        box_width = 2 * cell.OBSERVATION_HALF_WIDTH  # 18, in predictive spreads
        smallest_scale = cell.predictive_spread(cell.SPREADS[0])  # s_p
        assert box_width**2 == 324
        assert to_float(box_width**2 / smallest_scale**2) <= 162
        assert to_float(box_width / smallest_scale) <= 12.73
        assert f"{12.73**2:.2f}" == "162.05"

    def test_the_tails_at_three_spreads(self):
        tails = [
            to_float(posterior_tails.tail_bounds(value)["cross"])
            for value in cell.SPREADS
        ]
        assert f"{tails[LAST_INDEX]:.5e}" == "1.52965e-16"
        assert f"{tails[posterior_tails.PAGE_SPREAD_INDEX]:.5e}" == "1.36318e-21"
        assert f"{tails[0]:.5e}" == "2.72159e-30"
        assert tails[LAST_INDEX] <= 1.6e-16
        assert tails[posterior_tails.PAGE_SPREAD_INDEX] <= 1.4e-21
        assert tails[0] <= 2.8e-30

    def test_the_plug_in_mass_tails(self):
        value = to_float(
            posterior_tails.tail_bounds(cell.LARGEST_SPREAD)["plug_in_mass"]
        )
        assert f"{value:.5e}" == "4.43992e-19"
        assert posterior_tails.PAGE_FIGURES["plug_in_mass_tails"] < value <= 4.5e-19

    def test_the_tail_bounds_are_the_two_forms_at_the_exact_edge_distance(self):
        distance = prior_tails.edge_distance(cell.LARGEST_SPREAD)
        assert posterior_tails.tail_bounds(cell.LARGEST_SPREAD) == {
            "plug_in_mass": posterior_tails.plug_in_mass_tails(distance),
            "cross": posterior_tails.cross_tails(distance),
        }

    @pytest.mark.parametrize("distance", [sympy.Integer(0), sympy.Rational(-9, 2)])
    def test_an_edge_distance_that_is_not_positive_is_refused(self, distance):
        with pytest.raises(ValueError, match="positive"):
            posterior_tails.plug_in_mass_tails(distance)
        with pytest.raises(ValueError, match="positive"):
            posterior_tails.cross_tails(distance)

    def test_the_page_headline_rounds_down(self):
        value = to_float(posterior_tails.tail_bounds(cell.LARGEST_SPREAD)["cross"])
        assert value > posterior_tails.PAGE_FIGURES["cross_tails"]

    def test_the_figure_for_035_is_the_thirteenth_spread(self):
        at_page_spread = to_float(
            posterior_tails.tail_bounds(posterior_tails.PAGE_SPREAD)["cross"]
        )
        assert f"{at_page_spread:.2e}" == "1.66e-21"
        assert math.isclose(
            float(cell.SPREADS[posterior_tails.PAGE_SPREAD_INDEX]),
            0.3455,
            abs_tol=5e-5,
        )


class TestPartETheFloor:
    def test_the_window_mass_rounds_down_to_06826(self):
        mass = to_float(posterior_tails.WINDOW_MASS)
        assert f"{mass:.6f}" == "0.682689"
        assert 0.6826 <= mass < posterior_tails.PAGE_FIGURES["window_mass"]

    def test_the_floor_at_the_largest_spread(self):
        floor = to_float(posterior_tails.predictive_floor(cell.LARGEST_SPREAD))
        assert f"{floor:.5e}" == "1.64845e-31"
        assert 1.64e-31 <= floor < posterior_tails.PAGE_FIGURES["floor"]

    @pytest.mark.parametrize("spread", [cell.RIDGE_MEAN, sympy.Integer(4)])
    def test_the_floor_refuses_a_spread_that_reaches_zero(self, spread):
        # The window mu* +- sigma then holds x = 0, where the noise is smallest.
        with pytest.raises(ValueError, match="below mu"):
            posterior_tails.predictive_floor(spread)

    @pytest.mark.parametrize("spread", [sympy.Integer(0), sympy.Rational(-7, 10)])
    def test_a_spread_that_is_not_positive_is_refused(self, spread):
        # The floor changes value when the spread's sign flips. At -0.7 it is near
        # 3e-17, far above the density it is meant to lie under.
        for build in (
            lambda: posterior_tails.predictive_floor(spread),
            lambda: posterior_tails.joint_relative_error(spread),
            lambda: posterior_tails.tail_bounds(spread),
            lambda: posterior_tails.state_grid_totals(spread),
            lambda: posterior_tails.route_b_decades(spread),
            lambda: posterior_tails.posterior_step(spread),
        ):
            with pytest.raises(ValueError, match="positive"):
                build()

    @pytest.mark.parametrize("spread_index", range(len(cell.SPREADS)))
    def test_the_floor_lies_under_the_predictive(self, spread_index):
        assert posterior_tails.floor_margin(spread_index) >= 1.0

    def test_the_relative_error_stays_under_a_half(self):
        errors = [
            to_float(posterior_tails.joint_relative_error(value))
            for value in cell.SPREADS
        ]
        assert errors == sorted(errors)
        assert max(errors) <= 0.5
        assert f"{errors[LAST_INDEX]:.5f}" == "0.00944"
        assert errors[LAST_INDEX] <= 0.0095
        assert max(errors[: posterior_tails.PAGE_SPREAD_INDEX + 1]) <= 7e-11
        assert f"{errors[posterior_tails.PAGE_SPREAD_INDEX]:.3e}" == "6.731e-11"

    def test_the_figure_for_035_fails_at_035_itself(self):
        at_page_spread = to_float(
            posterior_tails.joint_relative_error(posterior_tails.PAGE_SPREAD)
        )
        assert f"{at_page_spread:.2e}" == "8.03e-11"


class TestAgainstTheLatticeAtSixtyDigits:
    @pytest.mark.parametrize(
        "spread_index", [0, 7, posterior_tails.PAGE_SPREAD_INDEX, LAST_INDEX]
    )
    def test_every_error_sits_under_its_bound(self, spread_index):
        margins = posterior_tails.node_margins(spread_index)
        assert set(margins) == {"joint", "plug_in_mass", "cross", "relative"}
        assert min(margins.values()) >= 0.0, margins
        assert 0.0 < posterior_tails.edge_excess(spread_index) < 1e-27
        assert posterior_tails.prior_variance_excess(spread_index) > 0.0

    @pytest.mark.parametrize("fractions", [(), (0.0, 1.5), (float("nan"),)])
    def test_readings_outside_the_box_are_refused(self, fractions):
        # None of the bounds is claimed past the box, so a margin there means nothing.
        for check in (
            posterior_tails.node_margins,
            posterior_tails.edge_excess,
            posterior_tails.floor_margin,
        ):
            with pytest.raises(ValueError, match="half-width"):
                check(LAST_INDEX, fractions)

    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_an_index_outside_the_declared_spreads_is_refused(self, spread_index):
        # Python would read -1 as the last spread and answer for the wrong one.
        for check in (
            posterior_tails.floor_margin,
            posterior_tails.node_margins,
            posterior_tails.edge_excess,
            posterior_tails.prior_variance_excess,
        ):
            with pytest.raises(IndexError, match="declared spreads"):
                check(spread_index)

    def test_the_nearest_edge_sits_just_past_the_exact_distance(self):
        assert f"{posterior_tails.edge_excess(LAST_INDEX):.1e}" == "3.7e-30"

    def test_the_table_at_the_low_box_edge(self):
        # Lattice error beside bound, as the RESULT tabulates them at sigma = 0.7.
        precise = lattice_sums.MP
        sums = lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LAST_INDEX))
        node = lattice_sums.rebuild_node_sums(
            sums, lattice_sums.observation_nodes(sums.spread)[0]
        )
        bounds = {
            "joint": prior_tails.tail_bounds(cell.LARGEST_SPREAD)["joint"],
            **posterior_tails.tail_bounds(cell.LARGEST_SPREAD),
        }
        assert precise.nstr(node.joint_error, 3) == "-4.8e-36"
        assert f"{to_float(bounds['joint']):.5e}" == "1.55558e-33"
        assert precise.nstr(node.plug_in_mass_error, 4) == "-2.044e-19"
        assert f"{to_float(bounds['plug_in_mass']):.5e}" == "4.43992e-19"
        assert precise.nstr(node.cross_error, 3) == "-7.83e-18"
        assert f"{to_float(bounds['cross']):.5e}" == "1.52965e-16"

    def test_the_spreads_the_comparison_runs_at(self):
        labels = [
            f"{float(cell.SPREADS[spread_index]):.4f}"
            for spread_index in (0, 7, posterior_tails.PAGE_SPREAD_INDEX, LAST_INDEX)
        ]
        assert labels == ["0.0050", "0.0592", "0.3455", "0.7000"]


class TestPartFTheTotals:
    def test_route_b_adds_nothing(self):
        decades = posterior_tails.route_b_decades(cell.LARGEST_SPREAD)
        assert set(decades) == set(posterior_tails.ROUTE_B_DECADES)
        for name, cap in posterior_tails.ROUTE_B_DECADES.items():
            assert cap - 1 <= decades[name] < cap, name

    def test_each_total_rounded_up(self):
        # The RESULT's table gives each tail rounded up to two figures.
        rounded_up = {
            "mass": 3.9e-33,
            "first_moment": 4.6e-32,
            "second_moment": 1.2e-30,
            "joint": 1.6e-33,
            "plug_in_mass": 4.5e-19,
            "cross": 1.6e-16,
        }
        totals = posterior_tails.state_grid_totals(cell.LARGEST_SPREAD)
        assert set(totals) == set(rounded_up)
        for name, figure in rounded_up.items():
            assert 0.9 * figure < totals[name] <= figure, name

    def test_the_cross_sum_is_the_largest_total(self):
        totals = posterior_tails.state_grid_totals(cell.LARGEST_SPREAD)
        assert set(totals) == set(posterior_tails.ROUTE_B_DECADES)
        assert max(totals, key=lambda name: totals[name]) == "cross"
        assert f"{totals['cross']:.2e}" == "1.53e-16"

    def test_the_headline_against_the_measured_error_and_the_bar(self):
        headline = posterior_tails.state_grid_totals(cell.LARGEST_SPREAD)["cross"]
        assert f"{math.log10(cell.MEASURED_ERROR / headline):.1f}" == "4.1"
        assert f"{math.log10(float(cell.GAP_BAR) / headline):.1f}" == "11.6"
