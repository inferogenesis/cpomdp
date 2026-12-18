"""Pages 36 to 43 of the discretisation-bound hand derivation: the observation grid.

Every number the RESULT and CLARIFICATION of 2026-12-16 in
`research/discretisation_bound_hand_derivation.md` give for step 1.8, parts A to D, is
asserted here, so the write-up cannot drift from the run.

Lemma 3 is a proof by exhaustion. Its certified half is in
`tests/test_discretisation_bound_pull_variance.py`. What is here is the hand half's
algebra, exactly, and the lemma's statements on a float grid, as corroboration.
"""

import pytest
import sympy

from research.discretisation_bound import cell, observation_grid
from research.explorations import threshold

LAST_INDEX = len(cell.SPREADS) - 1


def test_it_runs_and_its_assertions_hold(capsys):
    observation_grid.main()
    printed = capsys.readouterr().out
    assert "which the page rounds up to 0.4255" in printed
    assert "V <= 0.309 + 391 * 0.02 = 8.129" in printed


class TestPartATheIntegrands:
    def test_the_pieces_and_the_constant(self):
        assert observation_grid.log_ratio_residuals() == (0, 0)


class TestPartBTheErrorFormula:
    def test_the_bernoulli_facts_exactly(self):
        assert observation_grid.bernoulli_failures(25) == []

    @pytest.mark.parametrize("order", [1, 2, 3, 5, 8, 13, 19])
    def test_the_remainder_bound_is_attained_by_a_monomial(self, order):
        # Exact, so a missing factor in the bound cannot hide in slack. Order 19 is
        # the 38th derivative of the notes' side note.
        assert observation_grid.remainder_attained_residual(order) == 0

    @pytest.mark.parametrize("order", range(1, 9))
    def test_the_remainder_bound_on_a_function_with_known_derivatives(self, order):
        assert observation_grid.remainder_margin(LAST_INDEX, order) > 0.0

    @pytest.mark.parametrize("spread_index", [0, 7, LAST_INDEX])
    @pytest.mark.parametrize("order", [1, 2, 4, 8])
    def test_the_whole_formula_on_a_function_with_known_sizes(
        self, spread_index, order
    ):
        assert observation_grid.error_formula_margin(spread_index, order) > 0.0

    def test_an_order_below_one_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            observation_grid.remainder_attained_residual(0)
        with pytest.raises(ValueError, match="at least 1"):
            observation_grid.remainder_margin(LAST_INDEX, 0)
        with pytest.raises(ValueError, match="at least 1"):
            observation_grid.error_formula_margin(LAST_INDEX, 0)

    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_an_index_outside_the_declared_spreads_is_refused(self, spread_index):
        with pytest.raises(IndexError, match="declared spreads"):
            observation_grid.remainder_margin(spread_index, 1)
        with pytest.raises(IndexError, match="declared spreads"):
            observation_grid.error_formula_margin(spread_index, 1)

    def test_the_cauchy_substitutions(self):
        assert observation_grid.substitution_residuals() == (0, 0)
        assert observation_grid.contour_factor_residual() == 0

    def test_the_step_over_the_radius(self):
        ratios = [
            float(sympy.N(observation_grid.step_over_radius(value), 30))
            for value in (cell.SPREADS[0], cell.LARGEST_SPREAD)
        ]
        assert f"{ratios[0]:.5f}" == "0.15910"
        assert f"{ratios[1]:.5f}" == "0.17752"
        assert ratios[1] ** 2 <= 0.032

    @pytest.mark.parametrize("spread", [sympy.Integer(0), sympy.Rational(-7, 10)])
    def test_the_step_refuses_a_spread_that_is_not_positive(self, spread):
        with pytest.raises(ValueError, match="positive"):
            observation_grid.step_over_radius(spread)
        with pytest.raises(ValueError, match="positive"):
            observation_grid.smallest_remainder_order(spread)

    def test_the_side_note_s_thirty_eighth_derivative(self):
        # The remainder term turns near 2m = 2 pi r/h, which is 39.5 at the smallest
        # spread and 35.4 at the largest.
        assert observation_grid.smallest_remainder_order(cell.SPREADS[0]) == 38
        assert observation_grid.smallest_remainder_order(cell.LARGEST_SPREAD) == 34

    def test_a_turn_beyond_the_search_is_reported(self, monkeypatch):
        # The turn at the smallest spread is at m = 19. A search that stops at 10
        # has not found it, and says so instead of answering 20.
        monkeypatch.setattr(observation_grid, "_LARGEST_ORDER_SEARCHED", 10)
        with pytest.raises(ArithmeticError, match="beyond the search"):
            observation_grid.smallest_remainder_order(cell.SPREADS[0])

    def test_the_largest_usable_radius(self):
        # The page writes r < 0.4255. The root is a hair under that.
        root = observation_grid.largest_radius()
        page_radius = sympy.Rational(4255, 10000)
        assert f"{float(root):.8f}" == "0.42549994"
        assert observation_grid.RADIUS < root < page_radius
        constant = observation_grid.lemma_constant(page_radius)
        assert f"{float(constant):.1e}" == "-2.6e-07"


class TestPartCOffTheRealAxis:
    def test_the_ratio_of_the_likelihood_at_a_complex_reading(self):
        assert observation_grid.off_axis_ratio_residual() == 0

    def test_the_mean_pull_is_minus_the_log_slope(self):
        assert observation_grid.pull_is_log_slope_residual() == 0


class TestPartDLemmaThree:
    def test_the_variance_slope_identity(self):
        assert observation_grid.variance_slope_residual() == 0

    def test_the_pull_cap_has_a_square_for_a_remainder(self):
        assert observation_grid.pull_cap_residual() == 0

    def test_the_constant_of_the_lemma(self):
        floor = observation_grid.lemma_constant(observation_grid.RADIUS)
        assert f"{float(floor):.6f}" == "0.116713"
        assert floor >= observation_grid.LEMMA_FLOOR
        assert (
            sympy.log(1 / observation_grid.LEMMA_FLOOR)
            <= observation_grid.LOG_FLOOR_CAP
        )

    def test_the_gap_filling_arithmetic(self):
        chain = observation_grid.gap_filling_chain()
        page = observation_grid.PAGE_GAP_FILLING
        assert list(chain) == list(page)
        for name, value in chain.items():
            assert value <= page[name], name
        assert page["filled"] < observation_grid.VARIANCE_CAP
        assert {
            name: f"{float(sympy.N(value, 30)):.4f}" for name, value in chain.items()
        } == {
            "reach": "17.7840",
            "pull_shift": "1.5811",
            "pull_cap": "19.3712",
            "slope_cap": "390.7623",
            "filled": "8.1290",
        }

    def test_each_page_figure_is_carried_to_the_next(self):
        # A chain computed from its own exact values would hide a figure the page
        # rounded the wrong way.
        chain = observation_grid.gap_filling_chain()
        page = observation_grid.PAGE_GAP_FILLING
        assert chain["pull_cap"] == page["reach"] + page["pull_shift"]
        assert chain["filled"] == (
            observation_grid.CERTIFIED_CAP
            + page["slope_cap"] * observation_grid.CERTIFIED_STEP / 2
        )

    @pytest.mark.parametrize("spread", threshold.SPREADS)
    def test_every_statement_holds_on_a_grid_over_the_rectangle(self, spread):
        report = observation_grid.rectangle_checks(spread, readings=41)
        assert tuple(report.slacks) == observation_grid.RECTANGLE_CHECKS
        assert min(report.slacks.values()) >= 0.0, report.slacks
        assert report.largest_variance <= float(observation_grid.CERTIFIED_CAP)

    @pytest.mark.parametrize("spread", [0.0, -0.7, float("nan")])
    def test_a_spread_that_is_not_positive_is_refused(self, spread):
        with pytest.raises(ValueError, match="positive"):
            observation_grid.rectangle_checks(spread, readings=3)

    def test_the_predictive_does_not_shrink_off_the_axis(self):
        # Lemma 3 asks for 0.1167. On the grid the ratio never falls below one.
        report = observation_grid.rectangle_checks(threshold.SPREADS[-1])
        assert report.smallest_ratio >= 1.0 - 1e-9
        assert f"{report.smallest_ratio:.4f}" == "1.0000"
        assert report.slacks["lemma"] == pytest.approx(
            report.smallest_ratio - float(observation_grid.LEMMA_FLOOR)
        )
