"""Pages 20 to 25 of the discretisation-bound hand derivation: the prior-side tails.

Every number the RESULT and CLARIFICATION of 2026-12-16 in
`research/discretisation_bound_hand_derivation.md` give for step 1.6, parts A to C, is
asserted here, so the write-up cannot drift from the run.

Each bound is asserted as an inequality in its own direction. Where a test fixes a
figure for one, an upper bound's figure is the computed value rounded up and a lower
bound's is rounded down.
"""

import pytest
import sympy

from research.discretisation_bound import cell, lattice_sums, prior_tails, symbolic
from research.discretisation_bound.symbolic import to_float


def test_it_runs_and_its_assertions_hold(capsys):
    prior_tails.main()
    printed = capsys.readouterr().out
    assert "rows (b) and (c) on the page, 4.5e-32 and 1.1e-30, round down" in printed
    assert "holds with 29 decades to spare" in printed
    assert "The tightest is m_pi's, by 0.086" in printed


class TestTheRegroupingAndTheLemmas:
    def test_the_box_sum_regroups(self):
        assert prior_tails.regrouping_residual() == 0

    @pytest.mark.parametrize("spread_index", [0, 7, len(cell.SPREADS) - 1])
    @pytest.mark.parametrize("name", prior_tails.ENVELOPES)
    def test_a_decreasing_envelope_node_sum_lies_below_its_integral(
        self, name, spread_index
    ):
        # Two of the envelopes depend on the spread. The module runs all fifteen.
        margin = prior_tails.lemma_one_margin(
            prior_tails.precise_envelope(name, cell.SPREADS[spread_index]),
            lattice_sums.to_precise(prior_tails.EDGE),
            lattice_sums.to_precise(cell.STATE_STEP),
        )
        assert margin > 0

    def test_a_tiny_envelope_is_summed_to_the_end(self):
        # The stopping rule is relative to the envelope's own integral. An absolute
        # floor would stop a tail this small after one node.
        precise = lattice_sums.MP
        edge, step = precise.mpf(45), lattice_sums.to_precise(cell.STATE_STEP)
        margin = prior_tails.lemma_one_margin(lattice_sums.standard_normal, edge, step)
        integral = lattice_sums.upper_tail(edge)
        node_sum = precise.fsum(
            lattice_sums.standard_normal(edge + number * step)
            for number in range(1, 4001)
        )
        longer_sum = integral - step * node_sum
        assert margin > 0
        assert abs(margin / longer_sum - 1) < precise.mpf(10) ** -40
        assert precise.nstr(margin, 3) == "5.03e-443"
        # What comes back is a lower bound: the nodes left out are taken off, so it
        # cannot sit above a sum carried further, beyond the quadrature's own error.
        assert margin - longer_sum <= precise.mpf(10) ** -50 * integral

    def test_an_envelope_that_rises_fails_the_lemma(self):
        # Lemma 1 needs a falling envelope. This one peaks three steps past the edge.
        precise = lattice_sums.MP
        margin = prior_tails.lemma_one_margin(
            lambda position: (
                precise.mpf(10) ** -500 * precise.exp(-((position - 3) ** 2))
            ),
            precise.mpf(0),
            precise.mpf(1),
        )
        assert margin < 0

    def test_an_envelope_that_falls_too_slowly_is_reported_as_unsettled(self):
        # 1/(1 + t^2) falls and its node sum converges, so the lemma holds for it.
        # Summing node by node cannot reach sixty digits on it, and the check says so.
        precise = lattice_sums.MP
        with pytest.raises(ArithmeticError, match="not settled"):
            prior_tails.lemma_one_margin(
                lambda position: precise.mpf(1) / (1 + position**2),
                lattice_sums.to_precise(prior_tails.EDGE),
                lattice_sums.to_precise(cell.STATE_STEP),
            )

    def test_the_two_tail_moments_by_integration(self):
        assert prior_tails.tail_moment_residuals() == (0, 0)

    def test_the_tail_is_below_the_density_over_the_edge(self):
        slope, limit = prior_tails.mills_ratio_residuals()
        assert slope == 0
        assert limit == 0


class TestPartATheFourPriorSideTails:
    def test_each_slope_is_as_the_notes_write_it(self):
        residuals = prior_tails.envelope_slope_residuals()
        assert set(residuals) == set(prior_tails.ENVELOPES)
        assert all(residual == 0 for residual in residuals.values())

    def test_each_slope_bracket_is_negative_past_the_edge(self):
        brackets = prior_tails.slope_brackets_past_edge()
        assert set(brackets) == {"first_moment", "second_moment"}
        for name, bracket in brackets.items():
            assert all(
                coefficient.is_negative for coefficient in bracket.all_coeffs()
            ), name

    @pytest.mark.parametrize("name", prior_tails.ENVELOPES)
    def test_each_envelope_is_even_in_the_position(self, name):
        # Both tails use one envelope, so it has to bound the left tail as well.
        point = sympy.Rational(25, 2)
        spread = cell.LARGEST_SPREAD
        right = prior_tails.envelope(name, point, spread)
        assert prior_tails.envelope(name, -point, spread) == right
        precise_envelope = prior_tails.precise_envelope(name, spread)
        precise_point = lattice_sums.to_precise(point)
        assert precise_envelope(-precise_point) == precise_envelope(precise_point)

    def test_the_first_moment_envelope_at_the_left_edge(self):
        # (mu* + 12 sigma) phi(12) at sigma = 0.7, as the page's |t| gives.
        ratio = prior_tails.envelope(
            "first_moment", -prior_tails.EDGE, cell.LARGEST_SPREAD
        ) / symbolic.standard_normal(prior_tails.EDGE)
        assert f"{to_float(ratio):.2f}" == "11.56"

    def test_the_second_moment_envelope_dominates_past_the_edge(self):
        assert prior_tails.envelope_domination_residual() == 0

    @pytest.mark.parametrize("name", prior_tails.ENVELOPES)
    def test_the_precise_envelope_is_the_symbolic_one(self, name):
        # At sixty digits a rational printed as a float would show at the 17th.
        position = sympy.Rational("12.345")
        by_symbol = lattice_sums.to_precise(
            prior_tails.envelope(name, position, cell.LARGEST_SPREAD)
        )
        by_function = prior_tails.precise_envelope(name, cell.LARGEST_SPREAD)(
            lattice_sums.to_precise(position)
        )
        assert abs(by_function / by_symbol - 1) < lattice_sums.MP.mpf(10) ** -50

    def test_the_tails_at_the_largest_spread(self):
        tails = prior_tails.tail_bounds(cell.LARGEST_SPREAD)
        assert f"{to_float(tails['mass']):.5e}" == "3.89926e-33"
        assert f"{to_float(tails['first_moment']):.5e}" == "4.50844e-32"
        assert f"{to_float(tails['second_moment']):.5e}" == "1.10754e-30"
        assert f"{to_float(tails['joint']):.5e}" == "1.55558e-33"

    def test_the_safe_pins(self):
        tails = prior_tails.tail_bounds(cell.LARGEST_SPREAD)
        assert to_float(tails["mass"]) <= 3.9e-33
        assert to_float(tails["first_moment"]) <= 4.6e-32
        assert to_float(tails["second_moment"]) <= 1.2e-30
        assert to_float(tails["joint"]) <= 1.6e-33

    def test_two_of_the_page_figures_round_down(self):
        tails = prior_tails.tail_bounds(cell.LARGEST_SPREAD)
        figures = prior_tails.PAGE_FIGURES
        assert to_float(tails["first_moment"]) > figures["first_moment_tails"]
        assert to_float(tails["second_moment"]) > (figures["second_moment_tails"])

    def test_the_second_moment_tail_scales_with_the_variance(self):
        ratios = {
            f"{to_float(tails['second_moment'] / value**2):.5e}"
            for value in cell.SPREADS
            for tails in [prior_tails.tail_bounds(value)]
        }
        assert ratios == {"2.26029e-30"}


class TestASpreadThatIsNotPositive:
    # Several bounds change value when the spread's sign flips, so a negative spread
    # gives a smaller number that bounds nothing.
    @pytest.mark.parametrize("spread", [sympy.Integer(0), sympy.Rational(-7, 10)])
    def test_it_is_refused_wherever_a_bound_is_built(self, spread):
        point = sympy.Integer(12)
        for build in (
            lambda: prior_tails.envelope("first_moment", point, spread),
            lambda: prior_tails.precise_envelope("first_moment", spread),
            lambda: prior_tails.tail_bounds(spread),
            lambda: prior_tails.pin_bounds(spread),
            lambda: prior_tails.edge_distance(spread),
            lambda: prior_tails.edge_distance_move(spread),
        ):
            with pytest.raises(ValueError, match="positive"):
                build()

    def test_a_symbol_of_unknown_sign_passes(self):
        cell.require_positive(sympy.Symbol("sigma"), "the prior spread")

    @pytest.mark.parametrize(
        "quantity",
        [
            0.0,
            -0.7,
            float("nan"),
            float("inf"),
            sympy.Integer(0),
            sympy.Rational(-7, 10),
            sympy.nan,
            sympy.Float("nan"),
            sympy.oo,
            sympy.Symbol("s", negative=True),
        ],
    )
    def test_the_guard_refuses_a_number_that_is_not_positive_and_finite(self, quantity):
        with pytest.raises(ValueError, match="the split L has to be positive"):
            cell.require_positive(quantity, "the split L")

    @pytest.mark.parametrize(
        "quantity",
        [0.7, sympy.Rational(7, 10), sympy.sqrt(2), sympy.Symbol("s", positive=True)],
    )
    def test_the_guard_passes_a_positive_number_or_symbol(self, quantity):
        cell.require_positive(quantity, "the split L")

    def test_a_nan_spread_does_not_reach_a_bound(self):
        with pytest.raises(ValueError, match="positive"):
            prior_tails.tail_bounds(sympy.nan)


class TestPartBTheGridPriorMoments:
    def test_the_four_rearrangements(self):
        assert prior_tails.mean_offset_residual() == 0
        assert prior_tails.variance_ratio_residual() == 0
        assert prior_tails.frozen_noise_residual() == 0
        assert prior_tails.gain_ratio_residual() == 0

    @pytest.mark.parametrize("spread", cell.SPREADS)
    def test_the_pins_hold_at_every_spread(self, spread):
        pins = prior_tails.pin_bounds(spread)
        assert to_float(pins["mean"]) <= 6e-32
        assert to_float(pins["variance"]) <= 2.265e-30
        assert to_float(pins["noise"]) <= 4e-32
        assert to_float(pins["mean_sum"]) <= 6.33
        assert to_float(pins["gain"]) <= 1e-29

    def test_the_pins_at_the_largest_spread(self):
        pins = prior_tails.pin_bounds(cell.LARGEST_SPREAD)
        assert f"{to_float(pins['mean']):.5e}" == "5.74149e-32"
        assert f"{to_float(pins['variance']):.5e}" == "2.26418e-30"
        assert f"{to_float(pins['noise']):.5e}" == "3.63124e-32"


class TestPartCWhereThePlugInPosteriorSits:
    def test_the_closed_forms(self):
        assert prior_tails.edge_distance_residuals() == {
            "pulled_reach": 0,
            "plug_in_deviation": 0,
            "edge_distance": 0,
            "slope": 0,
        }

    def test_the_edge_distance_by_spread(self):
        distances = [
            to_float(prior_tails.edge_distance(value)) for value in cell.SPREADS
        ]
        assert distances == sorted(distances, reverse=True)
        assert f"{distances[0]:.4f}" == "11.9683"
        assert f"{distances[8]:.4f}" == "11.4854"
        assert f"{distances[11]:.4f}" == "10.6305"
        assert f"{distances[13]:.4f}" == "9.5750"
        assert f"{distances[14]:.4f}" == "8.9348"

    def test_the_page_rounds_two_of_them_up(self):
        # The edge distance is used as a lower bound, so it has to round down.
        unsafe = [
            spread_index
            for spread_index, drafted in prior_tails.PAGE_EDGE_DISTANCES.items()
            if drafted > to_float(prior_tails.edge_distance(cell.SPREADS[spread_index]))
        ]
        assert unsafe == [0, 8]

    @pytest.mark.parametrize("spread_index", [0, 7, 14])
    def test_the_pins_barely_move_it(self, spread_index):
        assert prior_tails.edge_distance_move(cell.SPREADS[spread_index]) < 1e-27


class TestAgainstThePriorSumsAtSixtyDigits:
    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_an_index_outside_the_declared_spreads_is_refused(self, spread_index):
        # Python would read -1 as the last spread and answer for the wrong one.
        with pytest.raises(IndexError, match="declared spreads"):
            prior_tails.prior_margins(spread_index)

    def test_the_table_at_the_largest_spread(self):
        # Lattice error beside bound, as the RESULT tabulates them.
        precise = lattice_sums.MP
        sums = lattice_sums.rebuild_prior_sums(
            lattice_sums.precise_spread(len(cell.SPREADS) - 1)
        )
        tails = prior_tails.tail_bounds(cell.LARGEST_SPREAD)
        assert precise.nstr(sums.mass_error, 6) == "-3.56262e-33"
        assert f"{to_float(tails['mass']):.5e}" == "3.89926e-33"
        assert precise.nstr(sums.first_error, 5) == "-1.1266e-32"
        assert f"{to_float(tails['first_moment']):.5e}" == "4.50844e-32"
        assert precise.nstr(sums.second_error / sums.spread**2, 6) == "-5.20056e-31"
        relative_bound = tails["second_moment"] / cell.LARGEST_SPREAD**2
        assert f"{to_float(relative_bound):.5e}" == "2.26029e-30"
        assert precise.nstr(sums.variance / sums.spread**2 - 1, 4) == "-5.165e-31"

    @pytest.mark.parametrize("spread_index", range(len(cell.SPREADS)))
    def test_every_error_sits_under_its_bound(self, spread_index):
        margins = prior_tails.prior_margins(spread_index)
        assert min(margins.values()) >= 0.0, margins
        assert f"{margins['mass']:.3f}" == "0.086"
        assert min(margins.values()) == margins["mass"]
