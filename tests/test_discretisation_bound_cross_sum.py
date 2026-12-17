"""Pages 13 to 19 of the discretisation-bound hand derivation: the cross sum.

Every number the RESULT and CLARIFICATION of 2026-12-16 in
`research/discretisation_bound_hand_derivation.md` give for step 1.5 is asserted here,
so the write-up cannot drift from the run.

Running the module is checking it: every claim it prints is asserted inside it. These
call the same functions so a failure names the claim rather than the whole run.
"""

import math

import numpy as np
import pytest
import sympy

from research.discretisation_bound import cell, cross_sum, predictive
from research.explorations import threshold


def test_it_runs_and_its_assertions_hold(capsys):
    cross_sum.main()
    printed = capsys.readouterr().out
    assert "figures on the page that round the unsafe way: 9" in printed
    assert "the log-error is nondecreasing on both sides of the crossover" in printed


class TestTheIntegrand:
    def test_the_sum_splits_into_the_cross_sum_and_two_masses(self):
        assert cross_sum.split_residual() == 0

    def test_the_five_pieces_sum_to_the_log_ratio(self):
        assert cross_sum.pieces_residual() == 0

    def test_the_noise_floor_at_both_caps(self):
        # The page computes with 1.58. The declared cap is sqrt(10)/2.
        assert cross_sum.noise_floor(cross_sum.AS_WRITTEN_CAP) == sympy.Rational(
            18759, 25000
        )
        assert cross_sum.noise_floor(cell.STRIP_CAP) == sympy.Rational(3, 4)

    def test_the_offset_second_moment(self):
        assert cross_sum.offset_second_moment_residual() == 0

    @pytest.mark.parametrize("height", [0.0, 0.4])
    def test_the_float_pieces_are_the_symbolic_ones(self, height):
        # The line integrals use the float pieces and the identity uses the symbolic
        # ones, so the two forms have to be the same five functions.
        spread = threshold.SPREADS[-1]
        reading = threshold.RIDGE_MEAN + 1.3
        mean, variance = predictive.plug_in_moments(spread, reading)
        state = threshold.RIDGE_MEAN - 0.6 + 1j * height
        by_float = predictive.log_ratio_pieces(
            np.asarray(state), reading, mean, variance, spread
        )
        by_symbol = cross_sum.pieces(
            *(
                sympy.sympify(value)
                for value in (state, reading, mean, variance, spread)
            )
        )
        assert set(by_float) == set(by_symbol) == set(cross_sum.PIECES)
        for name in cross_sum.PIECES:
            assert complex(by_float[name]) == pytest.approx(
                complex(by_symbol[name].evalf(20)), rel=1e-12
            ), name


class TestWhatTheBoundsLeanOn:
    def test_the_two_mean_identities(self):
        assert cross_sum.mean_identity_residuals() == (0, 0)

    def test_the_gain_and_precision_caps_have_nonnegative_remainders(self):
        assert cross_sum.gain_cap_residual() == 0
        assert cross_sum.precision_cap_residual() == 0

    @pytest.mark.parametrize("spread", threshold.SPREADS)
    def test_every_row_holds_on_the_engine_moments(self, spread):
        slacks = cross_sum.engine_row_slacks(spread)
        # R-hat >= 1 holds by the form of R and has no row.
        assert set(slacks) == {
            "prior_offset",
            "variance_floor",
            "variance_cap",
            "gain",
            "plug_in_variance",
            "plug_in_precision",
            "reading_offset",
            "mean_offset",
        }
        assert min(slacks.values()) >= 0.0, slacks


class TestEachPieceBound:
    @pytest.mark.parametrize("index", [0, 9, 12, 14])
    @pytest.mark.parametrize("fraction", [0.0, 0.5, 0.999, -0.999])
    def test_the_line_integrals_sit_under_the_bounds(self, index, fraction):
        spread = threshold.SPREADS[index]
        reach = predictive.observation_reach(spread)
        for offset in (-reach, 0.0, reach):
            ratios = cross_sum.piece_integral_ratios(
                spread, threshold.RIDGE_MEAN + offset, fraction
            )
            assert max(ratios.values()) <= 1.0, ratios

    def test_the_log_noise_argument_is_not_small_where_the_mass_is(self):
        # The page calls t = 0.1(u^2 + a^2) "always small". The plug-in Gaussian has
        # its mass near the prior mean, where t is over one.
        argument = cell.CURVATURE * (cell.RIDGE_MEAN**2 + cross_sum.AS_WRITTEN_CAP**2)
        assert f"{float(argument):.2f}" == "1.25"

    @pytest.mark.parametrize("height_fraction", [1.0, -1.0, 1.5, float("nan")])
    def test_a_height_outside_the_strip_is_refused(self, height_fraction):
        # A ValueError and not an assert, so the refusal survives `python -O`.
        with pytest.raises(ValueError, match="inside the strip"):
            cross_sum.piece_integral_ratios(0.7, threshold.RIDGE_MEAN, height_fraction)


class TestTheRouteBConstant:
    def test_there_is_a_bound_for_each_piece(self):
        bounds = cross_sum.piece_bounds(cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP)
        assert tuple(bounds) == cross_sum.PIECES
        column = cross_sum.table_column(cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP)
        for name in cross_sum.PIECES:
            assert float(bounds[name].evalf(30)) == column[name], name

    def test_the_line_integral_bound_is_the_growth_times_the_total(self):
        spread, strip = cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP
        column = cross_sum.table_column(spread, strip)
        bound = float(cross_sum.line_integral_bound(spread, strip).evalf(30))
        assert bound == pytest.approx(
            math.exp(column["growth"]) * column["total"], rel=1e-12
        )

    def test_the_log_error_is_route_b_at_the_declared_state_step(self):
        spread, strip = cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP
        column = cross_sum.table_column(spread, strip)
        log_error = float(cross_sum.log_error_bound(spread, strip).evalf(30))
        assert log_error == column["log_error"]
        # ln(2M) - 2 pi a/h_x, with the term the theorem's "- 1" adds below 1e-400.
        by_hand = math.log(2.0) + column["growth"] + math.log(column["total"])
        assert log_error == pytest.approx(by_hand - column["rate"], abs=1e-9)


class TestTheTable:
    def test_as_written_below_the_crossover(self):
        column = cross_sum.table_column(
            cross_sum.AS_WRITTEN_CROSSOVER, cross_sum.AS_WRITTEN_CAP
        )
        assert f"{column['constant']:.4f}" == "1.2717"
        assert f"{column['posterior']:.4f}" == "101.7482"
        assert f"{column['prior']:.3f}" == "176.684"
        assert f"{column['log_noise']:.4f}" == "2.6622"
        assert f"{column['likelihood']:.3f}" == "145.749"
        assert f"{column['total']:.3f}" == "428.115"
        assert f"{column['growth']:.4f}" == "101.2482"
        assert f"{column['rate']:.2f}" == "4188.79"
        assert f"{column['log_error']:.3f}" == "-4080.789"

    def test_as_written_at_the_largest_spread(self):
        column = cross_sum.table_column(cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP)
        assert f"{column['constant']:.4f}" == "1.3751"
        assert f"{column['posterior']:.4f}" == "6.8429"
        assert f"{column['prior']:.3f}" == "246.464"
        assert f"{column['log_noise']:.3f}" == "18.385"
        assert f"{column['likelihood']:.3f}" == "342.713"
        assert f"{column['total']:.2f}" == "615.78"
        assert f"{column['growth']:.4f}" == "6.3429"
        assert f"{column['rate']:.2f}" == "945.47"
        assert f"{column['log_error']:.3f}" == "-932.011"

    def test_at_the_declared_cap(self):
        below = cross_sum.table_column(cell.CROSSOVER_SPREAD, cell.STRIP_CAP)
        largest = cross_sum.table_column(cell.LARGEST_SPREAD, cell.STRIP_CAP)
        assert f"{below['constant']:.4f}" == "1.2717"
        assert f"{below['posterior']:.2f}" == "101.75"
        assert f"{below['growth']:.2f}" == "101.25"
        assert f"{below['rate']:.2f}" == "4188.79"
        assert f"{largest['constant']:.4f}" == "1.3751"
        assert f"{below['prior']:.3f}" == "176.724"
        assert f"{below['log_noise']:.4f}" == "2.6639"
        assert f"{below['likelihood']:.2f}" == "145.85"
        assert f"{below['total']:.2f}" == "428.26"
        assert f"{below['log_error']:.3f}" == "-4080.787"
        assert f"{largest['posterior']:.4f}" == "6.8520"
        assert f"{largest['prior']:.3f}" == "246.468"
        assert f"{largest['log_noise']:.3f}" == "18.385"
        assert f"{largest['likelihood']:.3f}" == "342.880"
        assert f"{largest['growth']:.4f}" == "6.3520"
        assert f"{largest['total']:.2f}" == "615.96"
        assert f"{largest['rate']:.2f}" == "946.15"
        assert f"{largest['log_error']:.3f}" == "-932.683"

    def test_the_error_lines_hold_as_written(self):
        # "< e^-4080" and "< e^-932". The second holds by 0.011 nats.
        below = cross_sum.table_column(
            cross_sum.AS_WRITTEN_CROSSOVER, cross_sum.AS_WRITTEN_CAP
        )
        largest = cross_sum.table_column(cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP)
        assert below["log_error"] < cross_sum.PAGE_NINETEEN["below"]["log_error"]
        assert largest["log_error"] < cross_sum.PAGE_NINETEEN["largest"]["log_error"]
        assert largest["log_error"] > -932.02

    def test_nine_figures_on_the_page_round_the_unsafe_way(self):
        assert cross_sum.unsafe_page_figures() == [
            ("below", "constant"),
            ("below", "likelihood"),
            ("below", "log_noise"),
            ("below", "rate"),
            ("below", "total"),
            ("largest", "growth"),
            ("largest", "likelihood"),
            ("largest", "posterior"),
            ("largest", "rate"),
        ]

    def test_the_crossover_as_written_is_not_a_declared_spread(self):
        assert sympy.Rational(158, 1000) == cross_sum.AS_WRITTEN_CROSSOVER
        assert cross_sum.AS_WRITTEN_CROSSOVER not in cell.SPREADS

    def test_the_error_in_decades_under_either_cap(self):
        # "below e^-932, about 10^-404.8, at the worst spread under either cap".
        assert f"{-932 / math.log(10):.1f}" == "-404.8"
        for cap in (cross_sum.AS_WRITTEN_CAP, cell.STRIP_CAP):
            column = cross_sum.table_column(cell.LARGEST_SPREAD, cap)
            assert column["log_error"] < -932

    def test_the_growth_exponent_is_the_two_terms_the_page_writes(self):
        spread, strip = sympy.symbols("sigma a", positive=True)
        assert (
            sympy.simplify(
                cross_sum.growth_exponent(spread, strip)
                - (strip**2 / spread**2 + strip**2 / 2)
            )
            == 0
        )


class TestTwoColumnsCoverFifteenSpreads:
    def test_the_largest_spread_is_the_worst_of_the_fifteen(self):
        errors = [
            cross_sum.table_column(value, cross_sum.strip_as_written(value))[
                "log_error"
            ]
            for value in cell.SPREADS
        ]
        assert errors == sorted(errors)
        assert f"{errors[0]:.3f}" == "-4082.361"

    def test_the_total_on_the_ten_spreads_below_the_crossover(self):
        totals = [
            cross_sum.table_column(value, cross_sum.strip_as_written(value))["total"]
            for value in cell.SPREADS[:10]
        ]
        assert f"{min(totals):.2f}" == "309.40"
        assert f"{max(totals):.2f}" == "386.57"

    def test_the_total_tops_out_just_over_the_page_figure(self):
        # "B stays between 309 and 428". The lower end holds from the smallest
        # declared spread up. At 0.158 exactly the total is 428.11.
        smallest = cross_sum.table_column(
            cell.SPREADS[0], cross_sum.strip_as_written(cell.SPREADS[0])
        )
        top = cross_sum.table_column(
            cross_sum.AS_WRITTEN_CROSSOVER, cross_sum.AS_WRITTEN_CAP
        )
        assert smallest["total"] >= 309.0
        assert 428.0 < top["total"] <= 428.2

    def test_the_scan_between_the_declared_spreads(self):
        crossover = float(cross_sum.AS_WRITTEN_CROSSOVER)
        totals, below = cross_sum.covering_scan(
            cross_sum.AS_WRITTEN_CAP, float(cell.SPREADS[0]), crossover, 801
        )
        _, above = cross_sum.covering_scan(
            cross_sum.AS_WRITTEN_CAP, crossover, float(cell.LARGEST_SPREAD), 801
        )
        assert np.all(np.diff(totals) > 0.0)
        assert f"{totals[0]:.2f}" == "309.40"
        assert f"{totals[-1]:.2f}" == "428.11"
        assert np.all(np.diff(below) >= 0.0)
        assert np.all(np.diff(above) >= 0.0)

    def test_the_scan_agrees_with_the_table_at_its_ends(self):
        _, errors = cross_sum.covering_scan(
            cross_sum.AS_WRITTEN_CAP,
            float(cross_sum.AS_WRITTEN_CROSSOVER),
            float(cell.LARGEST_SPREAD),
            3,
        )
        largest = cross_sum.table_column(cell.LARGEST_SPREAD, cross_sum.AS_WRITTEN_CAP)
        assert errors[-1] == pytest.approx(largest["log_error"], abs=1e-9)

    def test_the_two_term_form_turns_at_a_different_spread_from_the_page(self):
        # The page gives 0.005.
        assert f"{cross_sum.approximate_turning_point():.4f}" == "0.0075"


class TestAgainstAMeasuredError:
    @pytest.mark.parametrize("step_in_spreads", cross_sum.VISIBLE_STEPS)
    def test_the_bound_sits_above_the_trapezoid_error(self, step_in_spreads):
        measured, bound = cross_sum.visible_trapezoid_error(step_in_spreads)
        assert 1e-11 < measured <= bound
