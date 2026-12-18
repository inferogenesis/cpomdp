"""The discretisation-bound checks' shared numerics: sixty digits, and floats.

`lattice_sums` rebuilds the engine's state-lattice sums in `mpmath`, so that errors near
`1e−30` can be read. `predictive` evaluates `p*`, the exact posterior and `KL(y)` in
floats. Every later check of the hand derivation's Part 2 rests on one or the other, so
both are tied down here: the rebuild to the float engine, and the floats to the rebuild.
"""

import ast
import importlib
import inspect
import math
import pkgutil
import subprocess
import sys
import textwrap
import types

import mpmath
import numpy as np
import pytest
import sympy

import research.discretisation_bound
from research.discretisation_bound import cell, lattice_sums, predictive, symbolic
from research.explorations import threshold

LARGEST = len(cell.SPREADS) - 1
MP = lattice_sums.MP


def test_no_module_in_the_package_reports_a_warrant():
    # The package docstring says nothing here is the bound. A `run_checks` or a
    # `_SOURCE` is the shape that would let one be collected as a check. Walking the
    # package covers a module added later without a list to keep.
    names = [
        info.name
        for info in pkgutil.iter_modules(research.discretisation_bound.__path__)
    ]
    assert {"cell", "lattice_sums", "predictive", "symbolic"} <= set(names)
    for name in names:
        module = importlib.import_module(f"research.discretisation_bound.{name}")
        assert not hasattr(module, "run_checks"), name
        assert not any(attribute.endswith("_SOURCE") for attribute in dir(module)), name


def _run_stripped(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run Python with `-O`, which strips every `assert`."""
    return subprocess.run(
        [sys.executable, "-O", *arguments], capture_output=True, text=True, check=False
    )


def test_a_module_refuses_to_run_its_checks_with_assertions_stripped():
    # Every check in the package is an `assert`. Under `python -O` a module would
    # print its table and check nothing, so its `main` refuses instead.
    stripped = _run_stripped("-m", "research.discretisation_bound.lattice_sums")
    assert stripped.returncode != 0
    assert "RuntimeError" in stripped.stderr
    assert "python -O" in stripped.stderr
    assert "===" not in stripped.stdout


def test_importing_a_module_with_assertions_stripped_is_allowed():
    # Only running the checks needs assertions. The constants and helpers do not.
    stripped = _run_stripped("-c", "from research.discretisation_bound import cell")
    assert stripped.returncode == 0, stripped.stderr


def test_every_main_in_the_package_starts_by_requiring_assertions():
    # Walking the package covers a module added later without a list to keep.
    checked = []
    for info in pkgutil.iter_modules(research.discretisation_bound.__path__):
        module = importlib.import_module(f"research.discretisation_bound.{info.name}")
        if not hasattr(module, "main"):
            continue
        function = ast.parse(textwrap.dedent(inspect.getsource(module.main))).body[0]
        assert isinstance(function, ast.FunctionDef)
        docstring_lines = 1 if ast.get_docstring(function) is not None else 0
        first_statement = function.body[docstring_lines]
        assert ast.unparse(first_statement) == "cell.require_assertions()", info.name
        checked.append(info.name)
    assert {"prelims", "likelihood_strip", "prior_sums", "lattice_sums"} <= set(checked)


class TestTheSixtyDigitLattice:
    def test_the_private_context_leaves_the_global_precision_alone(self):
        before = mpmath.mp.dps
        lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LARGEST))
        assert mpmath.mp.dps == before
        assert MP.dps == lattice_sums.DIGITS == 60

    def test_a_decimal_string_is_read_exactly(self):
        assert lattice_sums.to_precise("5.8") == MP.mpf(29) / 5
        assert lattice_sums.to_precise(cell.STATE_STEP) == MP.mpf(3) / 200

    @pytest.mark.parametrize("inexact", [0.1, sympy.Float("0.1"), 2 * sympy.Float(3)])
    def test_a_float_is_refused_because_it_is_not_exact(self, inexact):
        with pytest.raises(TypeError, match="exact"):
            lattice_sums.to_precise(inexact)

    def test_a_symbol_is_refused_because_it_is_not_a_number(self):
        with pytest.raises(TypeError, match="exact"):
            lattice_sums.to_precise(sympy.Symbol("x"))

    @pytest.mark.parametrize("spread_index", [-1, len(cell.SPREADS)])
    def test_an_index_outside_the_declared_spreads_is_refused(self, spread_index):
        # Every check that takes an index turns it into a spread here. Python would
        # read -1 as the last spread and answer for the wrong one.
        with pytest.raises(IndexError, match="declared spreads"):
            lattice_sums.precise_spread(spread_index)
        with pytest.raises(IndexError, match="declared spreads"):
            lattice_sums.engine_departure(spread_index)

    def test_the_engine_comparison_needs_two_readings(self):
        with pytest.raises(ValueError, match="at least two"):
            lattice_sums.engine_departure(0, readings=1)

    def test_a_reading_the_engine_voids_is_not_counted_as_agreement(self, monkeypatch):
        # The engine marks a voided node's divergence NaN, and `max` drops a NaN. A
        # comparison that returned zero there would pass with nothing compared.
        readings = 5
        voided = types.SimpleNamespace(divergences=np.full(readings, np.nan))
        monkeypatch.setattr(
            "cpomdp._lab.reference.gap.averaged_inference_gap",
            lambda *arguments, **keywords: voided,
        )
        with pytest.raises(ValueError, match="not finite"):
            lattice_sums.engine_departure(LARGEST, readings=readings)

    def test_the_lattice_is_the_declared_one(self):
        spread = lattice_sums.precise_spread(LARGEST)
        sums = lattice_sums.rebuild_prior_sums(spread)
        step = 24 * spread / 1600
        roundoff = MP.mpf(10) ** -55
        assert len(sums.nodes) == threshold.DECLARED.state_nodes
        assert sums.nodes[0] == lattice_sums.RIDGE_MEAN - lattice_sums.state_reach(
            spread
        )
        assert abs(sums.nodes[-1] - (lattice_sums.RIDGE_MEAN + 12 * spread)) < roundoff
        assert (
            max(
                abs(after - before - step)
                for before, after in zip(sums.nodes, sums.nodes[1:], strict=False)
            )
            < roundoff
        )
        assert sums.weights[0] == sums.weights[-1] == step / 2
        assert set(sums.weights[1:-1]) == {step}
        nodes = lattice_sums.observation_nodes(spread)
        reach = lattice_sums.observation_reach(spread)
        assert len(nodes) == threshold.DECLARED.observation_nodes
        assert nodes[0] == lattice_sums.RIDGE_MEAN - reach
        assert abs(nodes[-1] - (lattice_sums.RIDGE_MEAN + reach)) < roundoff
        assert (
            abs(nodes[1] - nodes[0] - lattice_sums.observation_step(spread)) < roundoff
        )

    @pytest.mark.parametrize("spread_index", [0, 7, LARGEST])
    def test_the_rebuild_matches_the_float_engine(self, spread_index):
        # The sixty-digit margins mean nothing unless these are the engine's sums.
        departures = lattice_sums.engine_departure(spread_index)
        assert set(departures) == {"mean", "variance", "divergence"}
        assert max(departures.values()) < 1e-12, departures

    def test_the_module_runs_and_its_assertions_hold(self, capsys):
        lattice_sums.main()
        assert "sigma = 0.0050" in capsys.readouterr().out

    def test_the_prior_sums_do_not_depend_on_the_spread(self):
        # In prior widths the three prior sums are the same lattice sum at every spread.
        errors = set()
        for spread_index in range(len(cell.SPREADS)):
            sums = lattice_sums.rebuild_prior_sums(
                lattice_sums.precise_spread(spread_index)
            )
            errors.add(
                (
                    MP.nstr(sums.mass_error, 6),
                    MP.nstr(sums.second_error / sums.spread**2, 6),
                    MP.nstr(sums.variance / sums.spread**2 - 1, 6),
                )
            )
        assert errors == {("-3.56262e-33", "-5.20056e-31", "-5.16493e-31")}

    def test_the_first_moment_error_at_the_largest_spread(self):
        sums = lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LARGEST))
        assert MP.nstr(sums.first_error, 5) == "-1.1266e-32"

    def test_the_lattice_centres_the_prior_exactly(self):
        # The lattice is symmetric about the prior mean, so the grid mean has no error
        # for a later bound to be compared with.
        sums = lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LARGEST))
        assert abs(sums.mean - lattice_sums.RIDGE_MEAN) < MP.mpf(10) ** -50

    def test_the_node_errors_at_the_low_box_edge(self):
        sums = lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LARGEST))
        node = lattice_sums.rebuild_node_sums(
            sums, lattice_sums.observation_nodes(sums.spread)[0]
        )
        assert MP.nstr(node.cross_error, 4) == "-7.826e-18"
        assert MP.nstr(node.plug_in_mass_error, 4) == "-2.044e-19"
        assert MP.nstr(node.joint_error, 3) == "-4.8e-36"

    @pytest.mark.parametrize(
        "point",
        [
            sympy.Integer(0),
            sympy.Rational(1, 3),
            sympy.Integer(1),
            sympy.Rational(9, 2),
            sympy.Integer(12),
            sympy.Integer(40),
        ],
    )
    def test_the_symbolic_normal_agrees_with_the_sixty_digit_one(self, point):
        # The density and the tail are written twice, once for each kind of number.
        # This is what ties the two, so it is held to fifty digits and not to a float.
        tolerance = MP.mpf(10) ** -50
        precise_point = lattice_sums.to_precise(point)
        for by_symbol, at_sixty_digits in (
            (symbolic.standard_normal, lattice_sums.standard_normal),
            (symbolic.upper_tail, lattice_sums.upper_tail),
        ):
            expected = lattice_sums.to_precise(by_symbol(point))
            assert abs(at_sixty_digits(precise_point) / expected - 1) < tolerance


class TestTheSymbolicForms:
    def test_an_exact_number_is_read_to_the_nearest_float(self):
        assert symbolic.to_float(sympy.Rational(1, 3)) == 1 / 3
        assert symbolic.to_float(sympy.sqrt(10)) == math.sqrt(10)

    def test_a_difference_of_nearly_equal_terms_keeps_its_digits(self):
        # The terms cancel to forty figures and leave 1e-80. Taken term by term in
        # floats, roundoff near 1e-16 is all that would be left.
        small = sympy.Rational(1, 10**40)
        difference = (sympy.sqrt(2) + small) ** 2 - 2 - 2 * small * sympy.sqrt(2)
        assert symbolic.to_float(difference) == 1e-80

    def test_the_density_at_the_state_box_edge(self):
        edge_density = symbolic.to_float(symbolic.standard_normal(sympy.Integer(12)))
        assert f"{edge_density:.4e}" == "2.1464e-32"


class TestTheFloatQuadrature:
    @pytest.mark.parametrize("state", ["-3.2", "0", "3.1622776601683795", "9.75"])
    def test_the_noise_agrees_with_the_sixty_digit_one(self, state):
        # The float form reads its constants from the threshold module and the
        # sixty-digit form from the cell, so this is what would notice them part.
        floated = predictive.noise(float(state))
        precise = float(lattice_sums.noise(lattice_sums.to_precise(state)))
        assert math.isclose(floated, precise, rel_tol=1e-15)

    @pytest.mark.parametrize("offset", [-14.0, 0.0, 14.0])
    def test_the_predictive_agrees_with_the_sixty_digit_one(self, offset):
        precise = float(
            lattice_sums.predictive_density(
                lattice_sums.precise_spread(LARGEST),
                lattice_sums.RIDGE_MEAN + MP.mpf(offset),
            )
        )
        floated = predictive.density(
            threshold.SPREADS[LARGEST], threshold.RIDGE_MEAN + offset
        )
        assert math.isclose(floated.real, precise, rel_tol=1e-10)
        assert floated.imag == 0.0

    def test_the_posterior_log_density_is_the_log_of_the_predictive(self):
        reading = threshold.RIDGE_MEAN + 3.0
        assert math.isclose(
            predictive.posterior(0.7, reading).log_density,
            math.log(predictive.density(0.7, reading).real),
            rel_tol=1e-10,
        )

    def test_the_divergence_agrees_with_the_sixty_digit_one(self):
        # The rebuild's cross integral plus log p* is the same KL, from the grid's own
        # plug-in moments. Step 1.6's Part B pins those within 1e-29 of the exact ones.
        sums = lattice_sums.rebuild_prior_sums(lattice_sums.precise_spread(LARGEST))
        for offset in (-6.0, 0.0, 9.0):
            node = lattice_sums.rebuild_node_sums(
                sums, lattice_sums.RIDGE_MEAN + MP.mpf(offset)
            )
            precise = float(node.cross_integral + MP.log(node.predictive))
            floated = predictive.divergence(
                threshold.SPREADS[LARGEST], threshold.RIDGE_MEAN + offset
            )
            assert math.isclose(floated, precise, rel_tol=1e-9, abs_tol=1e-12)

    def test_the_divergence_is_the_definition_on_the_state_axis(self):
        # KL(q || p(x|y)) summed over states, against the split the module uses.
        spread = 0.7
        reading = threshold.RIDGE_MEAN + 2.0
        mean, variance = predictive.plug_in_moments(spread, reading)
        states = threshold.RIDGE_MEAN + spread * predictive.STANDARD_NODES
        step = spread * predictive.STANDARD_STEP
        plug_in = np.exp(-((states - mean) ** 2) / (2 * variance)) / math.sqrt(
            2 * math.pi * variance
        )
        posterior_density = predictive.posterior(spread, reading).weights / step
        kept = plug_in > 1e-300
        direct = float(
            np.sum(
                plug_in[kept]
                * (np.log(plug_in[kept]) - np.log(posterior_density[kept]))
            )
            * step
        )
        assert math.isclose(
            direct, predictive.divergence(spread, reading), rel_tol=1e-8
        )

    @pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
    def test_the_constant_piece_keeps_its_value_whatever_the_states_dtype(self, dtype):
        # An integer array of states must not truncate the constant to an integer.
        spread = 0.7
        reading = 4.0
        mean, variance = predictive.plug_in_moments(spread, reading)
        states = np.arange(-3, 4).astype(dtype)
        pieces = predictive.log_ratio_pieces(states, reading, mean, variance, spread)
        expected = math.log(2 * math.pi * spread**2 / variance) / 2
        assert pieces["constant"].shape == states.shape
        assert pieces["constant"].dtype == np.float64
        assert np.all(pieces["constant"] == expected)
        assert f"{expected:.4f}" == "1.0285"

    def test_the_plug_in_moments_are_the_kalman_update_at_the_frozen_noise(self):
        mean, variance = predictive.plug_in_moments(0.7, threshold.RIDGE_MEAN + 4.0)
        gain = 0.49 / 2.49
        assert math.isclose(mean, threshold.RIDGE_MEAN + gain * 4.0, rel_tol=1e-15)
        assert math.isclose(variance, 0.49 * 2.0 / 2.49, rel_tol=1e-15)

    def test_the_reach_is_nine_predictive_spreads(self):
        assert math.isclose(
            predictive.observation_reach(0.7), 9.0 * math.sqrt(2.49), rel_tol=1e-15
        )
        assert math.isclose(
            predictive.observation_reach(0.7),
            float(lattice_sums.observation_reach(lattice_sums.precise_spread(LARGEST))),
            rel_tol=1e-15,
        )
