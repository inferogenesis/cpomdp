"""Pages 44 to 49 of the discretisation-bound hand derivation: the integrand sizes.

Every number the RESULT and CLARIFICATION of 2026-12-28 in
`research/discretisation_bound_hand_derivation.md` give for step 1.8, parts E and F, is
asserted in the module's own `main`, so the write-up cannot drift from the run. The one
exception is the sixty-digit trapezoid error on `p*`, which is over the suite's slow
threshold and is asserted here.
"""

import pytest

from research.discretisation_bound import cell, integrand_sizes
from research.discretisation_bound.lattice_sums import MP

LAST_INDEX = len(cell.SPREADS) - 1


def test_it_runs_and_its_assertions_hold(capsys):
    integrand_sizes.main()
    printed = capsys.readouterr().out
    assert "K rises with sigma to 49/249" in printed
    assert "end-point terms 6.29e-11, remainder 1.47e-11" in printed


@pytest.mark.slow
@pytest.mark.parametrize(
    ("spread_index", "error", "margin"),
    [(0, "-3.12e-21", 7e5), (12, "-1.67e-17", 400), (LAST_INDEX, "-2.71e-14", 26)],
)
def test_the_actual_trapezoid_error_on_the_denominator(spread_index, error, margin):
    size = integrand_sizes.sizes(spread_index)
    bound = integrand_sizes.trapezoid_bound(
        spread_index, size.denominator_edge, size.denominator
    )
    actual = integrand_sizes.denominator_trapezoid_error(spread_index)
    assert MP.nstr(actual, 3) == error
    assert bound.total / abs(actual) > margin
