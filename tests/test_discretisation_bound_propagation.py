"""Pages 50 to 70 of the discretisation-bound hand derivation: steps 2 and 3.

Every claim the module checks is asserted in its own `main`, so the write-up cannot
drift from the run. No total is evaluated there or here: `δ_box`, `δ_out`, `δ_lat` and
`δ_ref` are the owner's to run.
"""

from research.discretisation_bound import propagation


def test_it_runs_and_its_assertions_hold(capsys):
    propagation.main()
    printed = capsys.readouterr().out
    assert "0.7000  7.7542e-11 + 2.4e-16 <= 7.8e-11" in printed
    assert "gamma_1601 = 1.77747e-13 <= 1.78e-13 <= 2e-13" in printed
