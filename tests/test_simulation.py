"""Scénario du simulateur : les incidents tombent aux moments annoncés, à toute taille."""

from collections import Counter

import pytest

from scripts.simulate_traffic import phase_de


@pytest.mark.parametrize("n", [300, 3000])
def test_phases_aux_parts_annoncees(n):
    phases = Counter(phase_de(i, n) for i in range(n))
    assert phases["derive_ext_source"] == n // 10
    assert phases["incident_integration"] == 3 * n // 100
    assert phase_de(0, n) == phase_de(n - 1, n) == "normal"
