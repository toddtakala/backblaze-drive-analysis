import pytest

from bbrel import redundancy


def test_dependence_one_is_the_independent_chain():
    assert redundancy.loss_rate(20, 3, 0.015, 7.0, dependence=1.0) == redundancy.loss_rate(20, 3, 0.015, 7.0)


def test_dependence_scales_the_loss_rate_by_its_power_m():
    base = redundancy.loss_rate(20, 3, 0.015, 7.0)
    # at small lam * rebuild time the chain is nearly always in state 0, so each of the m later steps scales once
    assert redundancy.loss_rate(20, 3, 0.015, 7.0, dependence=1.5) / base == pytest.approx(1.5 ** 3, rel=1e-3)
