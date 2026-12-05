import math

import numpy as np
import pytest

from rpsgas import theory as th


def test_impact_reduces_to_line_of_centres():
    # all impact angles allowed: classic exp(-Ea/kT)
    for e in (0.1, 0.5, 1.0, 3.0):
        assert th.sigma_impact(math.pi / 2, e) == pytest.approx(math.exp(-e), rel=1e-8)


def test_impact_no_barrier_is_sine():
    for phi in (0.1, 0.5, 1.0, 1.5):
        assert th.sigma_impact(phi, 0.0) == pytest.approx(math.sin(phi))


def test_site_factor():
    assert th.sigma_site(math.pi) == pytest.approx(1.0)
    assert th.sigma_site(math.pi / 6, 1.0) == pytest.approx(math.exp(-1) / 6)


def test_fixed_point_is_stationary():
    K = np.array([0.2, 1.0, 0.5])
    xs = th.fixed_point(K)
    assert np.allclose(th.rhs(xs, K), 0, atol=1e-14)
    assert xs.sum() == pytest.approx(1)


def test_H_conserved_and_naive_not():
    K = np.array([1 / 6, 1.0, 0.5])
    t = np.linspace(0, 80, 2000)
    x = th.solve_rate_equations(np.array([0.5, 0.3, 0.2]), K, t)
    h = th.H(x, K)
    assert np.ptp(h) < 1e-8
    assert np.ptp(th.H_naive(x)) > 0.5


def test_symmetric_H_is_ln_rps():
    K = np.ones(3)
    x = np.array([0.2, 0.5, 0.3])
    assert th.H(x, K) == pytest.approx((th.H_naive(x) + 3 * math.log(3)) / 3)


def test_linear_frequency_symmetric():
    assert th.linear_frequency(np.ones(3)) == pytest.approx(1 / math.sqrt(3))


def test_extinction_theory_scales_linearly():
    K = np.ones(3)
    tab = th.orbit_table(K, n_levels=40, gap_min=1e-9)
    t1 = th.extinction_time_theory(K, 1000, np.ones(3) / 3, tab)
    t2 = th.extinction_time_theory(K, 4000, np.ones(3) / 3, tab)
    # linear up to slow logarithmic corrections
    assert 3.6 < t2 / t1 < 4.6
