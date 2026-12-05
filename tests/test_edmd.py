import math

import numpy as np
import pytest

from rpsgas import Gas, GasConfig, analysis, gillespie


def _gas(**kw):
    base = dict(N=300, packing=0.1, seed=11, equilibrate=5.0)
    base.update(kw)
    return Gas(GasConfig(**base))


def test_conservation_and_no_overlap():
    g = _gas(half_angle=(math.pi / 6, math.pi, math.pi / 2))
    e0 = g.kinetic_energy()
    g.run(200, sample_dt=0)
    assert g.kinetic_energy() == pytest.approx(e0, rel=1e-10)
    assert np.allclose(g.momentum(), 0, atol=1e-9)
    assert g.min_pair_distance() > 1 - 1e-9
    assert g.nsp.sum() == 300
    assert np.array_equal(g.nsp, np.bincount(g.species, minlength=3))


def test_dense_no_overlap():
    g = _gas(packing=0.45, N=200)
    g.run(20, sample_dt=0)
    assert g.min_pair_distance() > 1 - 1e-9


@pytest.mark.parametrize("phi", [0.05, 0.2])
def test_collision_rate_matches_enskog(phi):
    cfg = GasConfig(N=400, packing=phi, seed=5, equilibrate=5.0)
    g = Gas(cfg)
    T = 400 if phi < 0.1 else 120
    out = g.run(T, sample_dt=0)
    m = analysis.measured_rates(out, cfg, T)
    th = analysis.theory_for(cfg)
    # Enskog with the Henderson contact value is accurate to ~1-2% here
    assert m["z"] / th["z"] == pytest.approx(1.0, abs=0.035)


@pytest.mark.parametrize("crit,angles,Ea", [
    ("site", (math.pi / 6, math.pi / 2, 2.5), (0, 0, 0)),
    ("site", (math.pi / 3, math.pi, math.pi / 2), (1.0, 0.5, 0)),
    ("impact", (math.pi / 12, math.pi / 4, 1.2), (0, 0, 0)),
    ("impact", (math.pi / 6, math.pi / 2, math.pi / 3), (1.0, 0.5, 2.0)),
])
def test_dilute_steric_factor_matches_theory(crit, angles, Ea):
    cfg = GasConfig(N=600, packing=0.05, seed=3, criterion=crit,
                    half_angle=angles, Ea_over_kT=Ea, equilibrate=5.0)
    g = Gas(cfg)
    out = g.run(60, sample_dt=0)
    m = analysis.measured_rates(out, cfg, 60)
    th = analysis.theory_for(cfg)
    for k in range(3):
        if m["attempts"][k] > 50:
            err = max(m["sigma_err"][k], 1e-3)
            assert abs(m["sigma"][k] - th["sigma"][k]) < 4.5 * err


def test_gillespie_short_time_matches_rate_equations():
    K = np.array([0.5, 1.0, 0.8])
    N = 20000
    r = gillespie.run(np.array([8000, 6000, 6000]), K, t_max=0.5,
                      record_every=0.5, seed=1)
    from rpsgas import theory
    x = theory.solve_rate_equations(np.array([0.4, 0.3, 0.3]), K, np.array([0, 0.5]))
    assert np.allclose(r["counts"][-1] / N, x[-1], atol=0.01)


def test_shuffle_controls_conserve():
    g = _gas(N=300, packing=0.2)
    e0 = g.kinetic_energy()
    for what in ("velocities", "positions", "both"):
        g.run_with_shuffles(g.time + 20, every=2.0, what=what, sample_dt=1.0)
        assert g.kinetic_energy() == pytest.approx(e0, rel=1e-10)
        assert np.allclose(g.momentum(), 0, atol=1e-9)
        assert g.min_pair_distance() > 1 - 1e-9


def test_same_seed_is_bit_identical():
    import math
    cfg = dict(N=200, packing=0.1, seed=42, equilibrate=5.0,
               half_angle=(math.pi / 6, math.pi, math.pi / 2), rotation="diffusive", Dr=0.1)
    a = Gas(GasConfig(**cfg)).run(50, sample_dt=1.0)
    b = Gas(GasConfig(**cfg)).run(50, sample_dt=1.0)
    assert np.array_equal(a["counts"], b["counts"])
    assert a["collisions"] == b["collisions"]


def test_gillespie_same_seed_is_identical():
    K = np.array([1 / 6, 1.0, 0.5])
    a = gillespie.ensemble(np.array([30, 10, 60]), K, 20, seed=3)
    b = gillespie.ensemble(np.array([30, 10, 60]), K, 20, seed=3)
    assert np.array_equal(a["t_first_extinction"], b["t_first_extinction"])
