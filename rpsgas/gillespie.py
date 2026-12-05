"""Exact stochastic simulation (Gillespie SSA) of the well-mixed model.

This is the zero-correlation reference for the gas: every pair of particles is
equally likely to collide at any instant, and a collision between attacker i
and its prey converts the prey with probability sigma_i. Reactions:

    R + S -> 2R   at rate (K_R / (N-1)) n_R n_S
    P + R -> 2P   at rate (K_P / (N-1)) n_P n_R
    S + P -> 2S   at rate (K_S / (N-1)) n_S n_P

With K_i = z (N-1) sigma_i this has exactly the per-pair reactive rate of the
gas, z sigma_i, so the two models share time units.
"""
from __future__ import annotations

import numpy as np
from numba import njit

PREY = np.array([2, 0, 1])


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _run_to_extinction(n0, K, N, t_max, record_every):
    """Run until one species remains (fixation) or t_max.

    Returns (t_first_extinction, first_extinct_species, t_fixation, winner,
    times, counts) where times/counts are a thinned trajectory.
    """
    prey = np.array([2, 0, 1])
    n = n0.copy()
    t = 0.0
    t_first = -1.0
    first_ext = -1
    t_fix = -1.0
    winner = -1
    cap = 1 + int(t_max / record_every) + 2 if record_every > 0 else 1
    times = np.empty(cap)
    counts = np.empty((cap, 3), dtype=np.int64)
    rec = 0
    next_rec = 0.0
    c = K / (N - 1.0)
    a = np.zeros(3)
    while t < t_max:
        if record_every > 0:
            while next_rec <= t and rec < cap:
                times[rec] = next_rec
                counts[rec] = n
                rec += 1
                next_rec += record_every
        for i in range(3):
            a[i] = c[i] * n[i] * n[prey[i]]
        a0 = a[0] + a[1] + a[2]
        if a0 <= 0.0:
            break
        t_new = t - np.log(np.random.random()) / a0
        if t_new > t_max:
            # no event before t_max: state is unchanged up to t_max
            if record_every > 0:
                while next_rec <= t_max and rec < cap:
                    times[rec] = next_rec
                    counts[rec] = n
                    rec += 1
                    next_rec += record_every
            break
        t = t_new
        u = np.random.random() * a0
        if u < a[0]:
            k = 0
        elif u < a[0] + a[1]:
            k = 1
        else:
            k = 2
        n[k] += 1
        n[prey[k]] -= 1
        if n[prey[k]] == 0 and t_first < 0:
            t_first = t
            first_ext = prey[k]
        nz = 0
        for i in range(3):
            if n[i] > 0:
                nz += 1
        if nz == 1:
            t_fix = t
            for i in range(3):
                if n[i] > 0:
                    winner = i
            break
    return t_first, first_ext, t_fix, winner, times[:rec], counts[:rec]


def run(n0, K, t_max=np.inf, record_every=0.0, seed=None):
    """One trajectory. n0: initial counts (R, P, S); K: rate constants."""
    if seed is not None:
        _seed(int(seed))
    n0 = np.asarray(n0, dtype=np.int64)
    N = float(n0.sum())
    tm = 1e300 if not np.isfinite(t_max) else float(t_max)
    if record_every > 0 and not np.isfinite(t_max):
        raise ValueError("record_every needs a finite t_max")
    t1, e1, tf, w, ts, cs = _run_to_extinction(n0, np.asarray(K, float), N,
                                               tm, float(record_every))
    return dict(t_first_extinction=t1, first_extinct=e1, t_fixation=tf,
                winner=w, times=ts, counts=cs)


@njit(cache=True)
def _ensemble(n0, K, N, n_runs, seed):
    np.random.seed(seed)
    out = np.empty((n_runs, 4))
    for r in range(n_runs):
        t1, e1, tf, w, _, _ = _run_to_extinction(n0, K, N, 1e300, 0.0)
        out[r, 0] = t1
        out[r, 1] = e1
        out[r, 2] = tf
        out[r, 3] = w
    return out


def ensemble(n0, K, n_runs, seed=0):
    """Many independent runs to fixation. Returns structured dict of arrays."""
    n0 = np.asarray(n0, dtype=np.int64)
    out = _ensemble(n0, np.asarray(K, float), float(n0.sum()), int(n_runs),
                    int(seed))
    return dict(t_first_extinction=out[:, 0], first_extinct=out[:, 1].astype(int),
                t_fixation=out[:, 2], winner=out[:, 3].astype(int))
