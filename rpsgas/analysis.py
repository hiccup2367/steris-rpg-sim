"""Helpers that connect simulations to theory and run ensembles."""
from __future__ import annotations

import math
import os
from dataclasses import replace
from multiprocessing import get_context

import numpy as np

from . import theory
from .edmd import Gas, GasConfig


def theory_for(cfg: GasConfig, enskog=True):
    """Mean-field predictions for a gas configuration."""
    sigma = theory.steric_factors(cfg.criterion, cfg.half_angle, cfg.Ea_over_kT)
    L = cfg.box_length()
    z = theory.pair_collision_rate(cfg.N, L, cfg.d, cfg.kT, cfg.m, enskog)
    K = z * (cfg.N - 1) * sigma
    return dict(sigma=sigma, z=z, K=K, L=L,
                phi=theory.packing_fraction(cfg.N, L, cfg.d),
                x_star=theory.fixed_point(K),
                omega=theory.linear_frequency(K))


def measured_rates(out, cfg: GasConfig, duration):
    """Per-pair collision rate and per-attacker steric factor from a run."""
    N = cfg.N
    z_meas = out["collisions"] / (0.5 * N * (N - 1) * duration)
    att = np.asarray(out["attempts"], float)
    suc = np.asarray(out["successes"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = suc / att
        sig_err = np.sqrt(sig * (1 - sig) / att)
    return dict(z=z_meas, sigma=sig, sigma_err=sig_err, attempts=att,
                successes=suc)


def bootstrap_mean_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, x.size)).mean(axis=1)
    return float(x.mean()), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def _one_run(args):
    cfg, t_max, stop, sample_dt, shuffle = args
    g = Gas(cfg)
    if shuffle is None:
        out = g.run(t_max, sample_dt=sample_dt, stop=stop)
    else:
        what, every = shuffle
        out = g.run_with_shuffles(t_max, every, what, sample_dt=sample_dt, stop=stop)
    keep = {k: out[k] for k in ("t_first_extinction", "t_fixation", "first_extinct",
                                "winner", "collisions", "attempts", "successes",
                                "status", "t_end")}
    if sample_dt > 0:
        keep["times"] = out["times"]
        keep["counts"] = out["counts"]
    keep["seed"] = cfg.seed
    return keep


def gas_ensemble(cfg: GasConfig, seeds, t_max, stop="fixation", sample_dt=0.0,
                 processes=None, shuffle=None):
    """Run independent gas simulations in parallel (one per seed).

    shuffle: None, or (what, every) to apply Gas.shuffle(what) every
    'every' time units (decorrelation control).
    """
    jobs = [(replace(cfg, seed=int(s)), float(t_max), stop, sample_dt, shuffle)
            for s in seeds]
    processes = processes or os.cpu_count() or 1
    if processes == 1:
        return [_one_run(j) for j in jobs]
    with get_context("fork").Pool(processes) as pool:
        return pool.map(_one_run, jobs, chunksize=1)
