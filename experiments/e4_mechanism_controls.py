"""E4. Why the gas outlives the well-mixed model: decorrelation controls.

For a fixed N we follow the ensemble mean of the conserved quantity H (which
only drifts because of finite-N noise) under four versions of the gas:
  none        the unmodified gas
  velocities  velocities permuted among all particles every collision time
              (removes species-speed correlations, keeps spatial structure)
  positions   positions permuted among all particles every collision time
              (removes spatial structure, keeps species-speed correlations)
  both        both permuted (should reproduce the well-mixed model)
plus the Gillespie well-mixed reference. Panel (d) shows the species kinetic
temperatures oscillating with the population cycle.
"""
import math

import numpy as np

from common import (parse, style, save_json, FIGS, INK, INK2, SPC, NAMES,
                    ASYM_ANGLES, SYM_ANGLES, counts_at, Timer)
from rpsgas import Gas, GasConfig, analysis, gillespie, theory

CONTROLS = ("none", "velocities", "positions", "both")


def ensemble_H(cfg, K, nruns, T, dt, control, procs):
    th = analysis.theory_for(cfg)
    unit = th["z"] * (cfg.N - 1)
    shuffle = None if control == "none" else (control, 1.0 / unit)
    res = analysis.gas_ensemble(cfg, range(nruns), (T + 0.5 * dt) / unit, stop="none",
                                sample_dt=dt / unit, processes=procs, shuffle=shuffle)
    n = min(len(r["times"]) for r in res)
    H = np.array([theory.H(r["counts"][:n] / cfg.N, K) for r in res])
    return res[0]["times"][:n] * unit, H


def summarize(H):
    fin = np.isfinite(H)
    with np.errstate(invalid="ignore"):
        m = np.where(fin, H, 0).sum(0) / fin.sum(0)
        se = np.sqrt(np.where(fin, (H - m) ** 2, 0).sum(0) / np.maximum(fin.sum(0) - 1, 1) / fin.sum(0))
    return m, se, fin.mean(0)


def main():
    a = parse(__doc__)
    q = a.quick
    N = 1000                    # large enough that runs rarely go extinct in the window
    nr = 12 if q else 100
    panels = [("symmetric, phi = 0.0125", SYM_ANGLES, 0.0125, 100.0),
              ("symmetric, phi = 0.10", SYM_ANGLES, 0.10, 100.0),
              ("asymmetric, phi = 0.0125", ASYM_ANGLES, 0.0125, 150.0)]
    out = {}
    for name, ang, phi, T in panels:
        sig = theory.steric_factors("site", ang)
        xs = theory.fixed_point(sig)
        n0 = counts_at(xs, N)
        cfg = GasConfig(N=N, packing=phi, counts=tuple(int(v) for v in n0),
                        half_angle=ang, equilibrate=10)
        dt = 5.0
        block = dict()
        print(name)
        with Timer():
            for c in CONTROLS:
                t, H = ensemble_H(cfg, sig, nr, T, dt, c, a.procs)
                block[c] = dict(zip(("mean", "se", "alive"), summarize(H)))
                print(f"  {c:10s} <H>(T) = {block[c]['mean'][-1]:.3f}")
            Hs = []
            for s in range(10 * nr):
                r = gillespie.run(n0, sig, t_max=T + 0.5 * dt, record_every=dt, seed=s)
                h = np.full(len(t), -np.inf)
                hh = theory.H(r["counts"] / N, sig)[: len(t)]
                h[: len(hh)] = hh
                Hs.append(h)
            block["well-mixed"] = dict(zip(("mean", "se", "alive"), summarize(np.array(Hs))))
            print(f"  well-mixed <H>(T) = {block['well-mixed']['mean'][-1]:.3f}")
        block["t"] = t
        out[name] = block

    # species temperatures through a cycle
    print("species temperatures")
    cfg = GasConfig(N=3000, packing=0.0125, half_angle=SYM_ANGLES, seed=3, equilibrate=10)
    g = Gas(cfg)
    unit = analysis.theory_for(cfg)["z"] * (cfg.N - 1)
    rows = []
    with Timer():
        for k in range(160 if not q else 40):
            g.run(g.time + 0.25 / unit, sample_dt=0)
            T_i = [0.5 * np.mean(np.sum(g.vel[g.species == i] ** 2, axis=1)) if g.nsp[i] else np.nan
                   for i in range(3)]
            rows.append(np.r_[g.time * unit, g.nsp / cfg.N, T_i])
    out["temperatures"] = np.array(rows)
    save_json("e4_mechanism_controls.json", out)
    plot(out)


def plot(out):
    import matplotlib.pyplot as plt
    style()
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    cols = {"none": SPC[0], "velocities": SPC[1], "positions": SPC[2], "both": INK,
            "well-mixed": INK2}
    lss = {"none": "-", "velocities": "-", "positions": "-", "both": "-", "well-mixed": "--"}
    labs = {"none": "gas", "velocities": "gas, velocities shuffled",
            "positions": "gas, positions shuffled", "both": "gas, both shuffled",
            "well-mixed": "well-mixed (Gillespie)"}
    keys = [k for k in out if k != "temperatures"]
    for ax, key, tag in zip(axs, keys, "abc"):
        b = out[key]
        t = np.asarray(b["t"])
        for c in ("well-mixed", "both", "velocities", "positions", "none"):
            m = np.asarray(b[c]["mean"], float)
            se = np.asarray(b[c]["se"], float)
            ok = np.asarray(b[c]["alive"]) >= 0.8
            ax.plot(t[ok], m[ok], lss[c], color=cols[c], lw=1.8, label=labs[c])
            ax.fill_between(t[ok], (m - se)[ok], (m + se)[ok], color=cols[c], alpha=0.15, lw=0)
        ax.set_xlabel("time (collisions per particle)")
        ax.set_ylabel("<H>, N = 1000")
        ax.set_title(f"({tag}) " + key.replace("phi", "$\\phi$"))
    axs[0].legend(fontsize=7.5, loc="lower left")
    T = np.asarray(out["temperatures"])
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig4_mechanism_controls.png")

    # separate small figure for temperatures (one axis per quantity)
    fig, axs = plt.subplots(2, 1, figsize=(7, 5.2), sharex=True)
    for k in range(3):
        axs[0].plot(T[:, 0], T[:, 1 + k], color=SPC[k], lw=1.6, label=NAMES[k])
        axs[1].plot(T[:, 0], T[:, 4 + k], color=SPC[k], lw=1.6, label=NAMES[k])
    axs[1].axhline(1, color=INK2, lw=1, ls="--")
    axs[0].set_ylabel("species fraction")
    axs[1].set_ylabel("species temperature  $T_i/T$")
    axs[1].set_xlabel("time (collisions per particle)")
    axs[0].set_title("Species kinetic temperatures follow the cycle (N = 3000, $\\phi$ = 0.0125)")
    axs[0].legend(fontsize=8, loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig4b_species_temperatures.png")
    print("saved fig4 figures")


if __name__ == "__main__":
    main()
