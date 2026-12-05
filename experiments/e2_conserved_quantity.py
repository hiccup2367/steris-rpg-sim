"""E2. What happens to the conserved quantity under asymmetric sterics.

Mean-field prediction: with K_i = z (N-1) sigma_i the conserved quantity is
    H = sum_i x*_i ln(x_i / x*_i),   x*_i proportional to sigma_prey(i),
so ln(r p s) (conserved for symmetric sterics) now oscillates, and the
time-averaged composition moves from (1/3,1/3,1/3) to x*.
At finite N, H drifts down at rate mu(H)/N (Ito drift), which the
orbit-averaged theory predicts with no fitted parameters.

Time unit: one collision per particle, 1/(z(N-1)).
"""
import math

import numpy as np

from common import (parse, style, save_json, FIGS, INK, INK2, SPC, NAMES,
                    ASYM_ANGLES, equal_counts, counts_at, Timer)
from rpsgas import Gas, GasConfig, analysis, gillespie, theory


def mean_path(K, H0, N, t, table=None):
    """Deterministic mean path of H under the Ito drift: t(H) = N int dH/|mu|."""
    tab = table or theory.orbit_table(K, n_levels=120, gap_min=1e-10)
    Hg = np.linspace(min(H0, 0.0), tab["H"].min(), 4000)
    mu = np.interp(Hg, tab["H"], tab["mu"])
    tt = np.concatenate([[0.0], np.cumsum(N * np.diff(-Hg) * 0.5 * (1 / -mu[1:] + 1 / -mu[:-1]))])
    out = np.interp(t, tt, Hg, right=np.nan)
    return out


def main():
    a = parse(__doc__)
    q = a.quick
    ang = ASYM_ANGLES
    sig = theory.steric_factors("site", ang)
    K = sig
    xs = theory.fixed_point(K)
    res = dict(sigma=sig, x_star=xs)

    # ---- (a,b) one trajectory, gas vs rate equations
    N1 = 4000
    cfg = GasConfig(N=N1, packing=5.0 / N1, counts=tuple(equal_counts(N1)),
                    half_angle=ang, seed=21, equilibrate=10)
    th = analysis.theory_for(cfg)
    unit = th["z"] * (N1 - 1)
    T = 60.0
    print("single trajectory")
    with Timer():
        g = Gas(cfg)
        o = g.run(T / unit, sample_dt=0.1 / unit)
    t = o["times"] * unit
    x = o["counts"] / N1
    xo = theory.solve_rate_equations(equal_counts(N1) / N1, K, t)
    res["traj"] = dict(t=t, x_gas=x, x_ode=xo)

    # ---- (c) ensemble drift of H: gas (fixed mixing) and Gillespie vs theory
    N2 = 1500
    nrun = 16 if q else 160
    tmax = 500.0
    n02 = counts_at(xs, N2)                       # start on the fixed point
    cfg2 = GasConfig(N=N2, packing=5.0 / N2, counts=tuple(int(v) for v in n02),
                     half_angle=ang, equilibrate=10)
    th2 = analysis.theory_for(cfg2)
    unit2 = th2["z"] * (N2 - 1)
    print("gas ensemble for H drift")
    with Timer():
        rs = analysis.gas_ensemble(cfg2, range(nrun), tmax / unit2, stop="none",
                                   sample_dt=1.0 / unit2, processes=a.procs)
    tg = rs[0]["times"] * unit2
    Hg = np.array([theory.H(r["counts"] / N2, K) for r in rs])
    print("gillespie ensemble")
    Hs = []
    with Timer():
        for s in range(10 * nrun):
            r = gillespie.run(n02, K, t_max=tmax, record_every=1.0, seed=s)
            h = theory.H(r["counts"] / N2, K)
            full = np.full(len(tg), -np.inf)     # runs stop at fixation
            full[: min(len(h), len(tg))] = h[: len(tg)]
            Hs.append(full)
    Hs = np.array(Hs)
    tab = theory.orbit_table(K, n_levels=120, gap_min=1e-10)
    Hth = mean_path(K, theory.H(n02 / N2, K), N2, tg)
    def alive_mean(Harr):
        fin = np.isfinite(Harr)
        alive = fin.mean(0)
        with np.errstate(invalid="ignore"):
            m = np.where(fin, Harr, 0).sum(0) / fin.sum(0)
        return m, alive
    mg, ag = alive_mean(Hg)
    ms, as_ = alive_mean(Hs)
    res["drift"] = dict(t=tg, gas_mean=mg, gas_alive=ag, gil_mean=ms[: len(tg)],
                        gil_alive=as_[: len(tg)], theory=np.array(Hth), N=N2,
                        n_gas=nrun, n_gil=10 * nrun)

    # ---- (d) time-averaged composition vs x*
    print("time averages over a scan of rock's cone")
    N3 = 3000
    avg_rows = []
    with Timer():
        for fr in ([1 / 6, 1 / 2] if q else [1 / 12, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 1.0]):
            angs = (fr * math.pi, math.pi, math.pi / 2)
            c3 = GasConfig(N=N3, packing=5.0 / N3, counts=tuple(equal_counts(N3)),
                           half_angle=angs, seed=int(fr * 1000), equilibrate=10)
            t3 = analysis.theory_for(c3)
            u3 = t3["z"] * (N3 - 1)
            K3 = t3["sigma"]
            om = theory.linear_frequency(K3)
            Tw = 6 * 2 * math.pi / om                    # about six cycles
            o3 = Gas(c3).run(Tw / u3, sample_dt=0.05 / u3)
            cnt = o3["counts"] / N3
            alive = np.all(o3["counts"] > 0, axis=1)
            avg = cnt[alive].mean(0)
            # ODE average over the same window from the same start
            tt = np.linspace(0, Tw, 4000)
            xo3 = theory.solve_rate_equations(equal_counts(N3) / N3, K3, tt)
            avg_rows.append(dict(rock_angle=angs[0], sigma=K3, x_star=theory.fixed_point(K3),
                                 gas_avg=avg, ode_avg=xo3.mean(0),
                                 window=Tw, alive_frac=alive.mean()))
            print(f"  rock cone {fr:.3f} pi: x*={np.round(theory.fixed_point(K3),3)} gas avg={np.round(avg,3)}")
    res["averages"] = avg_rows
    save_json("e2_conserved_quantity.json", res)
    plot(res)


def plot(res):
    import matplotlib.pyplot as plt
    style()
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.2))
    tr = res["traj"]
    t = np.asarray(tr["t"])
    xg = np.asarray(tr["x_gas"])
    xo = np.asarray(tr["x_ode"])
    ax = axs[0, 0]
    for k in range(3):
        ax.plot(t, xg[:, k], color=SPC[k], lw=1.6, label=f"{NAMES[k]} (gas)")
        ax.plot(t, xo[:, k], color=SPC[k], lw=1.0, ls="--")
        ax.axhline(res["x_star"][k], color=SPC[k], lw=0.8, ls=":")
    ax.set_xlabel("time (collisions per particle)")
    ax.set_ylabel("species fraction")
    ax.set_title("(a) Gas (N = 4000) vs rate equations (dashed)")
    ax.legend(fontsize=8, loc="upper right")
    ax.text(0.01, 0.02, "dotted: steric fixed point x*", transform=ax.transAxes,
            fontsize=8, color=INK2)

    ax = axs[0, 1]
    K = np.asarray(res["sigma"])
    Hg = theory.H(xg, K)
    Hn = theory.H_naive(xg)
    Ho = theory.H(xo, K)
    Hno = theory.H_naive(xo)
    ax.plot(t, Hn - Hn[0], color=INK2, lw=1.4, label="ln(rps), gas")
    ax.plot(t, Hno - Hno[0], color=INK2, lw=1.0, ls="--", label="ln(rps), rate eqs")
    ax.plot(t, 10 * (Hg - Hg[0]), color=SPC[0], lw=1.8, label="H (steric weighted) x10, gas")
    ax.plot(t, 10 * (Ho - Ho[0]), color=SPC[0], lw=1.0, ls="--", label="H x10, rate eqs")
    ax.set_xlabel("time (collisions per particle)")
    ax.set_ylabel("change since t = 0")
    ax.set_title("(b) Which quantity is conserved")
    ax.legend(fontsize=8, loc="lower left")

    ax = axs[1, 0]
    d = res["drift"]
    tg = np.asarray(d["t"])
    for key, col, lab in (("gil_mean", INK2, f"well-mixed ({d['n_gil']} runs)"),
                          ("gas_mean", SPC[0], f"gas ({d['n_gas']} runs)")):
        m = np.asarray(d[key], float)
        alive = np.asarray(d["gas_alive" if key == "gas_mean" else "gil_alive"])
        ok = alive >= 0.8
        ax.plot(tg[ok], m[ok], color=col, lw=1.8, label=lab)
    tth = np.asarray(d["theory"], float)
    ax.plot(tg[ok], tth[ok], color=SPC[1], lw=1.5, ls="--", label="theory: dH/dt = mu(H)/N")
    ax.set_xlabel("time (collisions per particle)")
    ax.set_ylabel("<H>  (runs with all species alive)")
    ax.set_title(f"(c) Finite-N drift of H from x*, N = {d['N']}")
    ax.legend(fontsize=8, loc="lower left")
    ax.text(0.99, 0.97, "curves stop when 20% of runs\nhave lost a species", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=INK2)

    ax = axs[1, 1]
    av = res["averages"]
    for k in range(3):
        for j, r in enumerate(av):
            full = r["alive_frac"] >= 1.0
            ax.plot(r["x_star"][k], r["gas_avg"][k], "o", color=SPC[k], ms=7,
                    mec="white" if full else SPC[k], mfc=SPC[k] if full else "white",
                    label=NAMES[k] if j == 1 else None)
    ax.text(0.99, 0.02, "hollow: a species went extinct inside\nthe averaging window (narrowest cone)",
            transform=ax.transAxes, ha="right", fontsize=7.5, color=INK2)
    ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=1, ls="--")
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls=":")
    ax.text(0.79, 1 / 3 + 0.01, "symmetric 1/3", ha="right", fontsize=7.5, color=INK2)
    ax.set_xlabel("predicted x*  (proportional to sigma of the prey)")
    ax.set_ylabel("time-averaged fraction in the gas")
    ax.set_title("(d) Time averages sit at the steric fixed point")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig2_conserved_quantity.png")
    print("saved fig2_conserved_quantity.png")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        import json, os
        from common import DATA
        r = json.load(open(os.path.join(DATA, "e2_conserved_quantity.json")))
        d = r["drift"]
        n0 = counts_at(np.asarray(r["x_star"]), d["N"])
        d["theory"] = mean_path(np.asarray(r["sigma"]), theory.H(n0 / d["N"], np.asarray(r["sigma"])),
                                d["N"], np.asarray(d["t"]))
        save_json("e2_conserved_quantity.json", r)
        plot(r)
    else:
        main()
