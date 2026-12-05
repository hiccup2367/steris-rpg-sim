"""E1. Validate the gas engine against kinetic theory.

(a) collision rate per pair vs packing fraction, against Enskog theory
(b) measured steric factor vs cone half-angle, site and impact criteria
(c) measured steric factor vs activation energy
"""
import math
from dataclasses import replace

import numpy as np

from common import (parse, style, save_json, FIGS, INK, INK2, SPC, Timer)
from rpsgas import Gas, GasConfig, analysis, theory


def run_case(cfg, T):
    g = Gas(cfg)
    out = g.run(T, sample_dt=0)
    return analysis.measured_rates(out, cfg, T), analysis.theory_for(cfg)


def main():
    a = parse(__doc__)
    q = a.quick
    N = 300 if q else 1000
    res = {}

    print("(a) collision rate vs packing")
    phis = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    rows = []
    with Timer():
        for phi in phis:
            ratios = []
            for s in range(1 if q else 4):
                cfg = GasConfig(N=N, packing=phi, seed=100 + s, equilibrate=10)
                th = analysis.theory_for(cfg)
                coll_per_t = 0.5 * N * (N - 1) * th["z"]
                T = (2e4 if q else 1.5e5) / coll_per_t
                m, _ = run_case(cfg, T)
                ratios.append(m["z"] / th["z"])
                ideal = theory.pair_collision_rate(N, th["L"], 1, enskog=False)
            r = np.array(ratios)
            rows.append(dict(phi=phi, ratio_mean=r.mean(),
                             ratio_sem=r.std(ddof=1) / math.sqrt(len(r)) if len(r) > 1 else np.nan,
                             chi=theory.enskog_chi(phi),
                             ratio_ideal=float(r.mean() * th["z"] / ideal)))
            print(f"  phi={phi}: z/z_Enskog={r.mean():.4f}")
    res["collision_rate"] = rows

    print("(b) steric factor vs angle")
    base = GasConfig(N=N, packing=0.05, seed=7, equilibrate=10)
    T = 30 if q else 150
    site, imp = [], []
    with Timer():
        for frac in [1 / 12, 1 / 6, 1 / 4, 1 / 3, 1 / 2, 2 / 3, 5 / 6, 1.0]:
            al = frac * math.pi
            cfg = replace(base, criterion="site", half_angle=(al, al, al))
            m, th = run_case(cfg, T)
            site.append(dict(angle=al, attempts=m["attempts"].sum(),
                             sigma=m["successes"].sum() / m["attempts"].sum(),
                             theory=th["sigma"][0]))
        for frac in [1 / 24, 1 / 12, 1 / 8, 1 / 6, 1 / 4, 1 / 3, 5 / 12, 1 / 2]:
            al = frac * math.pi
            cfg = replace(base, criterion="impact", half_angle=(al, al, al))
            m, th = run_case(cfg, T)
            imp.append(dict(angle=al, attempts=m["attempts"].sum(),
                            sigma=m["successes"].sum() / m["attempts"].sum(),
                            theory=th["sigma"][0]))
    res["site"] = site
    res["impact"] = imp

    print("(c) steric factor vs activation energy")
    ea_rows = []
    with Timer():
        for Ea in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
            for crit, ang in (("site", math.pi / 2), ("impact", math.pi / 4)):
                cfg = replace(base, criterion=crit, half_angle=(ang,) * 3,
                              Ea_over_kT=(Ea,) * 3)
                m, th = run_case(cfg, T)
                ea_rows.append(dict(Ea=Ea, criterion=crit, angle=ang,
                                    attempts=m["attempts"].sum(),
                                    sigma=m["successes"].sum() / m["attempts"].sum(),
                                    theory=th["sigma"][0]))
    res["activation"] = ea_rows
    save_json("e1_validation.json", res)

    # ---------------- figure
    import matplotlib.pyplot as plt
    style()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    p = np.array([r["phi"] for r in rows])
    y = np.array([r["ratio_mean"] for r in rows])
    e = np.array([r["ratio_sem"] for r in rows])
    yi = np.array([r["ratio_ideal"] for r in rows])
    ax[0].axhline(1, color=INK2, lw=1, ls="--")
    ax[0].errorbar(p, y, yerr=np.nan_to_num(e), fmt="o", color=SPC[0], ms=6,
                   label="measured / Enskog")
    ax[0].plot(p, yi, "s", color=SPC[1], ms=6, label="measured / ideal gas")
    ax[0].set_xlabel("packing fraction  $\\phi$")
    ax[0].set_ylabel("collision rate ratio")
    ax[0].set_title("(a) Collision rate")
    ax[0].legend(loc="upper left")

    xx = np.linspace(0.01, math.pi, 200)
    ax[1].plot(xx, xx / math.pi, color=SPC[0], lw=1.5, label="site theory  $\\alpha/\\pi$")
    xi = np.linspace(0.01, math.pi / 2, 200)
    ax[1].plot(xi, np.sin(xi), color=SPC[2], lw=1.5, label="impact theory  $\\sin\\phi_c$")
    for rows_, c, lab in ((site, SPC[0], "site (sim)"), (imp, SPC[2], "impact (sim)")):
        ang = np.array([r["angle"] for r in rows_])
        s = np.array([r["sigma"] for r in rows_])
        n = np.array([r["attempts"] for r in rows_])
        ax[1].errorbar(ang, s, yerr=np.sqrt(s * (1 - s) / n), fmt="o", color=c,
                       mec="white", mew=1, ms=7, label=lab)
    ax[1].set_xlabel("half-angle (rad)")
    ax[1].set_ylabel("steric factor  $\\sigma$")
    ax[1].set_title("(b) Geometry")
    ax[1].legend(loc="lower right")

    for crit, c, ang in (("site", SPC[0], math.pi / 2), ("impact", SPC[2], math.pi / 4)):
        rr = [r for r in ea_rows if r["criterion"] == crit]
        E = np.array([r["Ea"] for r in rr])
        s = np.array([r["sigma"] for r in rr])
        n = np.array([r["attempts"] for r in rr])
        EE = np.linspace(0, 3.2, 100)
        thc = [theory.steric_factors(crit, (ang,) * 3, (v,) * 3)[0] for v in EE]
        ax[2].plot(EE, thc, color=c, lw=1.5, label=f"{crit} theory")
        ax[2].errorbar(E, s, yerr=np.sqrt(s * (1 - s) / n), fmt="o", color=c,
                       mec="white", mew=1, ms=7, label=f"{crit} (sim)")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("activation energy  $E_a/kT$")
    ax[2].set_ylabel("steric factor  $\\sigma$")
    ax[2].set_title("(c) Energy barrier")
    ax[2].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig1_validation.png")
    print("saved fig1_validation.png")


if __name__ == "__main__":
    main()
