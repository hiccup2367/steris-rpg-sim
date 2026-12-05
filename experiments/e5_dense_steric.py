"""E5. Steric factors renormalised by density and rotational dynamics.

In a dilute gas every collision samples a fresh, uniformly random site
orientation, so sigma = alpha/pi exactly. In a dense gas a particle rattles
in a cage and re-collides with the same neighbours; if its orientation has
not changed (slow rotation), a wrongly facing site fails again and again.
That correlation lowers the effective reactive rate of species with narrow
cones (rock) relative to wide ones (paper), which shifts the fixed point x*.

We measure the effective rate constant of each attacker,
    K_eff_i = (N-1) * successes_i / int n_i n_prey(i) dt,
and report K_eff_i / K_MF_i with K_MF from Enskog theory, for packing
fractions 0.05..0.5 and four orientation dynamics:
  frozen    no rotation at all
  free      free rotation with thermal angular velocity (smooth disks)
  slow      rotational diffusion only, D_r = 0.02 (in units of kT/(m d^2))^1/2/d
  resample  orientation re-drawn after every collision (mean-field limit)
"""
import math
from dataclasses import replace

import numpy as np

from common import (parse, style, save_json, FIGS, INK, INK2, SPC, NAMES,
                    ASYM_ANGLES, counts_at, Timer)
from rpsgas import Gas, GasConfig, analysis, theory

MODES = {"frozen": dict(rotation="frozen"),
         "slow": dict(rotation="diffusive", Dr=0.02),
         "free": dict(rotation="free"),
         "resample": dict(rotation="resample")}


def k_eff(out, cfg):
    t = out["times"]
    c = out["counts"].astype(float)
    prey = [2, 0, 1]
    K = np.empty(3)
    for i in range(3):
        I = np.trapezoid(c[:, i] * c[:, prey[i]], t)
        K[i] = out["successes"][i] * (cfg.N - 1) / I
    return K


def main():
    a = parse(__doc__)
    q = a.quick
    N = 400 if q else 1500
    phis = [0.05, 0.2, 0.4] if q else [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    seeds = range(2 if q else 6)
    sig = theory.steric_factors("site", ASYM_ANGLES)
    xs = theory.fixed_point(sig)
    rows = []
    with Timer():
        for mode, kw in MODES.items():
            for phi in phis:
                vals = []
                att = []
                for s in seeds:
                    cfg = GasConfig(N=N, packing=phi, counts=tuple(int(v) for v in counts_at(xs, N)),
                                    half_angle=ASYM_ANGLES, seed=s, equilibrate=10, **kw)
                    th = analysis.theory_for(cfg)
                    unit = th["z"] * (N - 1)
                    g = Gas(cfg)
                    out = g.run(12.0 / unit, sample_dt=0.02 / unit)
                    vals.append(k_eff(out, cfg) / th["K"])
                    att.append(analysis.measured_rates(out, cfg, 12.0 / unit)["sigma"] / th["sigma"])
                v = np.array(vals)
                at = np.array(att)
                rows.append(dict(mode=mode, phi=phi, ratio=v.mean(0),
                                 ratio_se=v.std(0, ddof=1) / math.sqrt(len(v)),
                                 per_attempt=at.mean(0)))
                print(f"  {mode:8s} phi={phi:.2f} K_eff/K_MF = {np.round(v.mean(0), 3)}", flush=True)
    save_json("e5_dense_steric.json", dict(rows=rows, sigma=sig, x_star=xs, N=N))
    plot(rows, sig)


def plot(rows, sig):
    import matplotlib.pyplot as plt
    style()
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.3))
    get = lambda mode: [r for r in rows if r["mode"] == mode]
    p = np.array([r["phi"] for r in get("resample")])
    R = np.array([r["ratio"] for r in get("resample")])
    Rse = np.array([r["ratio_se"] for r in get("resample")])
    ax = axs[0]
    for k in range(3):
        ax.errorbar(p, R[:, k], yerr=Rse[:, k], fmt="o-", color=SPC[k], mec="white", ms=7,
                    lw=1.5, label=NAMES[k])
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xlabel("packing fraction  $\\phi$")
    ax.set_ylabel("$K_{eff}/K_{MF}$  (orientations re-drawn)")
    ax.set_title("(a) Mixing deficit without orientation memory")
    ax.legend(fontsize=8, loc="lower left")
    ax = axs[1]
    mstyle = {"frozen": ("o", "-"), "slow": ("s", "--"), "free": ("^", ":")}
    for k in (0, 2):
        for mode, (m, ls) in mstyle.items():
            rr = get(mode)
            y = np.array([r["ratio"][k] for r in rr]) / R[:, k]
            e = y * np.sqrt((np.array([r["ratio_se"][k] for r in rr]) / np.array([r["ratio"][k] for r in rr])) ** 2
                            + (Rse[:, k] / R[:, k]) ** 2)
            ax.errorbar(p, y, yerr=e, fmt=m + ls, color=SPC[k], mec="white", ms=6, lw=1.3,
                        label=f"{NAMES[k]}, {mode}")
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xlabel("packing fraction  $\\phi$")
    ax.set_ylabel("$K_{eff}$ / $K_{eff}$(re-drawn orientations)")
    ax.set_title("(b) Orientation-memory penalty")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.text(0.98, 0.97, "paper reacts on any contact,\nso its factor is exactly 1", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=INK2)
    ax = axs[2]
    for mode, ls in (("resample", ":"), ("frozen", "-")):
        X = np.array([theory.fixed_point(np.asarray(sig) * np.asarray(r["ratio"])) for r in get(mode)])
        for k in range(3):
            ax.plot(p, X[:, k], ("o" if mode == "frozen" else "D") + ls, color=SPC[k], mec="white",
                    ms=6, lw=1.4, label=NAMES[k] if mode == "frozen" else None)
    xs = theory.fixed_point(sig)
    for k in range(3):
        ax.axhline(xs[k], color=SPC[k], lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel("packing fraction  $\\phi$")
    ax.set_ylabel("coexistence point x* from measured rates")
    ax.set_title("(c) Density shifts the coexistence point")
    ax.legend(fontsize=8, loc="center", bbox_to_anchor=(0.5, 0.68), ncol=3,
              title="solid: frozen sites\ndotted: re-drawn\ndashed: dilute theory", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig5_dense_steric.png")
    print("saved fig5_dense_steric.png")


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        import json, os
        from common import DATA
        d = json.load(open(os.path.join(DATA, "e5_dense_steric.json")))
        plot(d["rows"], d["sigma"])
    else:
        main()
