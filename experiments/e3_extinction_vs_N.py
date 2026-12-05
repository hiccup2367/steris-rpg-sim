"""E3. Extinction times and survival probabilities vs system size N.

Gas protocols:
  fixed_density phi = 0.10 for all N (the physical thermodynamic limit).
  dilute        phi = 5/N (constant N*phi). Naively this keeps the ratio of box
                size to mixing length fixed, but the gas still outlives the
                well-mixed model by a growing factor; see E4 for the mechanism.
  shuffled      phi = 0.10 with species labels decorrelated from position and
                speed after every collision time (permute velocities and
                positions). This control should reproduce the well-mixed model.
Runs are capped (10x the well-mixed mean T1, 20x for dilute) and the censored
fraction is reported; censored runs enter the mean at the cap, so the reported
mean is a lower bound when anything is censored.

Two steric cases (symmetric: every species reacts on any contact;
asymmetric: rock pi/6 head-on, paper pi anywhere, scissors pi/2), two initial
conditions (equal thirds; the steric fixed point x*), three methods:
  gas       exact event-driven hard-disk simulation (phi = 0.10)
  gillespie well-mixed stochastic model with the same per-pair rates
  theory    orbit-averaged Fokker-Planck mean first-passage time

Time is reported in units of the mean free time 1/(z (N-1)), i.e. the number
of collisions per particle, so N and density drop out of the units.
"""
import math
import sys

import numpy as np

from common import (parse, style, save_json, FIGS, INK, INK2, SPC, NAMES,
                    ASYM_ANGLES, SYM_ANGLES, PACKING, equal_counts, counts_at,
                    Timer)
from rpsgas import GasConfig, analysis, gillespie, theory


PROTOS = ("fixed_density", "dilute", "shuffled")


def proto_N(proto, q):
    if q:
        return [50, 100, 200]
    if proto == "fixed_density":
        return [50, 100, 200, 400, 800, 1600]
    if proto == "dilute":
        return [50, 100, 200, 400]
    return [50, 100, 200, 400, 800]


def n_gas_runs(N, proto, q):
    if q:
        return 16
    table = {50: 400, 100: 400, 200: 300, 400: 200, 800: 100, 1600: 50}
    n = table[N]
    return n if proto == "fixed_density" else max(80, n // 2)


CACHE = None


def cached(name, fn):
    """Cache finished ensembles so an interrupted run resumes where it stopped."""
    import os, pickle
    from common import DATA
    global CACHE
    if CACHE is None:
        CACHE = os.path.join(DATA, "cache_e3")
        os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name.replace("/", "_") + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out = fn()
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def _gil_chunk(args):
    n0, K, n, seed = args
    return gillespie.ensemble(n0, K, n, seed=seed)


def gil_parallel(n0, K, n_runs, seed, procs, n_chunks=2):
    """Gillespie ensemble split into a FIXED number of seeded chunks, so the
    result does not depend on how many processes run it. The published data
    used n_chunks = 2."""
    from multiprocessing import get_context
    k = n_chunks
    parts = [n_runs // k + (1 if i < n_runs % k else 0) for i in range(k)]
    with get_context("fork").Pool(max(1, min(procs, k))) as pool:
        outs = pool.map(_gil_chunk, [(n0, K, n, seed * 100 + i) for i, n in enumerate(parts)])
    return {key: np.concatenate([o[key] for o in outs]) for key in outs[0]}


def main():
    a = parse(__doc__) if "--plot-only" not in sys.argv else None
    q = a.quick
    N_gil = [50, 100, 200, 400, 800] if q else [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    def n_gil_runs(N):
        if q:
            return 200
        return 2000 if N <= 1600 else {3200: 800, 6400: 300, 12800: 120}[N]

    cases = {"symmetric": SYM_ANGLES, "asymmetric": ASYM_ANGLES}
    out = {}
    for cname, ang in cases.items():
        sigma = theory.steric_factors("site", ang)
        Kn = sigma                      # time unit: 1/(z(N-1))
        xs = theory.fixed_point(Kn)
        tab = theory.orbit_table(Kn, n_levels=240, gap_min=1e-12)   # converged, see docs
        starts = ("fixed_point",) if cname == "symmetric" else ("fixed_point", "equal")
        for start in starts:
            key = f"{cname}/{start}"
            print(key, "x* =", np.round(xs, 3))
            rows = []
            for N in N_gil:
                n0 = equal_counts(N) if start == "equal" else counts_at(xs, N)
                row = dict(N=N, n0=n0)
                # ---- Gillespie
                with Timer():
                    e = cached(f"gil_{key}_{N}", lambda: gil_parallel(n0, Kn, n_gil_runs(N), 1000 + N, a.procs))
                row["gil_T1"] = analysis.bootstrap_mean_ci(e["t_first_extinction"])
                row["gil_Tfix"] = analysis.bootstrap_mean_ci(e["t_fixation"])
                row["gil_win"] = np.bincount(e["winner"], minlength=3).tolist()
                row["gil_n"] = n_gil_runs(N)
                # ---- theory
                try:
                    row["theory_T1"] = theory.extinction_time_theory(Kn, N, n0 / N, tab, n_grid=8000)
                    row["theory_T1_c03"] = theory.extinction_time_theory(Kn, N, n0 / N, tab, c_cut=0.3, n_grid=8000)
                    row["theory_T1_c3"] = theory.extinction_time_theory(Kn, N, n0 / N, tab, c_cut=3.0, n_grid=8000)
                except ValueError:
                    row["theory_T1"] = row["theory_T1_c03"] = row["theory_T1_c3"] = np.nan
                # ---- gas, both protocols
                for proto in PROTOS:
                    if N not in proto_N(proto, q):
                        continue
                    phi = min(0.1, 5.0 / N) if proto == "dilute" else PACKING
                    cfg = GasConfig(N=N, packing=phi, counts=tuple(int(v) for v in n0),
                                    criterion="site", half_angle=ang, equilibrate=10)
                    th = analysis.theory_for(cfg)
                    unit = th["z"] * (N - 1)          # collisions per particle per time
                    cap = (20 if proto == "dilute" else 10) * row["gil_T1"][0]
                    nr = n_gas_runs(N, proto, q)
                    with Timer():
                        res = cached(f"gas_{proto}_{key}_{N}_{nr}", lambda: analysis.gas_ensemble(
                            cfg, range(nr), cap / unit, stop="fixation", processes=a.procs,
                            shuffle=("both", 1.0 / unit) if proto == "shuffled" else None))
                    T1 = np.array([r["t_first_extinction"] for r in res]) * unit
                    Tf = np.array([r["t_fixation"] for r in res]) * unit
                    w = np.array([r["winner"] for r in res])
                    cens = T1 < 0
                    T1c = np.where(cens, cap, T1)       # censored at cap
                    T1[cens] = np.nan
                    Tf[Tf < 0] = np.nan
                    pre = f"gas_{proto}_"
                    row[pre + "phi"] = phi
                    row[pre + "T1"] = analysis.bootstrap_mean_ci(T1c)
                    row[pre + "T1_median"] = float(np.median(T1c))
                    row[pre + "censored"] = int(cens.sum())
                    row[pre + "cap"] = cap
                    row[pre + "Tfix"] = analysis.bootstrap_mean_ci(Tf)
                    row[pre + "win"] = np.bincount(w[w >= 0], minlength=3).tolist()
                    row[pre + "n"] = nr
                    row[pre + "T1_raw"] = T1c
                    print(f"    {proto:13s} phi={phi:.4f} T1/N={row[pre+'T1'][0]/N:.4f}"
                          f" censored={cens.sum()}/{nr} win={row[pre+'win']}", flush=True)
                print(f"  N={N:6d}  T1/N gil={row['gil_T1'][0]/N:.4f}"
                      f" theory={row['theory_T1']/N:.4f}  win gil={row['gil_win']}", flush=True)
                rows.append(row)
            out[key] = dict(sigma=sigma, x_star=xs, rows=rows)
            save_json("e3_extinction_vs_N.json", out)
    plot(out)


def _lab(key):
    cname, start = key.split("/")
    return f"{cname}" + ("" if cname == "symmetric" else f", start {'x*' if start == 'fixed_point' else 'equal'}")


def _col(key):
    cname, start = key.split("/")
    return INK if cname == "symmetric" else (SPC[0] if start == "fixed_point" else SPC[1])


def plot(out):
    import matplotlib.pyplot as plt
    style()
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.5))
    mk = {"symmetric": "o", "asymmetric": "s"}
    # (a) well-mixed, theory, and the shuffled gas
    ax = axs[0]
    for key, dat in out.items():
        rows = dat["rows"]
        cname = key.split("/")[0]
        col = _col(key)
        N = np.array([r["N"] for r in rows], float)
        g = np.array([r["gil_T1"] for r in rows])
        ax.plot(N, g[:, 0] / N, "-", color=col, lw=1.6, label=_lab(key))
        th = np.array([r["theory_T1"] for r in rows])
        ax.plot(N, th / N, ":", color=col, lw=1.4)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("number of particles  N")
    ax.set_ylabel("$T_1/N$   (collisions per particle, divided by N)")
    ax.set_title("(a) Well-mixed limit: $T_1 \\propto N$")
    ax.legend(fontsize=7, loc="upper left", ncol=2, handlelength=1.4, columnspacing=1.0,
              title="solid: well-mixed (Gillespie), dotted: orbit-averaged theory", title_fontsize=7)
    # (b) survival probabilities, asymmetric
    ax = axs[1]
    for start, ls, m in (("fixed_point", "-", "o"), ("equal", "--", "^")):
        rows = out[f"asymmetric/{start}"]["rows"]
        N = np.array([r["N"] for r in rows], float)
        W = np.array([r["gil_win"] for r in rows], float)
        P = W / W.sum(1, keepdims=True)
        for k in range(3):
            ax.plot(N, P[:, k], ls, color=SPC[k], lw=1.8,
                    label=f"{NAMES[k]}" if start == "fixed_point" else None)
        gr = [r for r in rows if "gas_fixed_density_win" in r]
        Ng = np.array([r["N"] for r in gr], float)
        Wg = np.array([r["gas_fixed_density_win"] for r in gr], float)
        Pg = Wg / np.maximum(Wg.sum(1, keepdims=True), 1)
        for k in range(3):
            ax.plot(Ng, Pg[:, k], m, color=SPC[k], ms=5, mec="white")
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("number of particles  N")
    ax.set_ylabel("probability of being the sole survivor")
    ax.set_title("(b) Who wins under asymmetric sterics")
    ax.legend(fontsize=8, loc="center right",
              title="lines: well-mixed, markers: gas\nsolid/o: start x*, dashed/^: equal",
              title_fontsize=7)
    # (c) real gas relative to well-mixed
    ax = axs[2]
    for key, dat in out.items():
        cname = key.split("/")[0]
        col = _col(key)
        for proto, ls in (("fixed_density", "-"), ("dilute", "--"), ("shuffled", ":")):
            gr = [r for r in dat["rows"] if f"gas_{proto}_T1" in r]
            if not gr:
                continue
            Ng = np.array([r["N"] for r in gr], float)
            rat = np.array([r[f"gas_{proto}_T1"][0] / r["gil_T1"][0] for r in gr])
            cf = np.array([r[f"gas_{proto}_censored"] / r[f"gas_{proto}_n"] for r in gr])
            ax.plot(Ng, rat, mk[cname] + ls, color=col, ms=6, mec="white", lw=1.5,
                    label=f"{_lab(key)}" if proto == "fixed_density" else None)
            for x_, y_, c_ in zip(Ng, rat, cf):
                if c_ > 0:
                    ax.annotate(f"{100*c_:.0f}% censored", (x_, y_), textcoords="offset points",
                                xytext=(3, 5), fontsize=6.5, color=col)
    ax.axhline(1, color=INK2, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of particles  N")
    ax.set_ylabel("$T_1$(gas) / $T_1$(well-mixed)")
    ax.set_title("(c) Gas relative to well-mixed")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.80),
              title="solid: $\\phi$ = 0.10\ndashed: $\\phi$ = 5/N\ndotted: $\\phi$ = 0.10, shuffled", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIGS}/fig3_extinction_vs_N.png")
    print("saved fig3_extinction_vs_N.png")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        import json, os
        from common import DATA
        plot(json.load(open(os.path.join(DATA, "e3_extinction_vs_N.json"))))
    else:
        main()
