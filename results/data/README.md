# Raw results

Each file is written by the experiment script of the same name in `experiments/` and is the source for one figure. Times are in collisions per particle, τ = z (N − 1) t, unless a field says otherwise. Species order is always (rock, paper, scissors). Mean values given as three numbers are `[mean, lower 95% bootstrap bound, upper 95% bootstrap bound]`.

The headline asymmetric case uses site half-angles (π/6, π, π/2), so σ = (1/6, 1, 1/2) and x* = (0.30, 0.10, 0.60). The symmetric case uses π for every species.

## e1_validation.json (Figure 1)

- `collision_rate`: one row per packing fraction `phi`. `ratio_mean` and `ratio_sem` are the measured per-pair collision rate divided by Enskog theory over 4 seeds (N = 1000). `ratio_ideal` divides by the ideal-gas rate instead (χ = 1). `chi` is the Henderson contact value.
- `site`, `impact`: one row per half-angle `angle` (radians). `sigma` is conversions per attacker-prey collision pooled over all three attackers, `attempts` is the number of those collisions, and `theory` is the prediction.
- `activation`: as above, with `Ea` (units of kT) and `criterion`.

## e2_conserved_quantity.json (Figure 2)

- `traj`: one gas run, N = 4000, φ = 5/N. `t`, gas fractions `x_gas`, and the rate-equation solution `x_ode` from the same start.
- `drift`: ensemble mean of H for N = 1500 started at x*. `gas_mean` (160 gas runs) and `gil_mean` (1600 well-mixed runs) average over runs with all species alive. `gas_alive` and `gil_alive` give the fraction of those runs, and `theory` is the zero-parameter mean path dH/dt = μ(H)/N.
- `averages`: one row per rock half-angle. Compares the time-averaged gas composition `gas_avg` with `x_star` and with the rate-equation average `ode_avg` over the same window. `alive_frac` below 1 means a species went extinct inside the window.

## e3_extinction_vs_N.json (Figure 3)

Keys are `symmetric/fixed_point`, `asymmetric/fixed_point` and `asymmetric/equal` (the start). Each holds `sigma`, `x_star` and `rows`, one row per N:

- `n0`: initial counts.
- `gil_*`: the well-mixed Gillespie model. `gil_T1` is the first-extinction time, `gil_Tfix` the time until one species remains, and `gil_win` the count of runs won by each species, out of `gil_n` runs.
- `theory_T1`: orbit-averaged Fokker-Planck prediction (cutoff c = 1). `theory_T1_c03` and `theory_T1_c3` use c = 0.3 and c = 3 to show the sensitivity to the cutoff.
- `gas_<protocol>_*` for `fixed_density` (φ = 0.1), `dilute` (φ = 5/N) and `shuffled` (φ = 0.1, positions and velocities permuted once per collision time). Each has its packing fraction `phi`, `T1`, `T1_median`, `Tfix`, `win`, `n` runs and `T1_raw` (one value per run). Runs are capped at `cap`. `censored` runs never lost a species before the cap. They enter `T1_raw` and the mean at the cap, so any mean with censored runs is a lower bound.

## e4_mechanism_controls.json (Figure 4)

Three panels keyed by case (N = 1000). Each control (`none`, `velocities`, `positions`, `both`, plus `well-mixed`) holds `mean`, `se` (standard error) and `alive` time series of H on the common time grid `t`. `temperatures` is an array with columns τ, the three species fractions, and the three species kinetic temperatures T_i/T for one run with N = 3000 and φ = 0.0125 (Figure 4b).

## e5_dense_steric.json (Figure 5)

`rows` holds one entry per rotation `mode` (frozen, slow, free, resample) and packing fraction `phi`. `ratio` is K_eff/K_MF per attacker, averaged over 6 seeds (N = 1500), with standard error `ratio_se`. `per_attempt` is the measured steric factor per attacker-prey collision divided by theory.

## Not included

`cache_e3/` (ignored by git) holds pickled ensembles so an interrupted E3 run can resume. Delete it to force a full recomputation.
