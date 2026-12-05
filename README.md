# steric-rps-gas

[![tests](https://github.com/hiccup2367/steris-rpg-sim/actions/workflows/tests.yml/badge.svg)](https://github.com/hiccup2367/steris-rpg-sim/actions/workflows/tests.yml)

A reactive hard-disk gas of rock, paper and scissors particles in which each species has its own steric requirement. Rock might convert scissors only on a head-on hit, while paper converts rock on any contact. The question this code was built to answer:

> If each species needs a different attack angle, what happens to the conserved quantity and to extinction times at finite N?

Short answer, with details and figures below:

1. The conserved quantity changes. Mean-field dynamics conserve H = Σ x*ᵢ ln(xᵢ / x*ᵢ), where x*ᵢ is proportional to the steric factor of species i's prey. The old ln(rps) is no longer conserved. It swings every cycle, and long-time averages move from (1/3, 1/3, 1/3) to x*.
2. At finite N, extinction is still noise-driven with T₁ ∝ N in the well-mixed limit. The species with the strictest steric rule ends up as the survivor. That is the known "law of the weakest" (Berr et al. 2009), here produced by collision geometry.
3. The hard-disk gas is where the steric asymmetry matters most. With symmetric sterics the gas outlives the well-mixed prediction by a factor that grows quickly with N (it hits the 10-times cap by N = 800). With rock restricted to head-on hits, the gas stays close to the well-mixed prediction up to N = 800 and loses a species more than 16 times sooner than the symmetric gas. Species-speed correlations are a large part of the symmetric gas's extra stability. In dense gases the steric factors themselves get renormalised when sites rotate slowly.

There is also an interactive browser version of the same simulator in `web/index.html`.

## What's in here

| Path | What it is |
|---|---|
| `rpsgas/edmd.py` | Exact event-driven molecular dynamics of hard disks with reaction sites. No time step, no overlaps, energy and momentum conserved to round-off. Numba-compiled, about 0.3 µs per event. |
| `rpsgas/gillespie.py` | Exact stochastic simulation of the well-mixed model with the same per-pair rates. The zero-correlation reference. |
| `rpsgas/theory.py` | Steric factors (site and impact rules, with activation energies), Enskog collision rates, rate equations, fixed point, the conserved quantity, and an orbit-averaged Fokker-Planck theory of extinction times. |
| `rpsgas/analysis.py` | Measured rates and steric factors, bootstrap and Wilson intervals, parallel ensembles, decorrelation controls. |
| `experiments/` | One script per figure. Each writes raw numbers to `results/data/` and a figure to `results/figures/`. |
| `tests/` | 20 tests: theory identities, conservation laws, no-overlap checks, collision rate against Enskog, steric factors against theory, and bit-for-bit reproducibility from a seed. |
| `docs/THEORY.md` | Derivations for every formula the code compares against, and the known gaps. |
| `web/index.html` | Self-contained interactive simulator (same algorithm, in JavaScript) plus a results page. |

## Install and run

```bash
git clone https://github.com/hiccup2367/steris-rpg-sim.git
cd steris-rpg-sim
pip install -e ".[test]"
pytest                       # 20 tests, about 10 s
```

A minimal run:

```python
import math
from rpsgas import Gas, GasConfig, analysis

cfg = GasConfig(N=1000, packing=0.05,
                criterion="site",                          # or "impact"
                half_angle=(math.pi/6, math.pi, math.pi/2), # rock, paper, scissors
                Ea_over_kT=(0, 0, 0),
                rotation="free")                            # frozen, diffusive, resample
gas = Gas(cfg)
th = analysis.theory_for(cfg)            # sigma, z, K, x*, frequency
out = gas.run(t_end=200 / (th["z"] * (cfg.N - 1)), sample_dt=0.5, stop="fixation")
print(out["counts"][-1], out["winner"], out["t_first_extinction"])
print(analysis.measured_rates(out, cfg, gas.time))
```

To reproduce every figure: `experiments/run_all.sh` (several hours on two cores). `experiments/run_all.sh --quick` runs every script with small ensembles in about two minutes and writes to `results/quick/`, so it never touches the published results. CI runs the tests and the quick pipeline on Python 3.10 to 3.12.

## Reproducibility

Every ensemble is seeded in the experiment scripts, and a test checks that the same seed gives bit-identical trajectories. Gas ensembles are seeded per run, and Gillespie ensembles are split into a fixed number of seeded chunks, so results do not depend on how many cores run them. `results/ENVIRONMENT.md` lists the library versions used for the published numbers, and `results/data/README.md` documents every field in the raw data files.

For the browser simulator, open `web/index.html` directly. It needs no server.

## The model in one paragraph

N disks of diameter d move in a periodic box at packing fraction φ. Collisions are elastic. Each disk carries a body orientation (its reaction site) that is frozen, rotates freely at a thermal rate, diffuses, or is re-drawn after every collision. When an attacker hits its prey, the prey converts if the geometry is right and the energy along the line of centres exceeds a barrier. The geometry is either the site rule (the attacker's site points within α of the prey) or the impact rule (the approach direction is within φ of the line of centres). Rock eats scissors, paper eats rock, scissors eats paper. Time is measured in collisions per particle, so results at different densities and N line up.

## Results

All numbers come from the scripts in `experiments/` and the raw data in `results/data/`. The headline asymmetric case is rock with a π/6 half-cone (σ = 1/6), paper with any contact (σ = 1), and scissors with a π/2 half-cone (σ = 1/2). That gives x* = (0.30, 0.10, 0.60).

### Validation (Figure 1)

The measured collision rate per pair matches Enskog theory with Henderson's contact value within 0.25% up to φ = 0.2, and within 0.6% at φ = 0.5. Measured steric factors match α/π (site rule), sin φ (impact rule) and the activation-energy formulas over the whole range, within binomial error.

![validation](results/figures/fig1_validation.png)

### The conserved quantity (Figure 2)

A gas trajectory with N = 4000 tracks the rate equations through more than a full cycle. ln(rps) swings by about 3.5 units per cycle in both the gas and the rate equations. The steric-weighted H stays flat in the rate equations and only wanders in the gas through finite-N noise. Early in a run, the ensemble-mean drift of H matches the zero-parameter Ito prediction μ(H)/N. Across seven rock cone angles, time-averaged compositions in the gas land on the predicted x*.

![conserved quantity](results/figures/fig2_conserved_quantity.png)

### Extinction times and who survives (Figure 3)

In the well-mixed model T₁ is proportional to N, as expected for noise-driven extinction (panel a). Measured in collisions per particle, T₁/N is about 0.58 for symmetric sterics and about 0.43 for the asymmetric case started at x*. Starting at equal thirds gives about 0.14 for N ≥ 200: equal thirds is far from x*, so the deterministic orbit through it already passes within about 1% of the paper edge. The orbit-averaged Fokker-Planck theory has no fitted parameters and converges onto these values at large N (0.575 and 0.431 at N = 12,800). It runs low at small N, where the discreteness cutoff matters.

The species with the strictest steric rule wins (panel b). Rock, which must hit head-on, is the sole survivor in 95.5% of well-mixed runs at N = 50 and in at least 99.5% from N = 200 on. The hard-disk gas agrees. This is the zero-one "law of the weakest" of Berr et al. (2009). The geometry only decides which species counts as weakest.

The gas does not behave like the well-mixed model once N is large (panel c). With symmetric sterics at φ = 0.10, the gas matches well-mixed up to N = 200. At N = 400 its mean T₁ is at least 4.4 times longer, and at N = 800 and 1600 it reaches the cap of 10 times longer: 98% and 100% of runs still had all three species when they were stopped, so the true ratio is larger. The dilute series (φ = 5/N) departs even sooner. With the asymmetric sterics the same gas stays within about 25% of the well-mixed prediction all the way to N = 800, and only starts to pull away at N = 1600. So at finite N, asymmetric steric requirements make the gas lose a species far sooner. At N = 800 the asymmetric gas loses a species at T₁ ≈ 0.35 N, while the symmetric gas lasts more than 5.7 N, a factor above 16.

A gas whose positions and velocities are re-randomised once per collision time (dotted) goes extinct faster than well-mixed at φ = 0.10. In a dense gas, re-randomising every cage makes conversions bunch up, so this control is not a stand-in for the well-mixed model at that density. Figure 4 uses the dilute gas for that reason.

![extinction](results/figures/fig3_extinction_vs_N.png)

### Why the gas lives longer (Figure 4)

To find out which correlations slow extinction, the decorrelation controls permute velocities, positions, or both among all particles once per collision time. Each control conserves energy, momentum and the no-overlap condition exactly. At N = 1000 every version of the gas follows the well-mixed drift of H for the first 20 or so collisions per particle, and then the unmodified gas falls behind as correlations build up. In the dilute symmetric gas (φ = 0.0125), shuffling positions alone changes nothing, shuffling velocities recovers about a quarter of the gap, and shuffling both recovers about two thirds. In the dilute asymmetric gas, shuffling velocities alone recovers all of it. Species kinetic temperatures oscillate by several percent with the population cycle, and a growing species runs hot (Figure 4b). Collisions recruit fast particles preferentially, so converts arrive hot. That species-speed feedback is absent from every mean-field treatment, and a kinetic theory for it is open.

In the dense gas (φ = 0.1) the controls are not clean. Re-randomising cages makes conversions bunch up, and the "both shuffled" gas then drifts faster than the well-mixed model. Read Figure 4 mainly through its dilute panels.

![mechanism](results/figures/fig4_mechanism_controls.png)
![temperatures](results/figures/fig4b_species_temperatures.png)

### Dense gases renormalise the steric factors (Figure 5)

The effective rate constant K_eff = (N − 1) × conversions / ∫ n_attacker n_prey dt falls below mean field as density rises, for every species. That is the generic mixing deficit: converts sit next to their converter. Comparing frozen sites with the same gas whose orientations are re-drawn every collision isolates the orientation-memory effect. At φ = 0.5, frozen sites cost rock (π/6 cone) about 29% of its rate and scissors (π/2) about 20%. Thermal rotation removes most of the penalty below φ = 0.4. The measured coexistence point shifts by a few percent as a result.

![dense](results/figures/fig5_dense_steric.png)

## Known limitations and open problems

- The orbit-averaged Fokker-Planck theory is accurate at large N but runs low at small N (0.41 against 0.54 for symmetric sterics at N = 50), because the diffusion approximation fails once a species is down to a few particles. A matched discrete boundary-layer treatment is the natural fix. The theory also needs a fine orbit table to converge (see docs/THEORY.md, section 7).
- Why asymmetric sterics suppress the gas's long-lived coexistence is not yet explained. The species-speed feedback is one candidate. The rarity of paper at x* (10%) is another, since it keeps the system close to an edge where extinction is fast.
- Fixed-density gas runs at large N are capped at 10 times the well-mixed mean T₁, and censored runs enter the mean at the cap. Where the figure reports censoring, the plotted ratio is a lower bound.
- The species-speed mechanism is identified by controls, not yet by theory. A two-temperature (or species-resolved Enskog) kinetic theory is the obvious place to start.
- Disks are smooth, so collisions never change spin. Rough disks would couple rotation to translation, which matters for the frozen and slow-rotation results.
- Two dimensions only. In 3D the site rule's steric factor becomes (1 − cos α)/2.

## Background references

- Reichenbach, Mobilia, Frey (2006). Coexistence versus extinction in the stochastic cyclic Lotka-Volterra model. Phys. Rev. E 74, 051907.
- Berr, Reichenbach, Schottenloher, Frey (2009). Zero-one survival behavior of cyclically competing species. Phys. Rev. Lett. 102, 048102.
- Frean, Abraham (2001). Rock-scissors-paper and the survival of the weakest. Proc. R. Soc. B 268, 1323.
- Henderson (1975). A simple equation of state for hard discs. Mol. Phys. 30, 971.

## Citing

If you use this code, please cite the repository. A preprint reference will be added here.

## License

MIT
