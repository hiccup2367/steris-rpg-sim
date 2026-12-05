# Theory notes

These notes derive every formula the code compares against. Species are indexed 0 = rock (R), 1 = paper (P), 2 = scissors (S). Species i converts its prey p(i): R eats S, P eats R, S eats P. Its predator is q(i). Units: disk diameter d = 1, mass m = 1, kT = 1.

## 1. The model

N hard disks move in a periodic L x L box. Collisions are elastic and instantaneous, so total kinetic energy and momentum are conserved exactly, whatever the chemistry does. Each disk also has a body orientation θ, the direction of its reaction site.

When an attacker a meets its prey b, the prey converts to the attacker's species only if two conditions hold:

1. Geometry. Either the site rule, angle(u_a, n_ab) ≤ α_a, where u_a = (cos θ_a, sin θ_a) and n_ab is the unit vector from a to b at contact. Or the impact rule, angle(v_a − v_b, n_ab) ≤ φ_a, the angle between the approach direction and the line of centres.
2. Energy. The kinetic energy along the line of centres, E_n = μ g_n² / 2 with μ = m/2, must be at least E_a for the attacker's species.

"Rock must hit head-on, paper can hit anywhere" is, for example, α_R = π/6 and α_P = π.

Between collisions θ evolves by one of four rules: frozen, free rotation at a thermal angular velocity (smooth disks exchange no torque, so ω is constant), rotational diffusion with coefficient D_r, or a fresh uniform draw after every collision (the mean-field limit).

## 2. Steric factors

The steric factor σ_i is the probability that a collision between species i and its prey converts the prey.

### Site rule

In a dilute gas the site orientation at contact is uniform on the circle and independent of the collision geometry and energy. The cone covers a fraction 2α/2π of the circle, so

    σ_i = (α_i / π) · exp(−E_a,i / kT).

The energy factor needs one fact about 2D collisions. Among colliding pairs, the normal relative speed g_n has a flux-weighted density proportional to g_n exp(−μ g_n² / 2kT). The tangential part integrates out. So E_n is exponentially distributed with mean kT and P(E_n ≥ E_a) = exp(−E_a/kT), the same line-of-centres result as in 3D.

### Impact rule

In 2D, collisions are uniform in the impact parameter b on [−d, d]. The impact angle satisfies sin φ = |b|/d, so with no barrier P(angle ≤ φ_c) = sin φ_c.

With a barrier the two conditions are correlated, because head-on collisions carry more normal energy. The flux-weighted relative kinetic energy E has density proportional to E^{1/2} exp(−E/kT) (a Gamma(3/2) law), and E_n = E (1 − x²) with x = b/d. Hence

    σ_i = ∫_0^{sin φ_c} Q(3/2, E_a / (kT (1 − x²))) dx,

where Q is the regularised upper incomplete gamma function, Q(3/2, y) = erfc(√y) + 2√(y/π) e^{−y}. With φ_c = π/2 this reduces to exp(−E_a/kT), which the tests check to 10⁻⁸.

Figure 1 compares both rules with the simulation over the full range of angles and barriers.

## 3. Collision rate

Enskog theory for hard disks gives the collision rate per unordered pair

    z = 2 d χ(φ) √(π kT / m) / A,     χ(φ) = (1 − 7φ/16) / (1 − φ)²,

with A = L² and packing fraction φ = N π d² / 4A. χ is Henderson's contact value of the pair correlation function. The simulation matches this within 0.25% up to φ = 0.2 and 0.6% at φ = 0.5 (Figure 1a).

The code measures time in collisions per particle, τ = z (N − 1) t, so density and N drop out of the units.

## 4. Rate equations

If every pair is equally likely to collide (mass action), species i gains members at rate z σ_i n_i n_p(i) and loses them at rate z σ_q(i) n_q(i) n_i. With fractions x_i = n_i / N and K_i = z (N − 1) σ_i,

    dx_i/dt = x_i ( K_i x_p(i) − K_q(i) x_q(i) ).

A single steric factor shared by all species only rescales time. Asymmetric factors change the dynamics.

## 5. Fixed point and conserved quantity

Setting dx_i/dt = 0 at an interior point gives K_i x_p(i) = K_q(i) x_q(i) for every i, solved by

    x*_i ∝ K_p(i)    (rock's abundance is set by scissors' rate, and so on).

This is the deterministic half of the "law of the weakest" (Frean and Abraham 2001): lowering a species' own steric factor lowers the abundance of its predator, not its own.

Try H = Σ a_i ln x_i. Then dH/dt = Σ a_i (K_i x_p(i) − K_q(i) x_q(i)). Collecting coefficients of each x_j, they vanish when a_i ∝ K_p(i), which is x*_i. With x_R + x_P + x_S = 1 fixed, the conserved quantity is

    H(x) = Σ_i x*_i ln(x_i / x*_i) = −KL(x* ‖ x) ≤ 0,

with its maximum H = 0 at the fixed point. For symmetric sterics x* = (1/3, 1/3, 1/3) and H = (ln rps + 3 ln 3)/3, the familiar result. For asymmetric sterics ln(rps) is no longer conserved and oscillates every cycle (Figure 2b). Because the orbits are closed, time averages over whole periods equal x* (Figure 2d).

## 6. Finite-N drift of H

At finite N the reactions are discrete. Channel c (attacker c eats p = p(c)) fires at rate N ν_c with ν_c = K_c x_c x_p and moves x by Δ_c = (e_c − e_p)/N. Expanding H to second order (Ito), the first-order terms cancel because H is conserved by the rate equations, leaving

    drift      μ(x) = −(1/2N) Σ_c K_c ( a_c x_p/x_c + a_p x_c/x_p )
    diffusion  B(x) =  (1/N)  Σ_c K_c ( a_c² x_p/x_c − 2 a_c a_p + a_p² x_c/x_p )

with a = x*. The code uses these ratio forms because they never overflow near the edges of the simplex.

Both are O(1/N), so H changes slowly compared with the cycle. Averaging μ and B over one deterministic orbit at fixed H gives a one-dimensional Fokker-Planck equation for H. The mean path dH/dt = ⟨μ⟩(H) matches Gillespie ensembles within statistical error for both symmetric and asymmetric sterics, with no fitted parameters (`orbit_table`, Figure 2c at early times).

## 7. Extinction time

Treating extinction as the first time H reaches the level H_c whose orbit dips to c/N (one particle for c = 1), with a reflecting boundary at H = 0, the mean first-passage time from H_0 is

    T(H_0) = ∫_{H_c}^{H_0} dh (1/ψ(h)) ∫_h^0 2ψ(y)/B(y) dy,   ψ(h) = exp ∫ 2μ/B dH.

Since μ and B are both proportional to 1/N, 2μ/B does not depend on N, and T = N · F(H_c(N), H_0). The N-dependence beyond the linear factor comes only through the cutoff, which moves like ln N. So the theory predicts T₁ ∝ N up to a slowly converging prefactor.

### How well it works

The orbit table needs enough levels on both sides: near the fixed point, where H ~ −λ², and near the edge of the simplex. `orbit_table` spaces half its levels logarithmically in each region. With 240 levels and gap_min = 10⁻¹² the large-N prefactor is converged to better than 0.5% (doubling the levels changes it by less than that, and so does going down to gap_min = 10⁻¹⁶). Coarser tables bias it low, by up to 40% for the asymmetric case, so use the defaults in `experiments/e3_extinction_vs_N.py` for anything quantitative.

At that resolution the theory has no fitted parameters and converges onto the exact well-mixed simulations:

| case | theory T₁/N at N = 3200 | Gillespie | theory at N = 12,800 | Gillespie |
|---|---|---|---|---|
| symmetric | 0.569 | 0.567 | 0.575 | 0.590 |
| asymmetric, start at x* | 0.419 | 0.433 | 0.431 | 0.415 |
| asymmetric, start at equal thirds | 0.119 | 0.138 | 0.132 | 0.147 |

At small N it runs low (0.41 against 0.54 for symmetric sterics at N = 50). The gap comes from the discreteness cutoff: near the boundary a species is down to a few particles and the diffusion approximation does not hold. The gap closes like 1/ln N, which is why it matters most for the asymmetric start at equal thirds, whose deterministic orbit already passes within about 1% of the paper edge. A matched discrete boundary layer would fix the small-N end.

## 8. Effects beyond mean field that the gas shows

The engine was built to find these, so they are documented here as observations with the controls that support them.

1. Mixing deficit. In a dense gas a converted particle sits next to the particle that converted it, so its next collisions are often with its own species. Measured K_eff/K falls to about 0.85 at φ = 0.1 and 0.7 at φ = 0.5, and it differs by species because it depends on abundance (Figure 5a).
2. Orientation memory. With frozen or slowly rotating sites, a caged particle whose site points the wrong way fails against the same neighbour repeatedly. This lowers narrow-cone species most: rock (π/6) loses up to 29% at φ = 0.5 relative to the same gas with orientations re-drawn every collision. Thermal rotation removes most of it below φ = 0.4 (Figure 5b). The coexistence point shifts accordingly (Figure 5c).
3. Slower noise-driven drift. The gas loses species more slowly than the well-mixed model with the same rates, by a factor that grows with N (Figure 3c). In the dilute gas, permuting velocities among particles every collision time recovers part of the well-mixed drift, permuting positions recovers almost none, and permuting both recovers most of it (Figure 4). Species kinetic temperatures oscillate by several percent with the cycle, hot while growing (Figure 4b), because collisions preferentially recruit fast particles. A kinetic theory of this species-speed feedback is open.

In dense gases the shuffle controls are not clean: re-randomising cages makes conversions happen in correlated bursts, and the "both shuffled" gas then drifts faster than well-mixed. Read Figure 4 mainly through its dilute panels.

## References for the background results

- Reichenbach, Mobilia and Frey (2006), Coexistence versus extinction in the stochastic cyclic Lotka-Volterra model, Phys. Rev. E 74, 051907. Well-mixed extinction time proportional to N for the symmetric model.
- Berr, Reichenbach, Schottenloher and Frey (2009), Zero-one survival behavior of cyclically competing species, Phys. Rev. Lett. 102, 048102. The weakest species survives with probability approaching one.
- Frean and Abraham (2001), Rock-scissors-paper and the survival of the weakest, Proc. R. Soc. B 268, 1323.
- Henderson (1975), A simple equation of state for hard discs, Mol. Phys. 30, 971. Contact value used in χ(φ).
- Levine and Bernstein (1987), Molecular Reaction Dynamics and Chemical Reactivity. Line-of-centres and steric factors.
