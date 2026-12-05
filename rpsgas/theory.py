"""Mean-field and fluctuation theory for the sterically asymmetric RPS gas.

Species are indexed 0 = rock (R), 1 = paper (P), 2 = scissors (S).
Species i converts its prey PREY[i]:  R eats S, P eats R, S eats P.

Main results implemented here (derivations in docs/THEORY.md):

1. Steric factor of attacker species i (fraction of i-vs-prey collisions that
   convert the prey):
     * "site" criterion (body-fixed reaction site of half-angle alpha_i must
       face the prey):           sigma_i = (alpha_i / pi) * exp(-Ea_i / kT)
     * "impact" criterion (angle between the relative velocity and the line
       of centres must be below phi_i):
           sigma_i = int_0^{sin phi_i} Q(3/2, Ea_i / (kT (1 - x^2))) dx
       where Q is the regularised upper incomplete gamma function. With
       Ea = 0 this reduces to sin(phi_i).

2. Enskog collision rate per unordered pair of hard disks in a periodic box
       z = 2 d chi(phi) sqrt(pi kT / m) / A,   chi = (1 - 7 phi/16)/(1 - phi)^2

3. Rate equations  x_i' = x_i (K_i x_prey(i) - K_pred(i) x_pred(i)),
   with K_i = z N sigma_i.

4. Interior fixed point  x*_i proportional to K_prey(i)  ("law of the
   weakest" shift) and the conserved quantity
       H(x) = sum_i x*_i ln(x_i / x*_i)  = -KL(x* || x) <= 0
   For symmetric sterics this is ln(rps) up to constants. For asymmetric
   sterics the naive ln(rps) is NOT conserved.

5. Finite-N theory: the Ito drift and diffusion of H, averaged over a
   deterministic orbit, give a 1D Fokker-Planck equation in H whose mean
   first-passage time to the discreteness cutoff gives the extinction time.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import gammaincc

SPECIES = ("rock", "paper", "scissors")
PREY = np.array([2, 0, 1])      # PREY[i] = species converted by i
PRED = np.array([1, 2, 0])      # PRED[i] = species that converts i


# ---------------------------------------------------------------------------
# 1. Steric factors
# ---------------------------------------------------------------------------

def sigma_site(alpha, Ea_over_kT=0.0):
    """Steric factor for the body-fixed reaction-site criterion (2D).

    alpha: half-angle of the reaction cone, in radians, 0..pi.
    The site orientation is uniform and independent of the collision
    geometry in a dilute gas, so the geometric and energetic factors
    factorise. In 2D the line-of-centres energy of colliding pairs is
    exponentially distributed, so the energy factor is exp(-Ea/kT).
    """
    alpha = np.clip(np.asarray(alpha, float), 0.0, np.pi)
    return alpha / np.pi * np.exp(-np.asarray(Ea_over_kT, float))


def sigma_impact(phi_c, Ea_over_kT=0.0):
    """Steric factor for the impact-angle criterion (2D).

    The collision is reactive if the angle between the relative velocity and
    the line of centres is at most phi_c AND the line-of-centres energy
    exceeds Ea. In 2D the impact parameter b is uniform on [-d, d] among
    collisions and the flux-weighted relative kinetic energy E has density
    proportional to E^{1/2} exp(-E/kT). Since E_n = E (1 - (b/d)^2):
        sigma = int_0^{sin phi_c} Q(3/2, eps / (1 - x^2)) dx
    """
    phi_c = float(np.clip(phi_c, 0.0, np.pi / 2))
    eps = float(Ea_over_kT)
    xmax = np.sin(phi_c)
    if eps <= 0:
        return xmax
    f = lambda x: gammaincc(1.5, eps / max(1.0 - x * x, 1e-300))
    val, _ = quad(f, 0.0, xmax, limit=200, epsabs=1e-12, epsrel=1e-10)
    return val


def steric_factors(criterion, angles, Ea_over_kT=(0.0, 0.0, 0.0)):
    """Vector of steric factors (rock, paper, scissors)."""
    angles = np.asarray(angles, float)
    Ea = np.broadcast_to(np.asarray(Ea_over_kT, float), (3,))
    if criterion == "site":
        return np.array([sigma_site(a, e) for a, e in zip(angles, Ea)])
    if criterion == "impact":
        return np.array([sigma_impact(a, e) for a, e in zip(angles, Ea)])
    raise ValueError(f"unknown criterion {criterion!r}")


# ---------------------------------------------------------------------------
# 2. Collision rates (Enskog hard-disk theory)
# ---------------------------------------------------------------------------

def packing_fraction(N, L, d):
    return N * np.pi * d * d / (4.0 * L * L)


def enskog_chi(phi):
    """Henderson contact value of the hard-disk pair correlation function."""
    return (1.0 - 7.0 * phi / 16.0) / (1.0 - phi) ** 2


def pair_collision_rate(N, L, d, kT=1.0, m=1.0, enskog=True):
    """Collision rate per unordered pair of hard disks, z."""
    phi = packing_fraction(N, L, d)
    chi = enskog_chi(phi) if enskog else 1.0
    return 2.0 * d * chi * np.sqrt(np.pi * kT / m) / (L * L)


def per_particle_collision_rate(N, L, d, kT=1.0, m=1.0, enskog=True):
    return (N - 1) * pair_collision_rate(N, L, d, kT, m, enskog)


def rate_constants(sigma, N, L, d, kT=1.0, m=1.0, enskog=True):
    """K_i = z N sigma_i, the rate in x_i' = x_i (K_i x_prey - K_pred x_pred).

    Uses N-1 rather than N so the finite-N rate is exact for a pair process.
    """
    z = pair_collision_rate(N, L, d, kT, m, enskog)
    return z * (N - 1) * np.asarray(sigma, float)


# ---------------------------------------------------------------------------
# 3-4. Deterministic dynamics, fixed point and conserved quantity
# ---------------------------------------------------------------------------

def rhs(x, K):
    x = np.asarray(x, float)
    K = np.asarray(K, float)
    return x * (K * x[PREY] - K[PRED] * x[PRED])


def fixed_point(K):
    """Interior fixed point x*_i proportional to K_{prey(i)}."""
    K = np.asarray(K, float)
    w = K[PREY]
    return w / w.sum()


def H(x, K):
    """Conserved quantity H = sum x*_i ln(x_i/x*_i) = -KL(x*||x) <= 0.

    Works on arrays of shape (..., 3).
    """
    xs = fixed_point(K)
    x = np.asarray(x, float)
    with np.errstate(divide="ignore"):
        return np.sum(xs * (np.log(x) - np.log(xs)), axis=-1)


def H_naive(x):
    """ln(r p s), the conserved quantity of the symmetric model."""
    x = np.asarray(x, float)
    with np.errstate(divide="ignore"):
        return np.sum(np.log(x), axis=-1)


def linear_frequency(K):
    """Angular frequency of small oscillations about the fixed point.

    omega^2 = r* p* s* (K_R K_P + K_P K_S + K_S K_R) ... computed exactly from
    the Jacobian restricted to the simplex.
    """
    K = np.asarray(K, float)
    xs = fixed_point(K)
    J = np.zeros((3, 3))
    for i in range(3):
        J[i, PREY[i]] += xs[i] * K[i]
        J[i, PRED[i]] -= xs[i] * K[PRED[i]]
    ev = np.linalg.eigvals(J)
    return float(np.max(np.abs(ev.imag)))


def solve_rate_equations(x0, K, t_eval):
    """Integrate the rate equations in log coordinates (stable near edges)."""
    K = np.asarray(K, float)

    def f(t, y):
        x = np.exp(y)
        return K * x[PREY] - K[PRED] * x[PRED]

    sol = solve_ivp(f, (t_eval[0], t_eval[-1]), np.log(x0), t_eval=t_eval,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    return np.exp(sol.y.T)


# ---------------------------------------------------------------------------
# 5. Finite-N fluctuation theory for H and extinction times
# ---------------------------------------------------------------------------
#
# Reaction channel c (attacker c eats PREY[c]) fires at total rate
#   N * nu_c,  nu_c = K_c x_c x_prey(c),
# and changes x by Delta_c = (e_c - e_prey(c)) / N.
# Ito expansion of H to second order:
#   drift      mu = -(1/2N) sum_c nu_c (a_c/x_c^2 + a_p/x_p^2)
#   diffusion  B  =  (1/N)  sum_c nu_c (a_c/x_c - a_p/x_p)^2
# with a = x* and p = prey(c). Both are O(1/N); the first-order drift is
# zero because H is conserved by the rate equations.

def _mu_B_density(x, K):
    a = fixed_point(K)
    mu = 0.0
    B = 0.0
    # written with ratios x_p/x_c so nothing overflows near the boundary
    for c in range(3):
        p = PREY[c]
        rho = x[p] / x[c]
        mu += -0.5 * K[c] * (a[c] * rho + a[p] / rho)
        B += K[c] * (a[c] ** 2 * rho - 2.0 * a[c] * a[p] + a[p] ** 2 / rho)
    return mu, B


def orbit_average(K, x_start):
    """Integrate one period from x_start; return period, <mu~>, <B~>, min x.

    mu~ and B~ are N times the drift and diffusion of H.
    """
    K = np.asarray(K, float)
    xs = fixed_point(K)
    # 2D basis on the simplex plane
    e1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    e2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6)
    d0 = x_start - xs
    th0 = np.arctan2(d0 @ e2, d0 @ e1)

    def f(t, z):
        y = z[:3]
        x = np.exp(y)
        dy = K * x[PREY] - K[PRED] * x[PRED]
        dx = x * dy
        dd = x - xs
        u, v = dd @ e1, dd @ e2
        du, dv = dx @ e1, dx @ e2
        dth = (u * dv - v * du) / (u * u + v * v)
        mu, B = _mu_B_density(x, K)
        return np.concatenate([dy, [dth, mu, B]])

    def ev(t, z):
        return abs(z[3] - th0) - 2 * np.pi
    ev.terminal = True
    ev.direction = 1

    z0 = np.concatenate([np.log(x_start), [th0, 0.0, 0.0]])
    T_guess = 2 * np.pi / max(linear_frequency(K), 1e-12)
    tmax = 200 * T_guess
    sol = solve_ivp(f, (0, tmax), z0, method="DOP853", rtol=1e-10,
                    atol=1e-12, events=ev, dense_output=True)
    if sol.t_events[0].size == 0:
        raise RuntimeError("orbit did not close")
    T = sol.t_events[0][0]
    zT = sol.y_events[0][0]
    ts = np.linspace(0, T, 4000)
    ymin = np.min(sol.sol(ts)[:3], axis=1)
    return T, zT[4] / T, zT[5] / T, float(np.exp(ymin.min()))


def orbit_table(K, n_levels=60, gap_min=1e-7):
    """Tabulate orbit-averaged quantities as a function of H.

    Orbits are labelled by their crossing of the ray from x* toward the
    rock vertex. Returns dict of arrays sorted by increasing H.
    """
    K = np.asarray(K, float)
    xs = fixed_point(K)
    vert = np.array([1.0, 0.0, 0.0])
    # Orbit labels: lam = fraction of the way from x* to the vertex. Half the
    # levels are log-spaced near the fixed point (small lam, where H ~ -lam^2),
    # half log-spaced in the gap 1 - lam near the edge of the simplex.
    h = n_levels // 2
    lam_in = np.logspace(-3, np.log10(0.5), h, endpoint=False)
    gap_out = np.logspace(np.log10(0.5), np.log10(gap_min), n_levels - h)
    gaps = np.concatenate([1 - lam_in, gap_out])
    rows = []
    for g in gaps:
        x = xs + (1 - g) * (vert - xs)
        x = np.clip(x, 1e-300, 1)
        x = x / x.sum()
        try:
            T, mu, B, xmin = orbit_average(K, x)
        except RuntimeError:
            continue
        rows.append((H(x, K), T, mu, B, xmin))
    arr = np.array(sorted(rows))
    return dict(H=arr[:, 0], period=arr[:, 1], mu=arr[:, 2], B=arr[:, 3],
                xmin=arr[:, 4])


def extinction_time_theory(K, N, x0, table=None, c_cut=1.0, n_grid=4000):
    """Mean first-passage time of H from H(x0) to the discreteness cutoff.

    Absorbing level H_c is the orbit whose minimum species fraction equals
    c_cut / N. Reflecting at the fixed point (H = 0). Returns T in the time
    units of K. This is an adiabatic (orbit-averaged) large-N approximation.
    """
    if table is None:
        table = orbit_table(K)
    Hs, mu, B, xmin = table["H"], table["mu"], table["B"], table["xmin"]
    # cutoff level
    lx = np.log(xmin)
    target = np.log(c_cut / N)
    if target < lx.min():
        raise ValueError("N too large for this orbit table; lower gap_min")
    order = np.argsort(lx)
    Hc = float(np.interp(target, lx[order], Hs[order]))
    H0 = float(H(x0, K))
    if H0 <= Hc:
        return 0.0
    # interpolation in s = ln(-H)
    s_tab = np.log(-Hs)
    o = np.argsort(s_tab)
    s_tab = s_tab[o]
    # rho*|H| and |H|/B tend to constants at the fixed point, so interpolate
    # those (np.interp then extrapolates flat, which is the right limit)
    rho_tab = (2 * mu / B * (-Hs))[o]
    invB_tab = ((-Hs) / B)[o]
    # grid of H from Hc to ~0
    s_lo = np.log(-Hs.max()) if Hs.max() < 0 else s_tab[0]
    hgrid = -np.exp(np.linspace(np.log(-Hc), max(s_lo, np.log(-Hc) - 30), n_grid))
    hgrid = np.sort(hgrid)            # increasing H (from Hc up toward 0)
    sg = np.log(-hgrid)
    rho = np.interp(sg, s_tab, rho_tab) / (-hgrid)
    invB = np.interp(sg, s_tab, invB_tab) / (-hgrid)
    # log psi(H) = int rho dH  (cumulative trapezoid)
    lpsi = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(hgrid))])
    # G(H) = int_H^{0} 2 psi(y)/psi(H) / B(y) dy  (N times T'(H))
    w = 2 * invB
    G = np.zeros_like(hgrid)
    for k in range(len(hgrid) - 2, -1, -1):
        # integrate from hgrid[k] to end using stable log weights
        seg = np.exp(lpsi[k:] - lpsi[k]) * w[k:]
        G[k] = np.trapezoid(seg, hgrid[k:])
    mask = hgrid <= H0
    Tn = np.trapezoid(G[mask], hgrid[mask])
    return float(N * Tn)
