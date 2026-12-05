"""Event-driven molecular dynamics (EDMD) of a reactive hard-disk RPS gas.

Exact dynamics: disks move ballistically between instantaneous elastic
collisions; collision times are solved analytically, so there is no time
step and no overlap error. The engine uses

  * a periodic square box of side L, disks of diameter d and mass m,
  * an M x M cell list (cell width >= d) with cell-crossing events,
  * one predicted event per particle stored in a tournament tree,
  * collision counters for lazy invalidation of stale predictions.

Each disk also carries a body orientation theta (its reaction site). Between
collisions theta evolves by free rotation (omega), rotational diffusion
(D_r), or both. Smooth hard disks exchange no torque, so omega is constant.

Reaction rule at a collision between attacker a and its prey b:

  criterion "site"   : angle(u_a, n_ab) <= half_angle[s_a]
  criterion "impact" : angle(v_a - v_b, n_ab) <= half_angle[s_a]
  plus, for both     : m (g . n)^2 / 4 >= Ea[s_a] * kT   (line-of-centres energy)

where u_a = (cos theta_a, sin theta_a), n_ab is the unit vector from a to b at
contact and g = v_a - v_b. On success b becomes species s_a. The collision
itself is always elastic, so total kinetic energy and momentum are conserved
exactly whatever the chemistry does.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from numba import njit

INF = 1e300
NO_EVENT = -100

# ---------------------------------------------------------------------------
# Tournament tree (min over per-particle event times)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _tree_build(tree, ev_time, P, N):
    for k in range(P):
        tree[P + k] = k if k < N else -1
    for node in range(P - 1, 0, -1):
        a = tree[2 * node]
        b = tree[2 * node + 1]
        if a < 0:
            tree[node] = b
        elif b < 0:
            tree[node] = a
        else:
            tree[node] = a if ev_time[a] <= ev_time[b] else b


@njit(cache=True)
def _tree_update(tree, ev_time, P, i):
    node = (P + i) >> 1
    while node >= 1:
        a = tree[2 * node]
        b = tree[2 * node + 1]
        if a < 0:
            w = b
        elif b < 0:
            w = a
        else:
            w = a if ev_time[a] <= ev_time[b] else b
        tree[node] = w
        node >>= 1


# ---------------------------------------------------------------------------
# Cell list (doubly linked)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _cell_remove(i, cell, head, nxt, prv):
    c = cell[i]
    if prv[i] >= 0:
        nxt[prv[i]] = nxt[i]
    else:
        head[c] = nxt[i]
    if nxt[i] >= 0:
        prv[nxt[i]] = prv[i]
    nxt[i] = -1
    prv[i] = -1


@njit(cache=True)
def _cell_insert(i, c, cell, head, nxt, prv):
    cell[i] = c
    prv[i] = -1
    nxt[i] = head[c]
    if head[c] >= 0:
        prv[head[c]] = i
    head[c] = i


# ---------------------------------------------------------------------------
# Particle advance and event prediction
# ---------------------------------------------------------------------------


@njit(cache=True)
def _advance(i, t, pos, vel, tref, theta, omega, Dr):
    dt = t - tref[i]
    if dt != 0.0:
        pos[i, 0] += vel[i, 0] * dt
        pos[i, 1] += vel[i, 1] * dt
        theta[i] += omega[i] * dt
        if Dr > 0.0:
            theta[i] += math.sqrt(2.0 * Dr * dt) * np.random.standard_normal()
        tref[i] = t


@njit(cache=True)
def _pair_time(i, j, t, pos, vel, tref, L, d2):
    """Time of next contact of i and j after t (INF if none)."""
    dti = t - tref[i]
    dtj = t - tref[j]
    dx = (pos[j, 0] + vel[j, 0] * dtj) - (pos[i, 0] + vel[i, 0] * dti)
    dy = (pos[j, 1] + vel[j, 1] * dtj) - (pos[i, 1] + vel[i, 1] * dti)
    dx -= L * math.floor(dx / L + 0.5)
    dy -= L * math.floor(dy / L + 0.5)
    dvx = vel[j, 0] - vel[i, 0]
    dvy = vel[j, 1] - vel[i, 1]
    b = dx * dvx + dy * dvy
    if b >= 0.0:
        return INF
    v2 = dvx * dvx + dvy * dvy
    r2 = dx * dx + dy * dy
    disc = b * b - v2 * (r2 - d2)
    if disc <= 0.0:
        return INF
    dt = (r2 - d2) / (-b + math.sqrt(disc))
    if dt < 0.0:
        dt = 0.0
    return t + dt


@njit(cache=True)
def _predict(i, t, pos, vel, tref, cell, head, nxt, M, w, L, d2,
             ev_time, ev_partner, ev_count, count, tree, P):
    # cell crossing
    c = cell[i]
    cx = c % M
    cy = c // M
    dti = t - tref[i]
    x = pos[i, 0] + vel[i, 0] * dti
    y = pos[i, 1] + vel[i, 1] * dti
    best = INF
    kind = NO_EVENT
    if vel[i, 0] > 0.0:
        tc = ((cx + 1) * w - x) / vel[i, 0]
        if tc < best:
            best = tc
            kind = -1
    elif vel[i, 0] < 0.0:
        tc = (cx * w - x) / vel[i, 0]
        if tc < best:
            best = tc
            kind = -2
    if vel[i, 1] > 0.0:
        tc = ((cy + 1) * w - y) / vel[i, 1]
        if tc < best:
            best = tc
            kind = -3
    elif vel[i, 1] < 0.0:
        tc = (cy * w - y) / vel[i, 1]
        if tc < best:
            best = tc
            kind = -4
    if best < 0.0:
        best = 0.0
    best += t
    partner_count = 0
    # collisions with neighbours in 3x3 cells
    for ox in range(-1, 2):
        nx = (cx + ox) % M
        for oy in range(-1, 2):
            ny = (cy + oy) % M
            j = head[ny * M + nx]
            while j >= 0:
                if j != i:
                    tc = _pair_time(i, j, t, pos, vel, tref, L, d2)
                    if tc < best:
                        best = tc
                        kind = j
                        partner_count = count[j]
                j = nxt[j]
    ev_time[i] = best
    ev_partner[i] = kind
    ev_count[i] = partner_count
    _tree_update(tree, ev_time, P, i)


# ---------------------------------------------------------------------------
# Main event loop
# ---------------------------------------------------------------------------


@njit(cache=True)
def _run(t_end, st_f, pos, vel, tref, theta, omega, species, cell, head, nxt,
         prv, ev_time, ev_partner, ev_count, count, tree, P, M, L, d, m, kT,
         Dr, criterion, cos_half, Ea, resample, reactions_on, stop_mode,
         stats, nsp, sample_dt, sample_t, sample_counts, n_samp_done,
         rxn_log, rxn_n):
    """Advance to t_end. st_f[0] holds the current time.

    stop_mode: 0 run to t_end, 1 stop at first extinction, 2 stop at fixation.
    stats (int64): [0] collisions, [1] cell crossings, [2] invalid events,
      [3..5] reactive attempts by attacker, [6..8] successes by attacker,
      [9..11] attempts failing geometry only, [12] first-extinct species,
      [13] winner.
    nsp: current species counts (int64[3]).
    Returns status: 0 reached t_end, 1 stop condition met, 2 sample buffer full.
    """
    N = pos.shape[0]
    d2 = d * d
    w = L / M
    t = st_f[0]
    prey = np.array([2, 0, 1])
    ns = n_samp_done[0]
    cap = sample_t.shape[0]
    while True:
        i = tree[1]
        te = ev_time[i]
        # samples strictly before the next event see the current state
        while sample_dt > 0.0 and ns < cap and sample_t[ns] <= min(te, t_end):
            for k in range(3):
                sample_counts[ns, k] = nsp[k]
            ns += 1
        if te > t_end:
            t = t_end
            st_f[0] = t
            n_samp_done[0] = ns
            return 0
        t = te
        j = ev_partner[i]
        if j >= 0:
            if count[j] != ev_count[i]:
                stats[2] += 1
                _predict(i, t, pos, vel, tref, cell, head, nxt, M, w, L, d2,
                         ev_time, ev_partner, ev_count, count, tree, P)
                continue
            # ---- collision i, j
            _advance(i, t, pos, vel, tref, theta, omega, Dr)
            _advance(j, t, pos, vel, tref, theta, omega, Dr)
            dx = pos[j, 0] - pos[i, 0]
            dy = pos[j, 1] - pos[i, 1]
            dx -= L * math.floor(dx / L + 0.5)
            dy -= L * math.floor(dy / L + 0.5)
            r = math.sqrt(dx * dx + dy * dy)
            nx_ = dx / r
            ny_ = dy / r
            gx = vel[i, 0] - vel[j, 0]
            gy = vel[i, 1] - vel[j, 1]
            gn = gx * nx_ + gy * ny_          # > 0 for approaching pair
            si = species[i]
            sj = species[j]
            if reactions_on and si != sj:
                # attacker a eats prey b
                if prey[si] == sj:
                    a = i
                    b = j
                    sa = si
                    ux = nx_            # unit vector a -> b
                    uy = ny_
                else:
                    a = j
                    b = i
                    sa = sj
                    ux = -nx_
                    uy = -ny_
                stats[3 + sa] += 1
                if criterion == 0:
                    cang = math.cos(theta[a]) * ux + math.sin(theta[a]) * uy
                else:
                    gax = vel[a, 0] - vel[b, 0]
                    gay = vel[a, 1] - vel[b, 1]
                    gnorm = math.sqrt(gax * gax + gay * gay)
                    cang = (gax * ux + gay * uy) / gnorm
                geo_ok = cang >= cos_half[sa]
                en_ok = 0.25 * m * gn * gn >= Ea[sa] * kT
                if not geo_ok:
                    stats[9 + sa] += 1
                if geo_ok and en_ok:
                    stats[6 + sa] += 1
                    sb = species[b]
                    species[b] = sa
                    nsp[sa] += 1
                    nsp[sb] -= 1
                    if rxn_n[0] < rxn_log.shape[0]:
                        k = rxn_n[0]
                        rxn_log[k, 0] = t
                        rxn_log[k, 1] = sa
                        rxn_n[0] = k + 1
                    if nsp[sb] == 0 and stats[12] < 0:
                        stats[12] = sb
                        st_f[1] = t
            # elastic momentum exchange (equal masses)
            vel[i, 0] -= gn * nx_
            vel[i, 1] -= gn * ny_
            vel[j, 0] += gn * nx_
            vel[j, 1] += gn * ny_
            if resample:
                theta[i] = 2.0 * math.pi * np.random.random()
                theta[j] = 2.0 * math.pi * np.random.random()
            count[i] += 1
            count[j] += 1
            stats[0] += 1
            _predict(i, t, pos, vel, tref, cell, head, nxt, M, w, L, d2,
                     ev_time, ev_partner, ev_count, count, tree, P)
            _predict(j, t, pos, vel, tref, cell, head, nxt, M, w, L, d2,
                     ev_time, ev_partner, ev_count, count, tree, P)
            if stop_mode == 1 and stats[12] >= 0:
                st_f[0] = t
                n_samp_done[0] = ns
                return 1
            if stop_mode == 2:
                nz = 0
                win = -1
                for k in range(3):
                    if nsp[k] > 0:
                        nz += 1
                        win = k
                if nz == 1:
                    stats[13] = win
                    st_f[2] = t
                    st_f[0] = t
                    n_samp_done[0] = ns
                    return 1
        elif j == NO_EVENT:
            st_f[0] = t_end
            n_samp_done[0] = ns
            return 0
        else:
            # ---- cell crossing
            _advance(i, t, pos, vel, tref, theta, omega, Dr)
            c = cell[i]
            cx = c % M
            cy = c // M
            if j == -1:
                cx += 1
                if cx == M:
                    cx = 0
                    pos[i, 0] -= L
            elif j == -2:
                cx -= 1
                if cx < 0:
                    cx = M - 1
                    pos[i, 0] += L
            elif j == -3:
                cy += 1
                if cy == M:
                    cy = 0
                    pos[i, 1] -= L
            else:
                cy -= 1
                if cy < 0:
                    cy = M - 1
                    pos[i, 1] += L
            _cell_remove(i, cell, head, nxt, prv)
            _cell_insert(i, cy * M + cx, cell, head, nxt, prv)
            stats[1] += 1
            _predict(i, t, pos, vel, tref, cell, head, nxt, M, w, L, d2,
                     ev_time, ev_partner, ev_count, count, tree, P)


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _sync_all(t, pos, vel, tref, theta, omega, Dr, L):
    for i in range(pos.shape[0]):
        _advance(i, t, pos, vel, tref, theta, omega, Dr)
        pos[i, 0] -= L * math.floor(pos[i, 0] / L)
        pos[i, 1] -= L * math.floor(pos[i, 1] / L)


@njit(cache=True)
def _predict_all(t, pos, vel, tref, cell, head, nxt, M, L, d, ev_time,
                 ev_partner, ev_count, count, tree, P):
    w = L / M
    N = pos.shape[0]
    for i in range(N):
        _predict(i, t, pos, vel, tref, cell, head, nxt, M, w, L, d * d,
                 ev_time, ev_partner, ev_count, count, tree, P)


# ---------------------------------------------------------------------------
# Python front end
# ---------------------------------------------------------------------------

@dataclass
class GasConfig:
    """All physical and numerical parameters of one gas simulation.

    Units: d = 1, m = 1, kT = 1 by default, so time is in units of
    d sqrt(m/kT).
    """
    N: int = 300
    packing: float = 0.10                 # area fraction phi
    counts: tuple | None = None           # initial (n_R, n_P, n_S); None = equal
    criterion: str = "site"               # "site" or "impact"
    half_angle: tuple = (math.pi, math.pi, math.pi)   # per attacker species, rad
    Ea_over_kT: tuple = (0.0, 0.0, 0.0)   # activation energy per attacker
    rotation: str = "free"                # "free", "frozen", "diffusive", "resample"
    Dr: float = 0.0                       # rotational diffusion (used if > 0)
    d: float = 1.0
    m: float = 1.0
    kT: float = 1.0
    equilibrate: float = 20.0             # time with reactions off before t=0
    seed: int = 0
    cell_width: float | None = None       # None = auto (about 2 disks per cell)

    def box_length(self):
        return math.sqrt(self.N * math.pi * self.d ** 2 / (4 * self.packing))


class Gas:
    """Reactive hard-disk gas. Typical use::

        g = Gas(GasConfig(N=400, half_angle=(pi/6, pi, pi/2)))
        out = g.run(t_end=200, sample_dt=0.5)
    """

    def __init__(self, cfg: GasConfig):
        self.cfg = cfg
        N = cfg.N
        _seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self._rng = np.random.default_rng(cfg.seed + 7919)
        L = cfg.box_length()
        self.L = L
        n_dens = N / (L * L)
        w_target = cfg.cell_width or max(cfg.d, math.sqrt(2.0 / n_dens))
        M = int(L // max(w_target, cfg.d))
        if M < 3:
            raise ValueError("box too small for the cell list (need L >= 3d)")
        self.M = M
        # --- positions on a square lattice, then melted
        side = int(math.ceil(math.sqrt(N)))
        a = L / side
        if a <= cfg.d * 1.0000001:
            raise ValueError("packing too high for lattice initialisation")
        idx = rng.permutation(side * side)[:N]
        pos = np.empty((N, 2))
        pos[:, 0] = (idx % side + 0.5) * a
        pos[:, 1] = (idx // side + 0.5) * a
        self.pos = pos
        # --- Maxwell velocities, zero momentum, exact temperature
        vel = rng.normal(0.0, math.sqrt(cfg.kT / cfg.m), size=(N, 2))
        vel -= vel.mean(axis=0)
        ke = 0.5 * cfg.m * np.sum(vel ** 2)
        vel *= math.sqrt(N * cfg.kT / ke)      # 2D: <KE> = N kT (minus 2 dof, ignored)
        self.vel = vel
        self.tref = np.zeros(N)
        self.theta = rng.uniform(0, 2 * math.pi, N)
        I = cfg.m * cfg.d ** 2 / 8.0
        if cfg.rotation in ("free",):
            self.omega = rng.normal(0.0, math.sqrt(cfg.kT / I), N)
        else:
            self.omega = np.zeros(N)
        self.Dr = cfg.Dr if cfg.rotation in ("diffusive", "free") else 0.0
        self.resample = cfg.rotation == "resample"
        # --- species
        if cfg.counts is None:
            base = np.array([N // 3] * 3)
            base[: N - base.sum()] += 1
        else:
            base = np.asarray(cfg.counts)
            assert base.sum() == N
        sp = np.repeat(np.arange(3), base)
        rng.shuffle(sp)
        self.species = sp.astype(np.int64)
        self.nsp = np.bincount(self.species, minlength=3).astype(np.int64)
        # --- cells
        w = L / M
        self.cell = np.empty(N, np.int64)
        self.head = -np.ones(M * M, np.int64)
        self.nxt = -np.ones(N, np.int64)
        self.prv = -np.ones(N, np.int64)
        for i in range(N):
            cx = min(int(pos[i, 0] // w), M - 1)
            cy = min(int(pos[i, 1] // w), M - 1)
            _cell_insert(i, cy * M + cx, self.cell, self.head, self.nxt, self.prv)
        # --- events
        P = 1
        while P < N:
            P <<= 1
        self.P = P
        self.ev_time = np.full(N, INF)
        self.ev_partner = np.full(N, NO_EVENT, np.int64)
        self.ev_count = np.zeros(N, np.int64)
        self.count = np.zeros(N, np.int64)
        self.tree = -np.ones(2 * P, np.int64)
        _tree_build(self.tree, self.ev_time, P, N)
        self.st = np.array([0.0, -1.0, -1.0])     # time, t_first_ext, t_fix
        self.stats = np.zeros(14, np.int64)
        self.stats[12] = -1
        self.stats[13] = -1
        _predict_all(0.0, self.pos, self.vel, self.tref, self.cell, self.head,
                     self.nxt, M, L, cfg.d, self.ev_time, self.ev_partner,
                     self.ev_count, self.count, self.tree, P)
        if cfg.criterion not in ("site", "impact"):
            raise ValueError("criterion must be 'site' or 'impact'")
        self.crit = 0 if cfg.criterion == "site" else 1
        ha = np.asarray(cfg.half_angle, float)
        if self.crit == 1:
            ha = np.minimum(ha, math.pi / 2)
        self.cos_half = np.cos(ha)
        # alpha = pi must always succeed despite roundoff
        self.cos_half[ha >= math.pi - 1e-12] = -2.0
        self.Ea = np.asarray(cfg.Ea_over_kT, float)
        # --- equilibrate with reactions off, then reset the clock to 0
        if cfg.equilibrate > 0:
            self._go(cfg.equilibrate, reactions=False, stop_mode=0)
            self._shift_clock(-self.st[0])
            self.stats[:12] = 0

    # -- internal -----------------------------------------------------------
    def _shift_clock(self, dt):
        self.tref += dt
        self.ev_time += dt
        self.st[0] += dt

    def _go(self, t_end, reactions=True, stop_mode=0, sample_dt=0.0,
            sample_t=None, sample_counts=None, rxn_log=None):
        if sample_t is None:
            sample_t = np.empty(0)
            sample_counts = np.empty((0, 3), np.int64)
        if rxn_log is None:
            rxn_log = np.empty((0, 2))
        nsd = np.zeros(1, np.int64)
        rn = np.zeros(1, np.int64)
        c = self.cfg
        status = _run(float(t_end), self.st, self.pos, self.vel, self.tref,
                      self.theta, self.omega, self.species, self.cell, self.head,
                      self.nxt, self.prv, self.ev_time, self.ev_partner,
                      self.ev_count, self.count, self.tree, self.P, self.M,
                      self.L, c.d, c.m, c.kT, self.Dr, self.crit, self.cos_half,
                      self.Ea, self.resample, reactions, stop_mode, self.stats,
                      self.nsp, sample_dt, sample_t, sample_counts, nsd,
                      rxn_log, rn)
        return status, int(nsd[0]), int(rn[0])

    # -- public -------------------------------------------------------------
    @property
    def time(self):
        return float(self.st[0])

    def run(self, t_end, sample_dt=0.5, stop="none", log_reactions=0,
            sample_times=None):
        """Advance to t_end, sampling species counts every sample_dt.

        stop: "none", "first_extinction" or "fixation".
        Returns dict with times, counts, and event statistics.
        """
        mode = {"none": 0, "first_extinction": 1, "fixation": 2}[stop]
        t0 = self.time
        if sample_times is not None:
            st = np.asarray(sample_times, float)
            st = st[(st >= t0) & (st <= t_end)]
            sample_dt = 1.0 if st.size else 0.0
        elif sample_dt > 0:
            st = np.arange(t0, t_end + 1e-12, sample_dt)
        else:
            st = np.empty(0)
        sc = np.zeros((st.size, 3), np.int64)
        rl = np.zeros((int(log_reactions), 2))
        status, ns, rn = self._go(t_end, True, mode, sample_dt, st, sc, rl)
        return dict(times=st[:ns], counts=sc[:ns], status=status,
                    t_end=self.time, reactions=rl[:rn], **self.summary())

    def summary(self):
        s = self.stats
        return dict(
            collisions=int(s[0]), crossings=int(s[1]), stale=int(s[2]),
            attempts=s[3:6].copy(), successes=s[6:9].copy(),
            geometry_failures=s[9:12].copy(),
            first_extinct=int(s[12]), winner=int(s[13]),
            t_first_extinction=float(self.st[1]), t_fixation=float(self.st[2]),
            counts_now=self.nsp.copy())

    def positions(self):
        """Positions at the current time (does not modify state)."""
        dt = self.time - self.tref
        p = self.pos + self.vel * dt[:, None]
        return np.mod(p, self.L)

    def kinetic_energy(self):
        return 0.5 * self.cfg.m * float(np.sum(self.vel ** 2))

    def momentum(self):
        return self.cfg.m * self.vel.sum(axis=0)

    def min_pair_distance(self):
        """O(N^2) overlap check, for tests."""
        p = self.positions()
        dx = p[:, None, :] - p[None, :, :]
        dx -= self.L * np.round(dx / self.L)
        r = np.sqrt((dx ** 2).sum(-1))
        np.fill_diagonal(r, np.inf)
        return float(r.min())

    def shuffle(self, what, rng=None):
        """Decorrelation control. Permute 'velocities' or 'positions' among
        all particles (or 'both'). Kinetic energy, momentum and the
        no-overlap condition are preserved exactly; species labels stay on
        their particles. Permuting velocities destroys species-speed
        correlations while keeping spatial structure; permuting positions
        destroys spatial structure while keeping species-speed correlations.
        """
        rng = rng or self._rng
        N = self.cfg.N
        t = self.time
        _sync_all(t, self.pos, self.vel, self.tref, self.theta, self.omega,
                  self.Dr, self.L)
        if what in ("velocities", "both"):
            self.vel[:] = self.vel[rng.permutation(N)]
        if what in ("positions", "both"):
            self.pos[:] = self.pos[rng.permutation(N)]
        # rebuild cells and all predictions
        w = self.L / self.M
        self.head[:] = -1
        self.nxt[:] = -1
        self.prv[:] = -1
        for i in range(N):
            cx = min(int(self.pos[i, 0] // w), self.M - 1)
            cy = min(int(self.pos[i, 1] // w), self.M - 1)
            _cell_insert(i, cy * self.M + cx, self.cell, self.head, self.nxt, self.prv)
        self.count += 1
        _predict_all(t, self.pos, self.vel, self.tref, self.cell, self.head,
                     self.nxt, self.M, self.L, self.cfg.d, self.ev_time,
                     self.ev_partner, self.ev_count, self.count, self.tree, self.P)

    def run_with_shuffles(self, t_end, every, what, sample_dt=0.5, stop="none"):
        """Like run(), but applies shuffle(what) every 'every' time units."""
        grid = np.arange(self.time, t_end + 1e-12, sample_dt) if sample_dt > 0 else np.empty(0)
        times, counts = [], []
        out = None
        while self.time < t_end - 1e-12:
            seg = min(self.time + every, t_end)
            sel = grid[(grid >= self.time) & ((grid < seg) | (seg >= t_end))]
            out = self.run(seg, stop=stop, sample_times=sel)
            times.append(out["times"])
            counts.append(out["counts"])
            if out["status"] == 1:
                break
            self.shuffle(what)
        out["times"] = np.concatenate(times)
        out["counts"] = np.concatenate(counts)
        return out

    def config_dict(self):
        return asdict(self.cfg)
