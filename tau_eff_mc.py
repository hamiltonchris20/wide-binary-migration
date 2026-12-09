"""
Effective age of wide binaries in a Galaxy with radial migration.

Monte Carlo of migration histories, the lognormal model for tau_eff/tau, and
examples: the fractions of wide binaries disrupted, or driven beyond a given
eccentricity, by the Galactic tide plus stellar encounters, with and without
migration; and the collision model of Kaib & Raymond (2014) with migration.

Usage:     python tau_eff_mc.py STAGE [STAGE ...]
           stages: pod  sims  direct  conv  tables  sens  kr14  sigma  occupancy  blur
                   survivors  center  figs  explore  all
           python -u tau_eff_mc.py all > numbers.txt    regenerates everything
Requires:  numpy, scipy, matplotlib, smplotlib, numba
Writes:    fp_<a>.npz (cached simulations; delete one to rerun it), boost_table.txt,
           the figures, and prints the numbers quoted in the text.
Memory:    about 1 GB peak footprint; the dynamics use NUMBA_NUM_THREADS threads.

Model
-----
A binary of age tau is observed today at guiding radius R0.  Its guiding
radius R_g(t) has performed a driftless random walk with
<(Delta R_g)^2> = D t, reflected at R_g = 0.  Stars are born with surface
density ~ exp(-R/Rs), i.e. with number per unit radius ~ R exp(-R/Rs).
Perturbation rates scale with the local density ~ exp(-R/Rd), so

    tau_eff = int_0^tau exp[-(R_g(t) - R0)/Rd] dt .
"""
import os
import sys
import numpy as np
from numba import njit, prange
from scipy.stats import norm

# ----------------------------------------------------------------------
# Fiducial parameters
# ----------------------------------------------------------------------
D = 1.30        # migration diffusion coefficient [kpc^2 / Gyr]
                # (Modak, Hackshaw & Hawkins 2026: rms 2.79 kpc at 6 Gyr)
R0 = 8.0        # present-day guiding radius [kpc]
RD = 2.5        # scale length of the perturber density [kpc]
RS = 3.0        # scale length of the birth (star-formation) profile [kpc]
TAU_MAX = 10.0  # oldest binaries considered [Gyr]

# wide-binary dynamics (units below: pc, Myr, Msun)
G = 4.4985e-3          # pc^3 / Msun / Myr^2
KMS = 1.0227           # 1 km/s in pc/Myr
AU = 4.8481e-6         # pc
RSUN = 2.2546e-8       # pc
RHO0 = 0.1             # local mass density, sets the tide [Msun / pc^3]
N_P = 0.1              # number density of perturbing stars [pc^-3]
M_P = 0.5              # perturber mass [Msun]
SIGMA = 40.0 * KMS     # 1D dispersion of binary-perturber relative velocity
MB = 1.0               # binary mass (two equal stars) [Msun]
BFAC = 10.0            # maximum impact parameter in units of the semimajor axis
A_MAX = 2.0e5 * AU     # binaries wider than this count as disrupted
T_EXPOSE = 160000.0    # longest exposure simulated [Myr]
TIDE_STEP = 0.005      # tide time step in units of 1/nu
E_THR = np.array([0.90, 0.95, 0.99, 0.999])     # eccentricity thresholds
Q_THR = np.array([100.0, 30.0, 10.0]) * AU      # pericentre thresholds

# (semimajor axis [au], number of binaries, seed, exposure simulated [Myr])
RUNS = ((1000.0, 60000, 500000, 160000.0), (2000.0, 60000, 1000000, 160000.0),
        (5000.0, 40000, 2000000, 160000.0), (10000.0, 20000, 3000000, 100000.0),
        (20000.0, 20000, 4000000, 60000.0),
        # extra separations, used only for the boost against semimajor axis
        (3000.0, 30000, 2500000, 160000.0), (7000.0, 20000, 2700000, 100000.0),
        (15000.0, 20000, 3500000, 60000.0), (30000.0, 20000, 4500000, 40000.0))


# ----------------------------------------------------------------------
# Lognormal model
# ----------------------------------------------------------------------
def birth_moments(tau, D=D, R0=R0, Rd=RD, Rs=RS):
    """Mean and variance of y_b = (R0 - R_b)/Rd over the distribution of birth
    radii p(R_b) ~ R_b exp[-(R_b - Rbm)^2 / (2 D tau)], R_b > 0, Rbm = R0 - D tau/Rs."""
    tau = np.asarray(tau, dtype=float)
    sig = np.sqrt(D * tau)
    mm = R0 - D * tau / Rs
    h = norm.pdf(mm / sig) / norm.cdf(mm / sig)
    den = mm + sig * h
    r1 = mm + sig**2 / den
    r2 = (mm**3 + 3.0 * mm * sig**2 + (mm**2 + 2.0 * sig**2) * sig * h) / den
    return (R0 - r1) / Rd, (r2 - r1**2) / Rd**2


def lognormal_params(tau, D=D, R0=R0, Rd=RD, Rs=RS, mode="today", form="letter"):
    """Mean mu and standard deviation s of ln(tau_eff/tau).
    mode 'today': binaries found at R0 today.  mode 'born': binaries born at R0.
    form 'young': equation (4) of the paper, the closed form valid for
    Rbm = R0 - D tau/Rs > 2 sqrt(D tau).  'letter': in terms of the exact mean
    and variance of the birth radius (the form of an earlier draft; not used in
    the paper).  'full': the same with the higher-order terms kept."""
    tau = np.asarray(tau, dtype=float)
    lam2 = D * tau / Rd**2
    if mode == "born":
        return lam2 / 12.0, np.sqrt(lam2 / 3.0)
    if form == "young":
        Rb_mean = R0 - D * tau / Rs
        return 0.5 * lam2 * (1.0 / 6.0 + Rd / Rs - Rd / Rb_mean), np.sqrt(lam2 / 3.0)
    yb, vb = birth_moments(tau, D, R0, Rd, Rs)
    if form == "full":
        return (yb / 2.0 + (yb**2 + vb) / 24.0 + lam2 / 24.0,
                np.sqrt(vb / 4.0 * (1.0 + yb / 6.0)**2 + vb**2 / 288.0 + lam2 / 12.0))
    return yb / 2.0 + lam2 / 12.0, np.sqrt(vb / 4.0 * (1.0 + yb / 6.0)**2 + lam2 / 12.0)


# ----------------------------------------------------------------------
# Monte Carlo of migration histories
# ----------------------------------------------------------------------
def _variance_clock(tau, u, D, d_early, t_switch):
    """Variance of the random walk accumulated by time u*tau, as a fraction of
    the total, and the total [kpc^2].  The diffusion coefficient is D, times
    d_early at lookback times greater than t_switch."""
    early = np.clip(tau - t_switch, 0.0, None)[:, None]     # duration of the early epoch
    t = u[None, :] * tau[:, None]
    v = D * (d_early * np.minimum(t, early) + np.clip(t - early, 0.0, None))
    return v / v[:, -1:], v[:, -1]


def _draw_start(vtot, rng, mode, boundary, R0, Rs, jac, rb_min):
    """Starting point z of the unreflected walk that ends at R0.  The birth
    radius is |z|.  Target density ~ |z|^jac exp(-|z|/Rs) exp[-(z-R0)^2/(2 vtot)];
    z < 0 is the image that represents paths reflected at R = 0."""
    n = vtot.size
    if mode == "born":
        return np.full(n, R0)
    sig = np.sqrt(vtot)
    peak = (Rs / np.e) if jac else 1.0
    out = np.empty(n)
    todo = np.ones(n, dtype=bool)
    while todo.any():
        m = int(todo.sum())
        z = R0 + sig[todo] * rng.standard_normal(m)
        az = np.abs(z)
        w = (az if jac else 1.0) * np.exp(-az / Rs) / peak
        ok = (rng.random(m) < w) & (az >= rb_min)
        if boundary != "reflect":
            ok &= z > 0.0
        idx = np.flatnonzero(todo)[ok]
        out[idx] = z[ok]
        todo[idx] = False
    return out


def _paths(tau, rng, mode, boundary, nstep, D, R0, Rs, jac, rb_min, d_early, t_switch):
    """Guiding radii R_g on nstep+1 equal time steps for binaries of ages tau.
    Returns (r, keep): keep is False for histories that must be discarded
    (boundary 'discard': those that reach R < 0)."""
    u = np.linspace(0.0, 1.0, nstep + 1)
    s, vtot = _variance_clock(tau, u, D, d_early, t_switch)
    z = _draw_start(vtot, rng, mode, boundary, R0, Rs, jac, rb_min)
    m = tau.size
    w = np.zeros((m, nstep + 1))
    w[:, 1:] = np.cumsum(rng.standard_normal((m, nstep)) * np.sqrt(np.diff(s, axis=1)), axis=1)
    if mode == "born":
        r = R0 + np.sqrt(vtot)[:, None] * w
    else:
        r = z[:, None] + (R0 - z[:, None]) * s + np.sqrt(vtot)[:, None] * (w - s * w[:, -1:])
    if boundary == "reflect":
        return np.abs(r), np.ones(m, dtype=bool)
    return r, r.min(axis=1) > 0.0


def monte_carlo(tau, rng, mode="today", boundary="reflect", nstep=400, chunk=50000,
                D=D, R0=R0, Rd=RD, Rs=RS, jac=True, rb_min=0.0, d_early=1.0,
                t_switch=1e9, return_rb=False):
    """Return x = tau_eff/tau for binaries of age(s) tau.

    mode 'today': found at R0 today (random walk conditioned on both ends).
    mode 'born':  born at R0, random-walking freely since.
    boundary 'reflect': walk reflected at R = 0.  'discard': histories that
    reach R < 0 are discarded.
    Returns (x, tau, discarded fraction[, birth radius])."""
    tau = np.atleast_1d(tau).astype(float)
    n_tot = tau.size
    x = np.empty(n_tot)
    rb = np.empty(n_tot)
    keep = np.ones(n_tot, dtype=bool)
    for i0 in range(0, n_tot, chunk):
        sl = slice(i0, min(i0 + chunk, n_tot))
        r, keep[sl] = _paths(tau[sl], rng, mode, boundary, nstep, D, R0, Rs, jac, rb_min,
                             d_early, t_switch)
        f = np.exp(-(r - R0) / Rd)
        x[sl] = (f[:, 1:] + f[:, :-1]).sum(axis=1) / (2.0 * nstep)   # trapezoid
        rb[sl] = r[:, 0]
    out = (x[keep], tau[keep], 1.0 - keep.mean())
    return out + (rb[keep],) if return_rb else out


def density_histories(tau, n, rng, mode="today", nstep=400, D=D, R0=R0, Rd=RD, Rs=RS):
    """Density factor exp[-(R_g - R0)/Rd] on nstep+1 equal time steps, for n
    binaries of age tau (reflecting boundary).  Shape (n, nstep+1)."""
    r, _ = _paths(np.full(n, float(tau)), rng, mode, "reflect", nstep, D, R0, Rs, True, 0.0,
                  1.0, 1e9)
    return np.exp(-(r - R0) / Rd)


# ----------------------------------------------------------------------
# Wide binary under the vertical Galactic tide plus stellar encounters
#
# Tide: orbit-averaged Hamiltonian of Heisler & Tremaine (1986),
#   H = pi G rho a^2 (5 e_z^2 - j_z^2 + 1 - e^2),
# evolved in vector form (j = sqrt(1-e^2) jhat, e = eccentricity vector).
# Encounters: a Poisson process of straight-line impulses on each star from
# perturbers with Maxwellian relative velocities and impact parameters out
# to bfac * a.
# ----------------------------------------------------------------------
@njit(cache=True)
def _tide_rhs(jx, jy, jz, ex, ey, ez, nu):
    # dj/dt = nu [ 2 jz (j x z) - 10 ez (e x z) ]
    # de/dt = nu [ 2 jz (e x z) - 10 ez (j x z) + 2 (j x e) ]
    djx = nu * (2.0 * jz * jy - 10.0 * ez * ey)
    djy = nu * (-2.0 * jz * jx + 10.0 * ez * ex)
    djz = 0.0
    cx = jy * ez - jz * ey
    cy = jz * ex - jx * ez
    cz = jx * ey - jy * ex
    dex = nu * (2.0 * jz * ey - 10.0 * ez * jy + 2.0 * cx)
    dey = nu * (-2.0 * jz * ex + 10.0 * ez * jx + 2.0 * cy)
    dez = nu * (2.0 * cz)
    return djx, djy, djz, dex, dey, dez


@njit(cache=True)
def _tide_step(jx, jy, jz, ex, ey, ez, nu, dt):
    # classical RK4
    k1 = _tide_rhs(jx, jy, jz, ex, ey, ez, nu)
    h = 0.5 * dt
    k2 = _tide_rhs(jx + h * k1[0], jy + h * k1[1], jz + h * k1[2],
                   ex + h * k1[3], ey + h * k1[4], ez + h * k1[5], nu)
    k3 = _tide_rhs(jx + h * k2[0], jy + h * k2[1], jz + h * k2[2],
                   ex + h * k2[3], ey + h * k2[4], ez + h * k2[5], nu)
    k4 = _tide_rhs(jx + dt * k3[0], jy + dt * k3[1], jz + dt * k3[2],
                   ex + dt * k3[3], ey + dt * k3[4], ez + dt * k3[5], nu)
    w = dt / 6.0
    return (jx + w * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            jy + w * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            jz + w * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
            ex + w * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]),
            ey + w * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]),
            ez + w * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5]))


@njit(cache=True)
def _iso():
    z = 2.0 * np.random.random() - 1.0
    ph = 2.0 * np.pi * np.random.random()
    s = np.sqrt(1.0 - z * z)
    return s * np.cos(ph), s * np.sin(ph), z


@njit(cache=True)
def _perp(ux, uy, uz):
    # unit vector perpendicular to unit vector u
    if abs(uz) < 0.9:
        px, py, pz = uy, -ux, 0.0          # u x z
    else:
        px, py, pz = 0.0, uz, -uy          # u x x
    nrm = np.sqrt(px * px + py * py + pz * pz)
    return px / nrm, py / nrm, pz / nrm


@njit(cache=True)
def _kick(rx, ry, rz, m_p, sigma, bmax, mb):
    """Change in the relative velocity of an equal-mass binary with separation
    vector r due to one perturber (impulse approximation)."""
    g = -np.log(np.random.random() * np.random.random())
    V = sigma * np.sqrt(2.0 * g)             # flux-weighted Maxwellian speed
    ux, uy, uz = _iso()
    px, py, pz = _perp(ux, uy, uz)
    qx, qy, qz = uy * pz - uz * py, uz * px - ux * pz, ux * py - uy * px
    b = bmax * np.sqrt(np.random.random())
    ph = 2.0 * np.pi * np.random.random()
    bx = b * (np.cos(ph) * px + np.sin(ph) * qx)
    by = b * (np.cos(ph) * py + np.sin(ph) * qy)
    bz = b * (np.cos(ph) * pz + np.sin(ph) * qz)
    b90sq = (G * (m_p + 0.5 * mb) / (V * V)) ** 2
    pref = 2.0 * G * m_p / V
    dvx = 0.0
    dvy = 0.0
    dvz = 0.0
    for sgn in (-0.5, 0.5):                  # star 1 at -r/2, star 2 at +r/2
        sx, sy, sz = sgn * rx, sgn * ry, sgn * rz
        par = sx * ux + sy * uy + sz * uz
        cx, cy, cz = bx - (sx - par * ux), by - (sy - par * uy), bz - (sz - par * uz)
        f = pref / (cx * cx + cy * cy + cz * cz + b90sq)
        s2 = 1.0 if sgn > 0 else -1.0
        dvx += s2 * f * cx
        dvy += s2 * f * cy
        dvz += s2 * f * cz
    return dvx, dvy, dvz


@njit(cache=True)
def _fac_at(fac, row, t, t_fac):
    """Density factor at time t, by linear interpolation on a uniform grid over [0, t_fac]."""
    k = fac.shape[1] - 1
    s = t / t_fac * k
    if s >= k:
        return fac[row, k]
    j = int(s)
    w = s - j
    return (1.0 - w) * fac[row, j] + w * fac[row, j + 1]


@njit(cache=True)
def _mark(t_e, t_q, i, e_now, a, t, e_thr, q_thr):
    for k in range(e_thr.size):
        if t_e[i, k] > 1e300 and e_now > e_thr[k]:
            t_e[i, k] = t
    q_now = a * (1.0 - e_now)
    for k in range(q_thr.size):
        if t_q[i, k] > 1e300 and q_now < q_thr[k]:
            t_q[i, k] = t


@njit(parallel=True, cache=True)
def evolve(n, a0, t_max, rho, n_p, m_p, sigma, mb, bfac, a_max, e_thr, q_thr,
           tide_on, enc_on, seed, tide_step, fac, t_fac, sig_exp=0.0):
    """Evolve n binaries (isotropic orientations, thermal eccentricities,
    initial semimajor axis a0) for a time t_max.

    fac[row, :] is the density factor multiplying rho and n_p on a uniform time
    grid over [0, t_fac]: one row per binary, or a single row used for all.
    The velocity dispersion of the perturbers is sigma * fac**sig_exp, so that
    sig_exp = Rd/R_sigma describes a dispersion with scale length R_sigma.

    Returns t_e[i, k]: time at which e first exceeds e_thr[k],
            t_q[i, k]: time at which a(1-e) first falls below q_thr[k],
            t_dis[i]:  time of disruption,
    each inf if never; t_e and t_q are -1 if the binary was born past the threshold.
    The binary is followed until it is disrupted or t_max is reached."""
    ne = e_thr.size
    nq = q_thr.size
    t_e = np.full((n, ne), np.inf)
    t_q = np.full((n, nq), np.inf)
    t_dis = np.full(n, np.inf)
    vbar = np.sqrt(8.0 / np.pi) * sigma
    for i in prange(n):
        np.random.seed(seed + i)
        row = np.int64(i) % np.int64(fac.shape[0])
        e = np.sqrt(np.random.random())
        jhx, jhy, jhz = _iso()
        px, py, pz = _perp(jhx, jhy, jhz)
        qx, qy, qz = jhy * pz - jhz * py, jhz * px - jhx * pz, jhx * py - jhy * px
        ph = 2.0 * np.pi * np.random.random()
        ehx = np.cos(ph) * px + np.sin(ph) * qx
        ehy = np.cos(ph) * py + np.sin(ph) * qy
        ehz = np.cos(ph) * pz + np.sin(ph) * qz
        jm = np.sqrt(1.0 - e * e)
        jx, jy, jz = jm * jhx, jm * jhy, jm * jhz
        ex, ey, ez = e * ehx, e * ehy, e * ehz
        a = a0
        t = 0.0
        for k in range(ne):
            if e >= e_thr[k]:
                t_e[i, k] = -1.0
        for k in range(nq):
            if a * (1.0 - e) <= q_thr[k]:
                t_q[i, k] = -1.0
        t_enc = np.inf
        if enc_on:
            f = _fac_at(fac, row, 0.0, t_fac)
            t_enc = -np.log(np.random.random()) / (n_p * f * np.pi * (bfac * a) ** 2 * vbar
                                                   * f ** sig_exp)
        while t < t_max:
            f = _fac_at(fac, row, t, t_fac)
            nb = np.sqrt(G * mb / (a * a * a))
            dt = t_enc - t
            hit = True
            nu = 0.0
            if tide_on:
                nu = np.pi * G * rho * f / nb
                if dt > tide_step / nu:
                    dt = tide_step / nu
                    hit = False
            last = False
            if t + dt >= t_max:
                dt = t_max - t
                hit = False
                last = True
            t += dt
            if tide_on:
                jx, jy, jz, ex, ey, ez = _tide_step(jx, jy, jz, ex, ey, ez, nu, dt)
                _mark(t_e, t_q, i, np.sqrt(ex * ex + ey * ey + ez * ez), a, t, e_thr, q_thr)
            if last:
                break
            if hit:
                e2 = ex * ex + ey * ey + ez * ez
                e = np.sqrt(e2)
                jm = np.sqrt(jx * jx + jy * jy + jz * jz)
                jhx, jhy, jhz = jx / jm, jy / jm, jz / jm
                if e > 1e-10:
                    ehx, ehy, ehz = ex / e, ey / e, ez / e
                else:
                    ehx, ehy, ehz = _perp(jhx, jhy, jhz)
                qx, qy, qz = jhy * ehz - jhz * ehy, jhz * ehx - jhx * ehz, jhx * ehy - jhy * ehx
                # eccentric anomaly sampled uniformly in time
                while True:
                    E = 2.0 * np.pi * np.random.random()
                    if np.random.random() * (1.0 + e) < 1.0 - e * np.cos(E):
                        break
                cE, sE = np.cos(E), np.sin(E)
                b1 = np.sqrt(max(1.0 - e2, 0.0))
                xr = a * (cE - e)
                yr = a * b1 * sE
                rr = a * (1.0 - e * cE)
                vf = nb * a * a / rr
                rx, ry, rz = xr * ehx + yr * qx, xr * ehy + yr * qy, xr * ehz + yr * qz
                vx = vf * (-sE * ehx + b1 * cE * qx)
                vy = vf * (-sE * ehy + b1 * cE * qy)
                vz = vf * (-sE * ehz + b1 * cE * qz)
                dvx, dvy, dvz = _kick(rx, ry, rz, m_p, sigma * f ** sig_exp, bfac * a, mb)
                vx += dvx
                vy += dvy
                vz += dvz
                en = 0.5 * (vx * vx + vy * vy + vz * vz) - G * mb / rr
                if en >= 0.0:
                    t_dis[i] = t
                    break
                a = -0.5 * G * mb / en
                if a > a_max:
                    t_dis[i] = t
                    break
                hx, hy, hz = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
                gm = G * mb
                ex = (vy * hz - vz * hy) / gm - rx / rr
                ey = (vz * hx - vx * hz) / gm - ry / rr
                ez = (vx * hy - vy * hx) / gm - rz / rr
                lc = np.sqrt(gm * a)
                jx, jy, jz = hx / lc, hy / lc, hz / lc
                _mark(t_e, t_q, i, np.sqrt(ex * ex + ey * ey + ez * ez), a, t, e_thr, q_thr)
                f = _fac_at(fac, row, t, t_fac)
                t_enc = t - np.log(np.random.random()) / (n_p * f * np.pi * (bfac * a) ** 2 * vbar
                                                          * f ** sig_exp)
    return t_e, t_q, t_dis


@njit(parallel=True, cache=True)
def occupancy(n, a0, t_max, rho, n_p, m_p, sigma, mb, bfac, a_max, e_hi, q_lo, seed,
              tide_step, fac, t_fac):
    """The same dynamics as evolve.  Returns for each binary the time spent with e > e_hi and
    the number of pericenter passages made with a(1-e) < q_lo, both up to disruption or t_max,
    and the time of disruption."""
    t_hi = np.zeros(n)
    n_peri = np.zeros(n)
    t_dis = np.full(n, np.inf)
    vbar = np.sqrt(8.0 / np.pi) * sigma
    for i in prange(n):
        np.random.seed(seed + i)
        row = np.int64(i) % np.int64(fac.shape[0])
        e = np.sqrt(np.random.random())
        jhx, jhy, jhz = _iso()
        px, py, pz = _perp(jhx, jhy, jhz)
        qx, qy, qz = jhy * pz - jhz * py, jhz * px - jhx * pz, jhx * py - jhy * px
        ph = 2.0 * np.pi * np.random.random()
        ehx = np.cos(ph) * px + np.sin(ph) * qx
        ehy = np.cos(ph) * py + np.sin(ph) * qy
        ehz = np.cos(ph) * pz + np.sin(ph) * qz
        jm = np.sqrt(1.0 - e * e)
        jx, jy, jz = jm * jhx, jm * jhy, jm * jhz
        ex, ey, ez = e * ehx, e * ehy, e * ehz
        a = a0
        t = 0.0
        f = _fac_at(fac, row, 0.0, t_fac)
        t_enc = -np.log(np.random.random()) / (n_p * f * np.pi * (bfac * a) ** 2 * vbar)
        while t < t_max:
            f = _fac_at(fac, row, t, t_fac)
            nb = np.sqrt(G * mb / (a * a * a))
            dt = t_enc - t
            hit = True
            nu = np.pi * G * rho * f / nb
            if dt > tide_step / nu:
                dt = tide_step / nu
                hit = False
            last = False
            if t + dt >= t_max:
                dt = t_max - t
                hit = False
                last = True
            e_now = np.sqrt(ex * ex + ey * ey + ez * ez)
            if e_now > e_hi:
                t_hi[i] += dt
            if a * (1.0 - e_now) < q_lo:
                n_peri[i] += dt * nb / (2.0 * np.pi)
            t += dt
            jx, jy, jz, ex, ey, ez = _tide_step(jx, jy, jz, ex, ey, ez, nu, dt)
            if last:
                break
            if hit:
                e2 = ex * ex + ey * ey + ez * ez
                e = np.sqrt(e2)
                jm = np.sqrt(jx * jx + jy * jy + jz * jz)
                jhx, jhy, jhz = jx / jm, jy / jm, jz / jm
                if e > 1e-10:
                    ehx, ehy, ehz = ex / e, ey / e, ez / e
                else:
                    ehx, ehy, ehz = _perp(jhx, jhy, jhz)
                qx, qy, qz = jhy * ehz - jhz * ehy, jhz * ehx - jhx * ehz, jhx * ehy - jhy * ehx
                while True:
                    E = 2.0 * np.pi * np.random.random()
                    if np.random.random() * (1.0 + e) < 1.0 - e * np.cos(E):
                        break
                cE, sE = np.cos(E), np.sin(E)
                b1 = np.sqrt(max(1.0 - e2, 0.0))
                xr = a * (cE - e)
                yr = a * b1 * sE
                rr = a * (1.0 - e * cE)
                vf = nb * a * a / rr
                rx, ry, rz = xr * ehx + yr * qx, xr * ehy + yr * qy, xr * ehz + yr * qz
                vx = vf * (-sE * ehx + b1 * cE * qx)
                vy = vf * (-sE * ehy + b1 * cE * qy)
                vz = vf * (-sE * ehz + b1 * cE * qz)
                dvx, dvy, dvz = _kick(rx, ry, rz, m_p, sigma, bfac * a, mb)
                vx += dvx
                vy += dvy
                vz += dvz
                en = 0.5 * (vx * vx + vy * vy + vz * vz) - G * mb / rr
                if en >= 0.0:
                    t_dis[i] = t
                    break
                a = -0.5 * G * mb / en
                if a > a_max:
                    t_dis[i] = t
                    break
                hx, hy, hz = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
                gm = G * mb
                ex = (vy * hz - vz * hy) / gm - rx / rr
                ey = (vz * hx - vx * hz) / gm - ry / rr
                ez = (vx * hy - vy * hx) / gm - rz / rr
                lc = np.sqrt(gm * a)
                jx, jy, jz = hx / lc, hy / lc, hz / lc
                f = _fac_at(fac, row, t, t_fac)
                t_enc = t - np.log(np.random.random()) / (n_p * f * np.pi * (bfac * a) ** 2 * vbar)
    return t_hi, n_peri, t_dis


ONES = np.ones((1, 2))


def load_occupancy(a_au, rng, n=20000, tau=10.0, e_hi=0.99, q_lo=10.0):
    """Time above e_hi [Myr] and number of pericenter passages within q_lo [au] in tau [Gyr],
    without migration and along migration histories of binaries found at R0 today.  Cached."""
    name = "occ_%d.npz" % int(a_au)
    if not os.path.exists(name):
        args = (RHO0, N_P, M_P, SIGMA, MB, BFAC, A_MAX, e_hi, q_lo * AU)
        t0, p0, d0 = occupancy(n, a_au * AU, tau * 1e3, *args, 12000000, TIDE_STEP, ONES, tau * 1e3)
        fac = density_histories(tau, n, rng)
        x = (fac[:, 1:] + fac[:, :-1]).sum(axis=1) / (2.0 * (fac.shape[1] - 1))
        t1, p1, d1 = occupancy(n, a_au * AU, tau * 1e3, *args, 13000000, TIDE_STEP, fac, tau * 1e3)
        np.savez(name, t0=t0, p0=p0, d0=d0, t1=t1, p1=p1, d1=d1, x=x, tau=tau)
    return np.load(name)


def stage_occupancy(rng):
    """Quantities that are set by the true time spent at high eccentricity, which the effective
    age does not rescale."""
    print("\nTime spent with e > 0.99 and pericenter passages within 10 au, in 10 Gyr "
          "(no migration | found at R0 today, integrated along each history)")
    for a_au in (2000.0, 10000.0):
        d = load_occupancy(a_au, rng)
        n = d["t0"].size
        out = []
        for lab, t, p, td in (("no migration", d["t0"], d["p0"], d["d0"]),
                              ("migration", d["t1"], d["p1"], d["d1"])):
            out.append(f"{lab}: mean time above 0.99 {t.mean():.1f} +- {t.std() / np.sqrt(n):.1f} "
                       f"Myr, ever above {np.mean(t > 0):.3f}, mean per visitor "
                       f"{t[t > 0].mean():.0f} Myr; passages within 10 au mean {p.mean():.1f} +- "
                       f"{p.std() / np.sqrt(n):.1f}, fraction with >= 1 {np.mean(p >= 1):.3f}, "
                       f">= 100 {np.mean(p >= 100):.3f}; disrupted {np.mean(np.isfinite(td)):.3f}")
        print(f"  a = {a_au:6.0f} au | " + " | ".join(out))
        print(f"      ratios (migration / none): time above 0.99 x{d['t1'].mean() / d['t0'].mean():.2f}, "
              f"ever above x{np.mean(d['t1'] > 0) / np.mean(d['t0'] > 0):.2f}, passages "
              f"x{d['p1'].mean() / d['p0'].mean():.2f}, >= 1 passage "
              f"x{np.mean(d['p1'] >= 1) / np.mean(d['p0'] >= 1):.2f}", flush=True)


def load_run(a_au, n, seed, t_max=T_EXPOSE, tag="", tide_on=True, enc_on=True,
             tide_step=TIDE_STEP):
    """Simulation at fixed solar-neighborhood density, cached on disk [times in Myr]."""
    name = "fp_%d%s.npz" % (int(a_au), tag)
    if not os.path.exists(name):
        t_e, t_q, t_dis = evolve(n, a_au * AU, t_max, RHO0, N_P, M_P, SIGMA, MB, BFAC, A_MAX,
                                 E_THR, Q_THR, tide_on, enc_on, seed, tide_step, ONES, t_max)
        np.savez(name, t_e=t_e, t_q=t_q, t_dis=t_dis, t_max=t_max)
    d = np.load(name)
    return d["t_e"], d["t_q"], d["t_dis"], float(d["t_max"])


class Cdf:
    """Fraction F(t) of binaries in which an event has occurred after exposure t [Gyr],
    among those that had not already passed the threshold at birth."""

    def __init__(self, t_event_myr, t_cap=T_EXPOSE):
        ok = t_event_myr >= 0.0
        t = t_event_myr[ok]
        self.n = t.size
        self.ts = np.sort(t[np.isfinite(t)]) / 1e3
        self.cap = t_cap / 1e3

    def __call__(self, t_gyr):
        return np.searchsorted(self.ts, np.minimum(t_gyr, self.cap)) / self.n

    def rate(self, t_gyr, h=0.2):
        """Event rate dF/dt, smoothed over a logarithmic window of half-width h."""
        t_gyr = np.asarray(t_gyr, dtype=float)
        return (self(t_gyr * (1 + h)) - self(t_gyr * (1 - h))) / (2 * h * t_gyr)

    def slope(self, t_gyr, h=0.2):
        """Local logarithmic slope p = dlnF/dlnt."""
        lo, hi = self(t_gyr * (1 - h)), self(t_gyr * (1 + h))
        return np.log(hi / lo) / np.log((1 + h) / (1 - h)) if lo > 0 else np.nan


OBS = ["e>0.90", "e>0.95", "e>0.99", "e>0.999", "q<100au", "q<30au", "q<10au", "disrupted"]


def cdfs(a_au, n, seed, t_max=T_EXPOSE, tag="", **kw):
    """The eight event-time distributions of one cached run, keyed by observable."""
    t_e, t_q, t_dis, cap = load_run(a_au, n, seed, t_max, tag, **kw)
    out = {}
    for k in range(E_THR.size):
        out[OBS[k]] = Cdf(t_e[:, k], cap)
    for k in range(Q_THR.size):
        out[OBS[E_THR.size + k]] = Cdf(t_q[:, k], cap)
    out["disrupted"] = Cdf(t_dis, cap)
    return out


def get_run(a_au):
    return [r for r in RUNS if r[0] == a_au][0]


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------
def stage_pod(rng):
    """Reproduce the earlier encounters-only calculation: disrupted fraction at
    10^4 au after 8 Gyr, 0.046 at fixed R0 and 0.184 for binaries found at R0 today
    (D = 1.22, R0 = 8.2, Rd = Rs = 2.6 kpc, sigma = 50 km/s, bmax = 3a)."""
    par = dict(D=619.0**2 / 229.0**2 / 6.0, R0=8.2, Rd=2.6, Rs=2.6)
    n, tau, a = 20000, 8.0, 1.0e4
    args = (RHO0, N_P, M_P, 50.0 * KMS, MB, 3.0, 5.0, E_THR, Q_THR, False, True)
    _, _, td = evolve(n, a * AU, T_EXPOSE, *args, 7000000, TIDE_STEP, ONES, T_EXPOSE)
    F = Cdf(td)
    x, _, _ = monte_carlo(np.full(200000, tau), rng, **par)
    xb, _, _ = monte_carlo(np.full(200000, tau), rng, mode="born", **par)
    print("\nEarlier calculation (encounters only, 10^4 au, 8 Gyr)")
    print(f"  exposure x: found at R0 today mean {x.mean():.2f} median {np.median(x):.2f}; "
          f"born at R0 mean {xb.mean():.2f}   [earlier: 2.0, 1.6; 1.45]")
    print(f"  disrupted, always at R0:        {F(tau):.3f}   [earlier 0.046-0.048]")
    print(f"  disrupted, born at R0:          {F(tau * xb).mean():.3f}   [earlier 0.128]")
    print(f"  disrupted, found at R0 today:   {F(tau * x).mean():.3f}   [earlier 0.184-0.185]")
    fac = density_histories(tau, n, rng, **par)
    _, _, td2 = evolve(n, a * AU, tau * 1e3, *args, 8000000, TIDE_STEP, fac, tau * 1e3)
    print(f"  same, integrated directly along each history: {np.mean(td2 <= tau * 1e3):.3f} "
          f"+- {np.sqrt(0.18 * 0.82 / n):.3f}")


def stage_sims():
    for run in RUNS:
        load_run(*run)
        print("  simulated a = %d au" % run[0], flush=True)


def stage_direct(rng, a_au=10000.0, n=30000, tau=10.0):
    """Test of the effective age: integrate with the tide and the encounter rate
    scaled along each migration history, and compare with F(tau_eff)."""
    F = cdfs(*get_run(a_au))
    name = "fp_%d_direct.npz" % int(a_au)
    if not os.path.exists(name):
        fac = density_histories(tau, n, rng)
        x = (fac[:, 1:] + fac[:, :-1]).sum(axis=1) / (2.0 * (fac.shape[1] - 1))
        t_e, t_q, t_dis = evolve(n, a_au * AU, tau * 1e3, RHO0, N_P, M_P, SIGMA, MB, BFAC, A_MAX,
                                 E_THR, Q_THR, True, True, 9000000, TIDE_STEP, fac, tau * 1e3)
        np.savez(name, t_e=t_e, t_q=t_q, t_dis=t_dis, x=x)
    d = np.load(name)
    x = d["x"]
    ev = [d["t_e"][:, k] for k in range(E_THR.size)] + \
         [d["t_q"][:, k] for k in range(Q_THR.size)] + [d["t_dis"]]
    print(f"\nDirect integration along migration histories, a = {a_au:.0f} au, tau = {tau:g} Gyr, "
          f"N = {x.size}")
    for name_, t in zip(OBS, ev):
        ok = t >= 0.0
        direct = np.mean(t[ok] <= tau * 1e3)
        err = np.sqrt(max(direct * (1 - direct), 1e-9) / ok.sum())
        print(f"  {name_:10s} direct {direct:.4f} +- {err:.4f}   F(tau_eff) "
              f"{F[name_](tau * x).mean():.4f}   no migration {F[name_](tau):.4f}")


def stage_sigma(rng, n=30000, tau=10.0):
    """Velocity dispersion that rises inward with scale length R_sigma = Rd / sig_exp.
    Direct integration: tide and encounter rate scaled along each migration history, and the
    perturber velocities scaled by fac**sig_exp.  Compared with the effective age computed with
    the scale length R_eff = 1/(1/Rd - 1/R_sigma), which is the n/sigma scaling of encounter
    heating applied to both perturbations."""
    print("\nVelocity-dispersion gradient: direct integration (fractions at %g Gyr)" % tau)
    for a_au in (5000.0, 10000.0):
        F = cdfs(*get_run(a_au))
        for sig_exp, seed in ((0.0, 9100000), (1.0 / 3.0, 9200000), (0.5, 9300000)):
            name = "fp_%d_sig%02d.npz" % (int(a_au), round(100 * sig_exp))
            if not os.path.exists(name):
                fac = density_histories(tau, n, rng)
                t_e, t_q, t_dis = evolve(n, a_au * AU, tau * 1e3, RHO0, N_P, M_P, SIGMA, MB, BFAC,
                                         A_MAX, E_THR, Q_THR, True, True, seed, TIDE_STEP, fac,
                                         tau * 1e3, sig_exp)
                np.savez(name, t_e=t_e, t_q=t_q, t_dis=t_dis)
            d = np.load(name)
            r_eff = RD / (1.0 - sig_exp)
            x_eff = monte_carlo(np.full(200000, tau), rng, Rd=r_eff)[0]
            out = []
            for ob, t in (("disrupted", d["t_dis"]), ("e>0.99", d["t_e"][:, 2])):
                ok = t >= 0.0
                direct = np.mean(t[ok] <= tau * 1e3)
                err = np.sqrt(direct * (1 - direct) / ok.sum())
                f0 = F[ob](tau)
                out.append(f"{ob}: static {f0:.4f}, direct {direct:.4f} +- {err:.4f} "
                           f"(boost {direct / f0:.2f}), F(tau_eff; R_eff) "
                           f"{F[ob](tau * x_eff).mean():.4f} "
                           f"(boost {F[ob](tau * x_eff).mean() / f0:.2f})")
            print(f"  a = {a_au:6.0f} au, R_sigma = "
                  + ("infinity" if sig_exp == 0 else "%.1f Rd" % (1 / sig_exp))
                  + f", R_eff = {r_eff:.2f} kpc | " + " | ".join(out))


def stage_conv():
    """Halve the tide step for the high-eccentricity thresholds."""
    print("\nTide step halved (fractions at 10 and 40 Gyr; fiducial | halved)")
    for a_au in (2000.0, 10000.0):
        F1 = cdfs(*get_run(a_au))
        F2 = cdfs(a_au, 20000, 6000000, 40000.0, tag="_half", tide_step=0.5 * TIDE_STEP)
        for ob in ("e>0.95", "e>0.99", "e>0.999", "q<10au", "disrupted"):
            print(f"  a = {a_au:6.0f} au {ob:10s} {F1[ob](10.):.4f} {F1[ob](40.):.4f} | "
                  f"{F2[ob](10.):.4f} {F2[ob](40.):.4f}")
    # independent sample at the fiducial step, to 10 Gyr only, to pin down the statistical error
    F3 = cdfs(10000.0, 100000, 6500000, 10000.0, tag="_check")
    n1, n2, n3 = get_run(10000.0)[1], 20000, 100000
    for ob in ("e>0.99", "disrupted"):
        f1, f2, f3 = F1[ob](10.), F2[ob](10.), F3[ob](10.)
        print(f"  a =  10000 au {ob:10s} at 10 Gyr: fiducial {f1:.4f} +- "
              f"{np.sqrt(f1 * (1 - f1) / n1):.4f}, halved step {f2:.4f} +- "
              f"{np.sqrt(f2 * (1 - f2) / n2):.4f}, independent sample of {n3} {f3:.4f} +- "
              f"{np.sqrt(f3 * (1 - f3) / n3):.4f}")


def exposures(rng, ages, n=200000, **kw):
    """Samples of x = tau_eff/tau for each age, for the two placements."""
    today = [monte_carlo(np.full(n, ta), rng, **kw)[0] for ta in ages]
    born = [monte_carlo(np.full(n, ta), rng, mode="born", **kw)[0] for ta in ages]
    return today, born


def stage_tables(rng):
    ages = np.array([2.0, 5.0, 8.0, 10.0, 12.0])
    xt, xb = exposures(rng, ages)
    print("\nDistribution of x = tau_eff/tau (Monte Carlo, reflecting boundary; D = %.2f)" % D)
    for ta, x, x2 in zip(ages, xt, xb):
        q = np.quantile(x, [0.16, 0.5, 0.84])
        mu, s = lognormal_params(ta)
        mub, sb = lognormal_params(ta, mode="born")
        lam2 = D * ta / RD**2
        print(f"  tau = {ta:4.1f}: found at R0 today mean {x.mean():.2f} median {q[1]:.2f} "
              f"[{q[0]:.2f},{q[2]:.2f}] P(x>2) {np.mean(x > 2):.3f} P(x>3) {np.mean(x > 3):.3f} "
              f"P(x>5) {np.mean(x > 5):.3f} <x^2> {np.mean(x**2):.1f} <x^3> {np.mean(x**3):.0f} "
              f"| lognormal median {np.exp(mu):.2f} mean {np.exp(mu + s*s/2):.2f} "
              f"<x^2> {np.exp(2*mu + 2*s*s):.1f} P(x>3) {norm.sf((np.log(3) - mu) / s):.3f} "
              f"| born at R0: MC mean {x2.mean():.2f} median {np.median(x2):.2f} "
              f"mean ln x {np.log(x2).mean():.3f} sd {np.log(x2).std():.3f}; model mu {mub:.3f} "
              f"s {sb:.3f} exact mean {(np.exp(lam2 / 2) - 1) / (lam2 / 2):.2f}")
    print("\nln(tau_eff/tau), found at R0 today: Monte Carlo | full | letter | young (mu, s)")
    simple = []
    for ta in (1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        lx = np.log(monte_carlo(np.full(300000, ta), rng)[0])
        row = " & ".join("%.3f & %.3f" % lognormal_params(ta, form=f)
                         for f in ("full", "letter", "young"))
        print(f"  {ta:.0f} & {lx.mean():.3f} & {lx.std():.3f} & {row} \\\\")
        my, sy = lognormal_params(ta, form="young")
        simple.append(f"  tau = {ta:4.1f}: Monte Carlo median {np.exp(np.median(lx)):.3f} mean "
                      f"{np.exp(lx).mean():.3f} | simple formula median {np.exp(my):.3f} mean "
                      f"{np.exp(my + sy * sy / 2):.3f} | Rbm = {R0 - D * ta / RS:.2f} kpc, "
                      f"2 sqrt(D tau) = {2 * np.sqrt(D * ta):.2f} kpc")
    print("\nEquation (4) of the paper (form 'young') against the Monte Carlo")
    print("\n".join(simple))
    tau_u = rng.uniform(0.0, TAU_MAX, 1000000)
    xu = monte_carlo(tau_u, rng)[0]
    te = xu * tau_u
    print(f"\nAges uniform in [0, {TAU_MAX:g}] Gyr: mean tau {tau_u.mean():.2f}, mean tau_eff "
          f"{te.mean():.2f} Gyr; P(tau_eff > tau) {np.mean(xu > 1):.3f}; "
          f"P(tau_eff > 10 Gyr) {np.mean(te > 10):.3f}; P(tau_eff > 20 Gyr) {np.mean(te > 20):.3f}")
    xs = monte_carlo(np.full(400000, 4.6), rng)[0]
    q = np.quantile(xs, [0.16, 0.5, 0.84])
    print(f"Age 4.6 Gyr (the Sun, birth radius unknown): tau_eff median {4.6 * q[1]:.1f} "
          f"[{4.6 * q[0]:.1f},{4.6 * q[2]:.1f}] Gyr")
    lines = ["# a[au] observable tau[Gyr] slope_p F_static F_born F_today boost_born "
             "boost_today rate_boost"]
    for run in RUNS:
        a_au = run[0]
        F = cdfs(*run)
        for ob in OBS:
            for ta, x, x2 in zip(ages, xt, xb):
                f0 = F[ob](ta)
                fb, ft = F[ob](ta * x2).mean(), F[ob](ta * x).mean()
                r0 = F[ob].rate(ta)
                rt = F[ob].rate(ta * x).mean()
                lines.append("%6d %-10s %4.1f %5.2f %8.5f %8.5f %8.5f %6.2f %6.2f %6.2f" % (
                    a_au, ob, ta, F[ob].slope(ta), f0, fb, ft,
                    fb / f0 if f0 > 0 else np.nan, ft / f0 if f0 > 0 else np.nan,
                    rt / r0 if r0 > 0 else np.nan))
    with open("boost_table.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nAges uniform in [0, {TAU_MAX:g}] Gyr: P(tau_eff > 13.8 Gyr) {np.mean(te > 13.8):.3f}; "
          f"median tau_eff {np.median(te):.2f} Gyr")
    print("\nDoes it matter whether x comes from the Monte Carlo or from the simple lognormal "
          "formula?  Fractions: no migration | Monte Carlo | simple formula")
    for ta, x in ((5.0, xt[1]), (10.0, xt[3])):
        my, sy = lognormal_params(ta, form="young")
        xl = np.exp(my + sy * rng.standard_normal(400000))
        for a_au in (2000.0, 5000.0, 10000.0, 20000.0):
            F = cdfs(*get_run(a_au))
            print(f"  tau = {ta:4.1f} a = {a_au:6.0f} au: " + "; ".join(
                f"{ob} {F[ob](ta):.4f} | {F[ob](ta * x).mean():.4f} | {F[ob](ta * xl).mean():.4f}"
                for ob in ("disrupted", "e>0.99")))
    for rs in (2.85, 3.0):
        xr = monte_carlo(np.full(200000, 10.0), rng, Rs=rs)[0]
        F = cdfs(*get_run(5000.0))["disrupted"]
        print(f"  Rs = {rs:.2f} kpc: tau = 10 Gyr mean x {xr.mean():.3f} median {np.median(xr):.3f} "
              f"P(x>3) {np.mean(xr > 3):.3f}; disrupted at 5000 au {F(10.0 * xr).mean():.4f} "
              f"(x{F(10.0 * xr).mean() / F(10.0):.2f})")


def stage_sens(rng):
    """Sensitivity of the exposure, and of the disrupted fraction at 10^4 au, to the inputs."""
    F = cdfs(*get_run(10000.0))["disrupted"]
    F5 = cdfs(*get_run(5000.0))["disrupted"]
    variants = [
        ("fiducial (D=1.30, Rd=2.5, Rs=3)", 10.0, {}),
        ("histories reaching R<0 discarded", 10.0, dict(boundary="discard")),
        ("D=1.15 (Frankel+2020)", 10.0, dict(D=1.15)),
        ("D=1.6 (Frankel+2018)", 10.0, dict(D=1.6)),
        ("D=1.0", 10.0, dict(D=1.0)),
        ("Rs=2.6", 10.0, dict(Rs=2.6)),
        ("Rs=2.0 (compact early disc)", 10.0, dict(Rs=2.0)),
        ("Rd=2.6", 10.0, dict(Rd=2.6)),
        ("Rd=3.75 (dispersion scale length 3 Rd)", 10.0, dict(Rd=3.75)),
        ("Rd=5.0 (dispersion scale length 2 Rd)", 10.0, dict(Rd=5.0)),
        ("no R_b factor in birth profile", 10.0, dict(jac=False)),
        ("Rs=Rd=2.6, no R_b factor, R_b>2.5", 10.0,
         dict(Rs=2.6, Rd=2.6, jac=False, rb_min=2.5)),
        ("fiducial, tau=12 Gyr", 12.0, {}),
        ("tau=12 Gyr, D doubled before 10 Gyr ago", 12.0, dict(d_early=2.0, t_switch=10.0)),
        ("tau=12 Gyr, same and Rs=2.0", 12.0, dict(d_early=2.0, t_switch=10.0, Rs=2.0)),
        ("tau=12 Gyr, D quadrupled before 10 Gyr ago", 12.0, dict(d_early=4.0, t_switch=10.0)),
    ]
    print("\nSensitivity (found at R0 today)")
    print("  %-48s %5s %5s %5s %6s %6s | disrupted 10^4 au: static, migr, boost | 5000 au"
          % ("variant", "tau", "mean", "med", "P(x>3)", "<R_b>"))
    for label, tau, kw in variants:
        x, _, lost, rb = monte_carlo(np.full(200000, tau), rng, return_rb=True, **kw)
        f0, f1 = F(tau), F(tau * x).mean()
        g0, g1 = F5(tau), F5(tau * x).mean()
        print(f"  {label:48s} {tau:5.1f} {x.mean():5.2f} {np.median(x):5.2f} {np.mean(x > 3):6.3f} "
              f"{rb.mean():6.2f} | {f0:.3f} {f1:.3f} {f1 / f0:5.2f} | {g0:.4f} {g1:.4f} "
              f"{g1 / g0:5.2f}" + (f"  (discarded {100 * lost:.1f}%)" if lost > 0 else ""))


def stage_center(rng, n=200000, nstep=400, chunk=40000):
    """Migration histories that reach the Galactic center, and how much of the result rests on
    them and on the inner Galaxy.  The unreflected walk is kept, so that a history reaches
    R_g = 0 if that walk goes negative (as in _paths, where the guiding radius is its modulus)."""
    F5 = cdfs(*get_run(5000.0))["disrupted"]
    u = np.linspace(0.0, 1.0, nstep + 1)

    def tmean(f):                       # time average over the history (trapezium rule)
        return (f[:, 1:] + f[:, :-1]).sum(axis=1) / (2 * nstep)

    print("\nHistories that reach the Galactic center (found at R0 today, %d histories per age)" % n)
    print("  tau | reach R_g=0: fraction, their mean x, their share of <x> | mean x: all, without "
          "them | ever inside 3 kpc: fraction, share of <x> | mean x with the density held "
          "constant inside 1 kpc, inside 3 kpc")
    for tau in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        x, cross, in3, xc1, xc3 = [], [], [], [], []
        for _ in range(n // chunk):
            t = np.full(chunk, tau)
            s, vtot = _variance_clock(t, u, D, 1.0, 1e9)
            z = _draw_start(vtot, rng, "today", "reflect", R0, RS, True, 0.0)
            w = np.zeros((chunk, nstep + 1))
            w[:, 1:] = np.cumsum(rng.standard_normal((chunk, nstep))
                                 * np.sqrt(np.diff(s, axis=1)), axis=1)
            raw = z[:, None] + (R0 - z[:, None]) * s + np.sqrt(vtot)[:, None] * (w - s * w[:, -1:])
            r = np.abs(raw)
            x.append(tmean(np.exp(-(r - R0) / RD)))
            cross.append(raw.min(axis=1) < 0.0)
            in3.append(r.min(axis=1) < 3.0)
            xc1.append(tmean(np.exp(-(np.maximum(r, 1.0) - R0) / RD)))
            xc3.append(tmean(np.exp(-(np.maximum(r, 3.0) - R0) / RD)))
        x, cross, in3, xc1, xc3 = (np.concatenate(v) for v in (x, cross, in3, xc1, xc3))
        xin = x[cross].mean() if cross.any() else np.nan
        print(f"  {tau:4.0f} | {cross.mean():.4f}, {xin:4.1f}, {x[cross].sum() / x.sum():.3f} | "
              f"{x.mean():.3f}, {x[~cross].mean():.3f} | {in3.mean():.3f}, "
              f"{x[in3].sum() / x.sum():.3f} | {xc1.mean():.3f}, {xc3.mean():.3f}")
        if tau == 10.0:
            f0 = F5(tau)
            print(f"       disrupted at 5000 au: all x{F5(tau * x).mean() / f0:.2f}; without those "
                  f"that reach R_g=0 x{F5(tau * x[~cross]).mean() / f0:.2f}; density constant "
                  f"inside 1 kpc x{F5(tau * xc1).mean() / f0:.2f}, inside 3 kpc "
                  f"x{F5(tau * xc3).mean() / f0:.2f}; median x: all {np.median(x):.2f}, constant "
                  f"inside 3 kpc {np.median(xc3):.2f}")


# ----------------------------------------------------------------------
# Epicyclic blurring, and the effective age of the binaries that survive
# ----------------------------------------------------------------------
VC = 235.0      # circular speed [km/s]; the rotation curve is taken to be flat
K_AD = 80.0     # asymmetric drift near the Sun: v_a = sigma_R^2 / K_AD [km/s]


def _wstats(x, w):
    """Weighted mean, median and fraction above 3 of the samples x with weights w."""
    w = w / w.sum()
    o = np.argsort(x)
    med = x[o][np.searchsorted(np.cumsum(w[o]), 0.5)]
    return np.sum(w * x), med, np.sum(w * (x > 3.0))


def stage_blur(rng, n=40000, nnode=25):
    """Binaries found at Galactocentric radius R0 today, rather than with guiding radius R0.

    A star on an epicycle of amplitude X about guiding radius R_g' sees, averaged over the
    epicycle, the density at R_g' times I_0(X/Rd).  Stars at R0 with radial velocity dispersion
    sigma_R lag the circular speed by v_a = sigma_R^2 / K_AD on average, so delta = R0 - R_g' is
    taken to be Gaussian with mean R0 v_a / VC and standard deviation sigma_R / kappa (which is
    R0 sigma_phi / VC with sigma_phi = sigma_R / sqrt(2)); X^2 = delta^2 + (v_R/kappa)^2.  Then
        tau_eff/tau = I_0(X/Rd) exp(delta/Rd) x_mig(R_g'),
    where x_mig is the migration factor of a random walk that ends at R_g'.  X is held fixed
    along the history.  The integral over delta is done on nnode equally spaced nodes."""
    from scipy.special import i0
    kappa = np.sqrt(2.0) * VC / R0                           # [km/s/kpc]
    z = np.linspace(-3.5, 3.5, nnode)
    wz = np.exp(-0.5 * z * z)
    print("\nEpicyclic blurring: binaries found at radius R0 today (v_a = sigma_R^2 / %g km/s, "
          "kappa = %.1f km/s/kpc)" % (K_AD, kappa))
    for tau, sig_r in ((5.0, 20.0), (5.0, 25.0), (5.0, 30.0), (10.0, 30.0), (10.0, 35.0),
                       (10.0, 40.0)):
        sx = sig_r / kappa
        d_mean = R0 * sig_r**2 / K_AD / VC
        xs, xo, ws = [], [], []
        for zk, wk in zip(z, wz):
            delta = d_mean + sx * zk
            xm = monte_carlo(np.full(n, tau), rng, R0=R0 - delta)[0]
            X = np.sqrt(delta**2 + (sx * rng.standard_normal(n))**2)
            xo.append(np.exp(delta / RD) * xm)               # guiding-radius offset only
            xs.append(i0(X / RD) * xo[-1])
            ws.append(np.full(n, wk))
        xs, xo, ws = np.concatenate(xs), np.concatenate(xo), np.concatenate(ws)
        x0 = monte_carlo(np.full(200000, tau), rng)[0]
        m0, md0, p0 = x0.mean(), np.median(x0), np.mean(x0 > 3)
        m1, md1, p1 = _wstats(xo, ws)
        m2, md2, p2 = _wstats(xs, ws)
        line = (f"  tau = {tau:4.1f} Gyr, sigma_R = {sig_r:2.0f} km/s (<delta> = {d_mean:.2f} kpc, "
                f"sd {sx:.2f} kpc): guiding radius R0, mean x {m0:.2f} median {md0:.2f} "
                f"P(x>3) {p0:.3f} | offset only, {m1:.2f} {md1:.2f} {p1:.3f} | offset and I_0, "
                f"{m2:.2f} {md2:.2f} {p2:.3f} (mean x{m2 / m0:.2f}, median x{md2 / md0:.2f})")
        if tau == 10.0:
            wn = ws / ws.sum()
            out = []
            for a_au, ob in ((2000.0, "q<10au"), (5000.0, "disrupted"), (10000.0, "disrupted")):
                F = cdfs(*get_run(a_au))[ob]
                out.append(f"{ob} at {a_au:.0f} au x{F(tau * x0).mean() / F(tau):.2f} -> "
                           f"x{np.sum(wn * F(tau * xs)) / F(tau):.2f}")
            line += "\n      boosts: " + "; ".join(out)
        print(line, flush=True)


def stage_survivors(rng, tau=10.0):
    """Effective age of the binaries that have not been disrupted by age tau.  A binary with a
    large tau_eff is more likely to have been disrupted, so the survivors have smaller tau_eff
    than the population from which they came."""
    x = monte_carlo(np.full(400000, tau), rng)[0]
    print(f"\nSurvivor bias at tau = {tau:g} Gyr (found at R0 today): all binaries mean x "
          f"{x.mean():.2f} median {np.median(x):.2f}")
    for a_au in (2000.0, 5000.0, 10000.0, 20000.0):
        surv = 1.0 - cdfs(*get_run(a_au))["disrupted"](tau * x)
        m, md, p = _wstats(x, surv)
        print(f"  a = {a_au:6.0f} au: surviving fraction {surv.mean():.3f}; survivors mean x "
              f"{m:.2f} median {md:.2f} P(x>3) {p:.3f}")


# ----------------------------------------------------------------------
# Kaib & Raymond (2014) collision model, their equations (23)-(28)
# ----------------------------------------------------------------------
KR_M, KR_R, KR_N, KR_T, KR_V = 0.4, 0.4 * RSUN, 0.1, 1.0e4, 40.0 * KMS


def kr14(a, fac=None, ionize=False):
    """Collision probability of an equal-mass binary of semimajor axis a [pc]
    after KR_T.  fac: density factors along migration histories, shape
    (n, nstep+1), or None for fixed density.  Returns the mean over histories,
    the 16th and 84th percentiles, and the mean hazard today."""
    a = np.atleast_1d(a)
    if fac is None:
        fac = np.ones((1, 2))
    k = fac.shape[1] - 1
    dt = KR_T / k
    fm = 0.5 * (fac[:, 1:] + fac[:, :-1])
    h_empty = KR_N * np.sqrt(108.0 * np.pi**2 * G * KR_M * KR_R / 5.0)        # times a, fac
    mean, lo, hi, now = [], [], [], []
    for aa in a:
        h_full = (2.0 / np.pi) * np.sqrt(2.0 * G * KR_M * KR_R**2 / aa**5)
        haz = np.minimum(h_empty * aa * fm, h_full)
        surv_end = 1.0
        if ionize:
            t_ion = 0.00233 * KR_V / (G * KR_M * KR_N * aa) / np.log(2.0)
            expo = np.cumsum(fm, axis=1) * dt - 0.5 * fm * dt     # exposure at step midpoints
            haz = haz * np.exp(-expo / t_ion)
            surv_end = np.exp(-fm.sum(axis=1) * dt / t_ion)
        p = haz.sum(axis=1) * dt
        mean.append(p.mean())
        lo.append(np.quantile(p, 0.16))
        hi.append(np.quantile(p, 0.84))
        now.append(np.mean(surv_end * np.minimum(h_empty * aa * fac[:, -1], h_full)))
    return np.array(mean), np.array(lo), np.array(hi), np.array(now)


def stage_kr14(rng):
    a_crit = (10.0 * KR_R / (27.0 * np.pi**4 * KR_N**2)) ** (1.0 / 7.0)
    p_peak = kr14(a_crit)[0][0]
    print(f"\nKaib & Raymond (2014) Figure 8: a_crit = {a_crit / AU:.0f} au [12,740], "
          f"peak probability {p_peak:.2e} [3.6e-3]")
    a = np.geomspace(1000.0, 30000.0, 200) * AU
    fac = density_histories(KR_T / 1e3, 40000, rng)
    w = np.gradient(np.log(a))
    for ion in (False, True):
        p0, _, _, r0 = kr14(a, ionize=ion)
        p1, lo, hi, r1 = kr14(a, fac, ionize=ion)
        i0, i1 = np.argmax(p0), np.argmax(p1)
        print(f"  ionization {'on ' if ion else 'off'}: peak {p0[i0]:.2e} at {a[i0]/AU:.0f} au -> "
              f"{p1[i1]:.2e} at {a[i1]/AU:.0f} au; boost at 2000, 5000, 10^4, 2x10^4 au: "
              + ", ".join("%.2f" % np.interp(x * AU, a, p1 / p0) for x in (2e3, 5e3, 1e4, 2e4))
              + f"; log-uniform total {np.sum(p0*w)/np.sum(w):.2e} -> {np.sum(p1*w)/np.sum(w):.2e} "
              f"(x{np.sum(p1*w)/np.sum(p0*w):.2f}); rate today x{np.sum(r1*w)/np.sum(r0*w):.2f}"
              "; rate today at 2000, 5000, 10^4, 2x10^4 au: "
              + ", ".join("%.2f" % np.interp(x * AU, a, r1 / r0) for x in (2e3, 5e3, 1e4, 2e4)))
    return a, fac


if __name__ == "__main__":
    stages = sys.argv[1:] or ["all"]
    run_all = "all" in stages

    def rng(k):
        # one stream per stage, so that a stage gives the same numbers whichever others are run
        return np.random.default_rng([20261204, k])

    if run_all or "pod" in stages:
        stage_pod(rng(1))
    if run_all or "sims" in stages:
        stage_sims()
    if run_all or "direct" in stages:
        stage_direct(rng(2))
    if run_all or "conv" in stages:
        stage_conv()
    if run_all or "tables" in stages:
        stage_tables(rng(3))
    if run_all or "sens" in stages:
        stage_sens(rng(4))
    if run_all or "kr14" in stages:
        stage_kr14(rng(5))
    if run_all or "sigma" in stages:
        stage_sigma(rng(6))
    if run_all or "occupancy" in stages:
        stage_occupancy(rng(8))
    if run_all or "blur" in stages:
        stage_blur(rng(10))
    if run_all or "survivors" in stages:
        stage_survivors(rng(11))
    if run_all or "center" in stages:
        stage_center(rng(12))
    if run_all or "figs" in stages:
        import figures
        figures.make_all(rng(7))
    if run_all or "explore" in stages:
        import figures
        figures.set_style()
        figures.fig_explore(rng(9))
        figures.fig_kr14_check()
