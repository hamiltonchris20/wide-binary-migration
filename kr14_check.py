"""
Numerical check of the analytic collision probability of Kaib & Raymond (2014,
ApJ 782, 60; their equations 24 and 25, and 27 and 28 with ionization).

Set-up, as in their analytic model: equal-mass binaries (0.4 + 0.4 Msun, stellar
radius 0.4 Rsun) in a uniform field of 0.4 Msun stars with number density
0.1 pc^-3, for 10 Gyr.  Passing stars only (no Galactic tide), each treated in
the impulse approximation.  Between encounters the binary follows its Kepler
orbit and we track the orbital phase, so a pericenter passage is registered only
if the binary really gets there before the next encounter.

Two outcomes are recorded for every binary:
  A  ("barrier")     the binary is removed at its first pericenter passage with
                     q < 5 R*; it counts as a collision if q < 2 R* at that passage.
  B  ("no barrier")  the binary is followed until its first pericenter passage
                     with q < 2 R*.
Kaib & Raymond assume that 2/5 of the binaries that pass within 5 R* collide.

Usage:  python kr14_check.py [quick|extra|wide]
"""
import sys
import time
import numpy as np
from numba import njit, prange
from tau_eff_mc import G, AU, KMS, _iso, _perp, _kick, kr14, KR_M, KR_R, KR_N, KR_T, KR_V

A_MAX = 2.0e5 * AU


@njit(cache=True)
def _kepler(M, e):
    """Eccentric anomaly in (-pi, pi] for mean anomaly M in [0, 2 pi)."""
    sgn = 1.0
    if M > np.pi:
        M = 2.0 * np.pi - M
        sgn = -1.0
    if M <= 0.0:
        return 0.0
    E = min(M / (1.0 - e), (6.0 * M) ** (1.0 / 3.0), np.pi)
    for _ in range(80):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E -= dE
        if E < 0.0:
            E = 0.0
        elif E > np.pi:
            E = np.pi
        if abs(dE) < 1e-13 * E:
            break
    return sgn * E


@njit(parallel=True, cache=True)
def run(n, a0, t_max, n_p, m_p, sigma, mb, bfac, a_max, q_lc, q_col, seed):
    """Returns per binary: time of the first pericenter passage inside q_lc, whether that
    passage was inside q_col, time of the first passage inside q_col, time of disruption,
    and the semimajor axis at the first passage inside q_lc (inf / 0 if never)."""
    t_a = np.full(n, np.inf)
    col_a = np.zeros(n, np.bool_)
    t_b = np.full(n, np.inf)
    t_dis = np.full(n, np.inf)
    a_a = np.zeros(n)
    vbar = np.sqrt(8.0 / np.pi) * sigma
    gm = G * mb
    for i in prange(n):
        np.random.seed(seed + i)
        while True:
            e = np.sqrt(np.random.random())
            if a0 * (1.0 - e) > q_lc:
                break
        jhx, jhy, jhz = _iso()
        px, py, pz = _perp(jhx, jhy, jhz)
        qx, qy, qz = jhy * pz - jhz * py, jhz * px - jhx * pz, jhx * py - jhy * px
        ph = 2.0 * np.pi * np.random.random()
        ehx = np.cos(ph) * px + np.sin(ph) * qx
        ehy = np.cos(ph) * py + np.sin(ph) * qy
        ehz = np.cos(ph) * pz + np.sin(ph) * qz
        qx, qy, qz = jhy * ehz - jhz * ehy, jhz * ehx - jhx * ehz, jhx * ehy - jhy * ehx
        j2 = 1.0 - e * e                       # (angular momentum)^2 / (G M a)
        a = a0
        t = 0.0
        M = 2.0 * np.pi * np.random.random()
        lost = False
        while True:
            nb = np.sqrt(gm / (a * a * a))
            dt = -np.log(np.random.random()) / (n_p * np.pi * (bfac * a) ** 2 * vbar)
            last = False
            if t + dt >= t_max:
                dt = t_max - t
                last = True
            Mn = M + nb * dt
            if Mn >= 2.0 * np.pi:              # the binary passes pericenter on this orbit
                q = a * j2 / (1.0 + e)
                if q < q_lc:
                    t_peri = t + (2.0 * np.pi - M) / nb
                    if not lost:
                        lost = True
                        t_a[i] = t_peri
                        a_a[i] = a
                        col_a[i] = q < q_col
                    if q < q_col:
                        t_b[i] = t_peri
                        break
            if last:
                break
            t += dt
            M = Mn % (2.0 * np.pi)
            E = _kepler(M, e)
            cE, sE = np.cos(E), np.sin(E)
            b1 = np.sqrt(j2)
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
            en = 0.5 * (vx * vx + vy * vy + vz * vz) - gm / rr
            if en >= 0.0:
                t_dis[i] = t
                break
            a = -0.5 * gm / en
            if a > a_max:
                t_dis[i] = t
                break
            hx, hy, hz = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
            h2 = hx * hx + hy * hy + hz * hz
            j2 = h2 / (gm * a)
            ex = (vy * hz - vz * hy) / gm - rx / rr
            ey = (vz * hx - vx * hz) / gm - ry / rr
            ez = (vx * hy - vy * hx) / gm - rz / rr
            e = np.sqrt(ex * ex + ey * ey + ez * ez)
            if e >= 1.0:
                e = 1.0 - 0.5 * j2
            if e < 1e-12:
                e = 1e-12
                ehx, ehy, ehz = rx / rr, ry / rr, rz / rr
            else:
                ehx, ehy, ehz = ex / e, ey / e, ez / e
            h = np.sqrt(h2)
            jhx, jhy, jhz = hx / h, hy / h, hz / h
            qx, qy, qz = jhy * ehz - jhz * ehy, jhz * ehx - jhx * ehz, jhx * ehy - jhy * ehx
            rv = rx * vx + ry * vy + rz * vz
            sE = rv / (e * np.sqrt(gm * a))
            cE = (1.0 - rr / a) / e
            E = np.arctan2(sE, cE)
            M = E - rv / np.sqrt(gm * a)
            if M < 0.0:
                M += 2.0 * np.pi
    return t_a, col_a, t_b, t_dis, a_a


def formulas(a):
    """Kaib & Raymond's equations 24/25 and, with ionization, 27/28, at semimajor axis a [pc]."""
    return kr14(np.array([a]))[0][0], kr14(np.array([a]), ionize=True)[0][0]


def one(a_au, n, seed, bfac=5.0, sigma=KR_V, label="", n_fac=1.0):
    a = a_au * AU
    t0 = time.time()
    t_a, col_a, t_b, t_dis, a_a = run(n, a, KR_T, n_fac * KR_N, KR_M, sigma, 2.0 * KR_M, bfac, A_MAX,
                                      5.0 * KR_R, 2.0 * KR_R, seed)
    n_in = np.isfinite(t_a).sum()
    n_a = col_a.sum()
    n_b = np.isfinite(t_b).sum()
    n_dis = (np.isfinite(t_dis) & ~np.isfinite(t_a)).sum()
    p_kr, p_ion = formulas(a)
    late = (np.isfinite(t_a) & (t_a > 0.5 * KR_T)).sum()
    amed = np.median(a_a[np.isfinite(t_a)]) / a if n_in else np.nan
    print(f"{a_au:7.0f} {n:8d} | within 5R* {n_in / n:.3e} +- {np.sqrt(n_in) / n:.1e} | "
          f"collide: barrier {n_a / n:.3e} +- {np.sqrt(n_a) / n:.1e} "
          f"(= {n_a / max(n_in, 1):.2f} of those within 5R*), "
          f"no barrier {n_b / n:.3e} +- {np.sqrt(n_b) / n:.1e} | "
          f"K&R eq 24/25 {p_kr:.3e}, with ionization {p_ion:.3e} | "
          f"ratio no-barrier/K&R {n_b / n / p_kr:.2f}, /ionized {n_b / n / p_ion:.2f}; "
          f"barrier/K&R {n_a / n / p_kr:.2f} | disrupted {n_dis / n:.3f} | "
          f"second-half share of 5R* passages {late / max(n_in, 1):.2f} | "
          f"median a at passage / a0 {amed:.2f} | {time.time() - t0:.0f} s {label}",
          flush=True)


if __name__ == "__main__":
    a_crit = (10.0 * KR_R / (27.0 * np.pi**4 * KR_N**2)) ** (1.0 / 7.0) / AU
    print(f"Kaib & Raymond a_crit = {a_crit:.0f} au;  m* = {KR_M} Msun, R* = {KR_R / 2.2546e-8:.1f} "
          f"Rsun, n* = {KR_N} pc^-3, T = {KR_T / 1e3:.0f} Gyr, sigma = {KR_V / KMS:.0f} km/s")
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        one(4000.0, 20000, 100)
        one(12740.0, 4000, 200)
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "extra":
        # convergence in the maximum impact parameter, and the dependence on density
        # (the formula columns are always for n* = 0.1 pc^-3)
        one(2000.0, 1000000, 17000000, bfac=10.0, label="(impact parameters to 10a)")
        one(4000.0, 600000, 19000000, n_fac=2.0, label="(density doubled)")
        one(20000.0, 150000, 21000000, n_fac=2.0, label="(density doubled)")
        one(4000.0, 600000, 23000000, bfac=20.0, label="(impact parameters to 20a)")
        sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == "wide":
        # the wider separations again with impact parameters to 10a
        one(8000.0, 300000, 25000000, bfac=10.0, label="(impact parameters to 10a)")
        one(a_crit, 200000, 27000000, bfac=10.0, label="(impact parameters to 10a)")
        one(20000.0, 100000, 29000000, bfac=10.0, label="(impact parameters to 10a)")
        one(30000.0, 80000, 31000000, bfac=10.0, label="(impact parameters to 10a)")
        sys.exit()
    one(2000.0, 1000000, 1000000)
    one(4000.0, 600000, 3000000)
    one(8000.0, 400000, 5000000)
    one(a_crit, 300000, 7000000)
    one(20000.0, 300000, 9000000)
    one(30000.0, 200000, 11000000)
    one(4000.0, 600000, 13000000, bfac=10.0, label="(impact parameters to 10a)")
    one(4000.0, 600000, 15000000, sigma=0.5 * KR_V, label="(sigma = 20 km/s)")
