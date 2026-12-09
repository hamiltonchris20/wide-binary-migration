"""
Figures for "Radial migration and the effective age of wide binaries".
Run through  python tau_eff_mc.py figs
(or  python figures.py teff|boost|kr14|check).  Reads the cached simulations fp_<a>.npz.

Every figure is drawn at its printed size (column 3.375 in, page 7.0 in)
with 9 pt text, and is included unscaled.
"""
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import smplotlib  # noqa: F401  (sets the SuperMongo-style fonts)
from scipy.stats import norm
import tau_eff_mc as m

FS = 9.0
COL = 3.375
PAGE = 7.0
BLUE, ORANGE, GREEN, MAGENTA = "#0072B2", "#FF7F00", "#00B050", "#E600E6"


def set_style():
    mpl.rcParams.update({
        "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": 0.7, "lines.linewidth": 1.2,
        "xtick.major.size": 4.0, "ytick.major.size": 4.0,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.pad": 4.0, "ytick.major.pad": 3.0,
        "axes.labelpad": 3.0, "legend.handlelength": 1.8,
        "savefig.dpi": 300, "savefig.bbox": None,
    })


def margins(fig, left, right, bottom, top, **kw):
    """subplots_adjust with the margins given in inches."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, right=1.0 - right / w, bottom=bottom / h, top=1.0 - top / h,
                        **kw)


def fig_teff(rng, ages=(1.0, 4.0, 10.0), n=400000):
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    edges = np.linspace(np.log(0.05), np.log(60.0), 141)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fine = np.linspace(edges[0], edges[-1], 800)
    label_xy = {1.0: (0.78, 1.22, "right"), 4.0: (2.3, 0.62, "left"), 10.0: (5.2, 0.30, "left")}
    print("\nFigure 1: Monte Carlo against equation (4) of the paper")
    for tau, col in zip(ages, (BLUE, ORANGE, GREEN)):
        x, _, _ = m.monte_carlo(np.full(n, tau), rng)
        lx = np.log(x)
        hist, _ = np.histogram(lx, bins=edges, density=True)
        ax.fill_between(np.exp(mid), hist, step="mid", color=col, alpha=0.30, lw=0)
        ax.step(np.exp(mid), hist, where="mid", color=col, lw=0.7)
        mu, s = m.lognormal_params(tau, form="young")
        ax.plot(np.exp(fine), norm.pdf(fine, mu, s), color=col, lw=1.4)
        lx_, ly_, ha_ = label_xy[tau]
        ax.text(lx_, ly_, r"$\tau$ = %d Gyr" % tau, color="k", fontsize=FS, ha=ha_)
        q = np.quantile(x, [0.16, 0.5, 0.84])
        mu0, s0 = m.lognormal_params(tau)
        print(f"  tau={tau:4.1f} Gyr: MC mean ln x={lx.mean():.3f} std={lx.std():.3f} "
              f"mean x={x.mean():.2f} median={q[1]:.2f} [{q[0]:.2f},{q[2]:.2f}] "
              f"P(x>2)={np.mean(x > 2):.3f} P(x>3)={np.mean(x > 3):.3f} | equation (4) mu={mu:.3f} "
              f"s={s:.3f} median={np.exp(mu):.2f} [{np.exp(mu - s):.2f},{np.exp(mu + s):.2f}] "
              f"mean={np.exp(mu + s * s / 2):.2f} P(x>3)={norm.sf((np.log(3) - mu) / s):.3f} "
              f"| second-order formula mu={mu0:.3f} s={s0:.3f}")
    ax.axvline(1.0, color="0.45", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 20.0)
    ax.set_ylim(0.0, 1.95)
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel(r"$\tau_{\rm eff}/\tau$")
    ax.set_ylabel("probability density")
    handles = [mpl.patches.Patch(facecolor="0.75", edgecolor="0.4", lw=0.7, label="Monte Carlo"),
               mpl.lines.Line2D([], [], color="0.25", lw=1.4, label="lognormal model")]
    ax.legend(handles=handles, loc="upper right", fontsize=FS, borderaxespad=0.3)
    margins(fig, 0.38, 0.07, 0.33, 0.025)
    fig.savefig("fig_teff.pdf")
    plt.close(fig)


def fig_kr14(rng):
    """Since 8 Dec 2026 the paper's Figure 3 includes ionization (Kaib & Raymond's equations 27
    and 28).  fig_kr14_noion.pdf, their Figure 8 without ionization, is the earlier version.
    Both are drawn from the same migration histories."""
    a = np.geomspace(1000.0, 30000.0, 240) * m.AU
    fac = m.density_histories(m.KR_T / 1e3, 40000, rng)
    for ionize, fname in ((True, "fig_kr14.pdf"), (False, "fig_kr14_noion.pdf")):
        p0 = m.kr14(a, ionize=ionize)[0]
        p1, lo, hi, _ = m.kr14(a, fac, ionize=ionize)
        fig, ax = plt.subplots(figsize=(COL, 1.8))
        au3 = a / m.AU / 1e3
        ax.fill_between(au3, 1e3 * lo, 1e3 * hi, color=BLUE, alpha=0.22, lw=0)
        # the dashed line is drawn over the solid one (8 Dec 2026)
        ax.plot(au3, 1e3 * p0, color="k", lw=1.2, ls="--", label="no migration", zorder=4)
        ax.plot(au3, 1e3 * p1, color=BLUE, lw=1.5, label="migration", zorder=3)
        # no padding: the axes end where the curves end (5 Dec 2026)
        ax.set_xlim(au3[0], au3[-1])
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ymax = 1e3 * hi.max()
        ax.set_yticks(np.arange(0.0, ymax + 1e-9, 2.0 if ymax > 5.0 else 1.0))
        ax.set_ylim(0.0, ymax)
        ax.set_xlabel(r"initial semimajor axis $a$ [$10^3$ au]")
        ax.set_ylabel(r"collision probability [$10^{-3}$]")
        ax.legend(loc="upper right", fontsize=FS, borderaxespad=0.3)
        margins(fig, 0.30, 0.08, 0.32, 0.025)
        fig.savefig(fname)
        plt.close(fig)
        i0, i1 = np.argmax(p0), np.argmax(p1)
        print(f"\nFigure kr14 ({fname}, ionization {'on' if ionize else 'off'}): peak "
              f"{p0[i0]:.2e} at {a[i0] / m.AU:.0f} au -> {p1[i1]:.2e} at {a[i1] / m.AU:.0f} au; "
              "boost at 1000, 2000, 5000, 10^4, 2x10^4, 3x10^4 au: "
              + ", ".join("%.2f" % np.interp(x * m.AU, a, p1 / p0)
                          for x in (1e3, 2e3, 5e3, 1e4, 2e4, 3e4))
              + f"; band at 5000 au {np.interp(5e3 * m.AU, a, lo):.2e}-"
              f"{np.interp(5e3 * m.AU, a, hi):.2e}, max of upper band {hi.max():.2e}")


def make_all(rng):
    set_style()
    fig_teff(rng)
    fig_kr14(rng)
    fig_boost(rng)


def fig_boost(rng, n=200000):
    """(a) fraction surviving 10 Gyr against semimajor axis; (b) fraction whose pericenter has
    come within 10 au against age; (c) ratio of the fractions with and without migration at
    10 Gyr for six events.  Also prints the numbers quoted in the paper."""
    import os
    from scipy.interpolate import PchipInterpolator
    tau = m.TAU_MAX
    runs = [r for r in m.RUNS if os.path.exists("fp_%d.npz" % r[0])]
    F = {r[0]: m.cdfs(*r) for r in runs}
    a_all = np.array(sorted(F))
    x10 = m.monte_carlo(np.full(n, tau), rng)[0]
    xb10 = m.monte_carlo(np.full(n, tau), rng, mode="born")[0]
    # ages from close to zero, so that the curves of (b) start at the left edge (5 Dec 2026)
    ages = np.unique(np.concatenate([np.geomspace(0.01, 0.5, 12), np.linspace(0.5, tau, 20)]))
    xs = [m.monte_carlo(np.full(100000, ta), rng)[0] for ta in ages]
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.12),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.18]))
    # no padding: the semimajor-axis axes end at the smallest and largest simulated a, and the
    # markers there are drawn whole (clip_on=False)
    a_lim = (a_all[0], a_all[-1])

    # (a) surviving fraction against semimajor axis
    ax = axes[0]
    d0 = np.array([F[a]["disrupted"](tau) for a in a_all])
    d1 = np.array([F[a]["disrupted"](tau * x10).mean() for a in a_all])
    d2 = np.array([F[a]["disrupted"](tau * xb10).mean() for a in a_all])
    ax.plot(a_all, 1 - d0, color="k", lw=1.2, ls="--", marker="o", ms=2.5, label="no migration",
            clip_on=False)
    ax.plot(a_all, 1 - d1, color=BLUE, lw=1.5, marker="o", ms=2.5, label=r"at $R_0$ today",
            clip_on=False)
    ax.plot(a_all, 1 - d2, color=ORANGE, lw=1.2, marker="o", ms=2.5, label=r"born at $R_0$",
            clip_on=False)
    ax.set_xscale("log")
    ax.set_xlim(*a_lim)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"initial semimajor axis $a$ [au]")
    ax.set_ylabel("fraction surviving 10 Gyr")
    ax.legend(loc="lower left", fontsize=FS, borderaxespad=0.4, labelspacing=0.25)
    print("\nFigure 2(a): fraction disrupted in %g Gyr" % tau)
    for a, v0, v1, v2 in zip(a_all, d0, d1, d2):
        print(f"  a = {a:6.0f} au: no migration {v0:.4f}, at R0 today {v1:.4f} (x{v1 / v0:.2f}), "
              f"born at R0 {v2:.4f} (x{v2 / v0:.2f})")
    print("  semimajor axis at which a given fraction is disrupted (linear in ln a | monotone "
          "cubic in ln a):")
    la = np.log(a_all)
    fine = np.linspace(la[0], la[-1], 20001)
    for lev in (0.1, 0.25, 0.5):
        out = []
        for name, d in (("no migration", d0), ("at R0 today", d1), ("born at R0", d2)):
            lin = np.exp(np.interp(lev, d, la))
            cub = np.exp(np.interp(lev, PchipInterpolator(la, d)(fine), fine))
            out.append(f"{name} {lin:.0f} | {cub:.0f} au")
        print(f"    {lev:.2f}: " + "; ".join(out))

    # (b) fraction whose pericenter has come within 10 au, against age
    ax = axes[1]
    print("Figure 2(b): fraction with q < 10 au at some time before %g Gyr" % tau)
    for a_au, col, lab in ((2000.0, BLUE, "2000 au"), (5000.0, ORANGE, "5000 au"),
                           (10000.0, GREEN, r"$10^4$ au"), (20000.0, MAGENTA, r"$2\times10^4$ au")):
        f0 = F[a_au]["q<10au"](ages)
        f1 = np.array([F[a_au]["q<10au"](ta * x).mean() for ta, x in zip(ages, xs)])
        ax.plot(ages, f0, color=col, lw=1.2, ls="--")
        ax.plot(ages, f1, color=col, lw=1.5, label=lab)
        print(f"  a = {a_au:6.0f} au: no migration {f0[-1]:.4f}, at R0 today {f1[-1]:.4f} "
              f"(x{f1[-1] / f0[-1]:.2f})")
    ax.set_yscale("log")
    ax.set_xlim(0.0, tau)
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel(r"age $\tau$ [Gyr]")
    ax.set_ylabel(r"fraction reaching $q$ < 10 au")
    # key to the line styles (5 Dec 2026: it was not obvious that dashed = no migration)
    key = ax.legend(handles=[mpl.lines.Line2D([], [], color="k", lw=1.2, ls="--",
                                              label="no migration"),
                             mpl.lines.Line2D([], [], color="k", lw=1.5,
                                              label=r"at $R_0$ today")],
                    loc="upper left", fontsize=FS, borderaxespad=0.3, labelspacing=0.25,
                    handlelength=1.8)
    ax.add_artist(key)
    ax.legend(loc="lower right", fontsize=FS, borderaxespad=0.3, labelspacing=0.25,
              handlelength=1.4)

    # (c) ratio at 10 Gyr for six events
    ax = axes[2]
    events = (("e>0.90", "#74B9E6", r"$e$ > 0.9"), ("e>0.99", BLUE, r"$e$ > 0.99"),
              ("e>0.999", "#08306B", r"$e$ > 0.999"), ("q<100au", "#FDAE6B", r"$q$ < 100 au"),
              ("q<10au", ORANGE, r"$q$ < 10 au"), ("disrupted", "k", "disrupted"))
    print("Figure 2(c): ratio of the fractions with and without migration at %g Gyr" % tau)
    for ob, col, lab in events:
        today = np.array([F[a][ob](tau * x10).mean() / F[a][ob](tau) for a in a_all])
        born = np.array([F[a][ob](tau * xb10).mean() / F[a][ob](tau) for a in a_all])
        rate = np.array([F[a][ob].rate(tau * x10).mean() / F[a][ob].rate(tau) for a in a_all])
        ax.plot(a_all, today, color=col, lw=1.4, marker="o", ms=2.5, label=lab, clip_on=False)
        for a, t_, b_, r_ in zip(a_all, today, born, rate):
            print(f"  {ob:10s} a = {a:6.0f} au: found at R0 today x{t_:.2f}, born at R0 x{b_:.2f}, "
                  f"rate today x{r_:.2f}   (no migration F = {F[a][ob](tau):.4f}, "
                  f"p = {F[a][ob].slope(tau):.2f})")
    ax.axhline(1.0, color="0.45", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(*a_lim)
    ax.set_ylim(0.0, 6.0)
    ax.set_yticks([0, 2, 4, 6])
    ax.set_xlabel(r"initial semimajor axis $a$ [au]")
    ax.set_ylabel("with / without migration")
    ax.text(0.04, 0.05, r"$\tau$ = 10 Gyr", transform=ax.transAxes, fontsize=FS)
    ax.legend(loc="upper right", fontsize=FS, ncol=2, borderaxespad=0.25, labelspacing=0.2,
              handlelength=0.9, columnspacing=0.5, handletextpad=0.3, markerscale=0.8)
    for ax, lab, right, top in zip(axes, "abc", (True, True, True), (True, True, False)):
        ax.text(0.96 if right else 0.04, 0.95 if top else 0.05, "(%s)" % lab,
                transform=ax.transAxes, fontsize=FS, va="top" if top else "bottom",
                ha="right" if right else "left")
    margins(fig, 0.37, 0.02, 0.32, 0.06, wspace=0.33)
    fig.savefig("fig_boost.pdf")
    plt.close(fig)


def fig_explore(rng, n=200000):
    """Other observables, for inspection only (not in the paper)."""
    import os
    tau = m.TAU_MAX
    runs = [r for r in m.RUNS if os.path.exists("fp_%d.npz" % r[0])]
    F = {r[0]: m.cdfs(*r) for r in runs}
    a_all = np.array(sorted(F))
    x10, _, _, rb = m.monte_carlo(np.full(n, tau), rng, return_rb=True)
    xb10 = m.monte_carlo(np.full(n, tau), rng, mode="born")[0]
    fig, axes = plt.subplots(2, 3, figsize=(PAGE, 4.5))
    cols = {"e>0.90": "0.6", "e>0.99": BLUE, "e>0.999": "#56B4E9", "q<100au": "#B8860B",
            "q<10au": ORANGE, "disrupted": "k"}
    names = {"e>0.90": "e > 0.9", "e>0.99": "e > 0.99", "e>0.999": "e > 0.999",
             "q<100au": "q < 100 au", "q<10au": "q < 10 au", "disrupted": "disrupted"}
    # (a) ratio at 10 Gyr for six observables
    ax = axes[0, 0]
    for ob, col in cols.items():
        r = np.array([F[a][ob](tau * x10).mean() / F[a][ob](tau) for a in a_all])
        ax.plot(a_all, r, color=col, lw=1.4, marker="o", ms=2.5, label=names[ob])
    ax.axhline(1.0, color="0.45", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(800.0, 38000.0)
    ax.set_ylim(0.0, 6.9)
    ax.set_xlabel(r"initial semimajor axis $a$ [au]")
    ax.set_ylabel("with / without migration")
    ax.legend(loc="upper right", fontsize=7.0, ncol=2, borderaxespad=0.2, labelspacing=0.15,
              handlelength=1.2, columnspacing=0.8)
    # (b) first pericenter passage within 10 au against age
    ax = axes[0, 1]
    ages = np.linspace(0.5, tau, 20)
    xs = [m.monte_carlo(np.full(100000, ta), rng)[0] for ta in ages]
    for a_au, col, lab in ((2000.0, BLUE, "2000 au"), (5000.0, ORANGE, "5000 au"),
                           (10000.0, GREEN, r"$10^4$ au"), (20000.0, MAGENTA, r"$2\times10^4$ au")):
        ax.plot(ages, F[a_au]["q<10au"](ages), color=col, lw=1.1, ls="--")
        ax.plot(ages, [F[a_au]["q<10au"](ta * x).mean() for ta, x in zip(ages, xs)], color=col,
                lw=1.5, label=lab)
    ax.set_yscale("log")
    ax.set_xlim(0.0, tau)
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel(r"age $\tau$ [Gyr]")
    ax.set_ylabel("fraction ever at q < 10 au")
    ax.legend(loc="lower right", fontsize=7.5, borderaxespad=0.2, labelspacing=0.15, handlelength=1.2)
    # (c) surviving fraction against semimajor axis
    ax = axes[0, 2]
    s0 = np.array([1.0 - F[a]["disrupted"](tau) for a in a_all])
    s1 = np.array([1.0 - F[a]["disrupted"](tau * x10).mean() for a in a_all])
    s2 = np.array([1.0 - F[a]["disrupted"](tau * xb10).mean() for a in a_all])
    ax.plot(a_all, s0, color="k", lw=1.2, ls="--", marker="o", ms=2.5, label="no migration")
    ax.plot(a_all, s1, color=BLUE, lw=1.5, marker="o", ms=2.5, label=r"at $R_0$ today")
    ax.plot(a_all, s2, color=ORANGE, lw=1.2, marker="o", ms=2.5, label=r"born at $R_0$")
    print("\nExploration: semimajor axis at which a given fraction is disrupted in 10 Gyr")
    la = np.log(a_all)
    for lev in (0.1, 0.25, 0.5):
        print(f"  {lev:.2f} disrupted: no migration {np.exp(np.interp(lev, 1 - s0, la)):.0f} au, "
              f"at R0 today {np.exp(np.interp(lev, 1 - s1, la)):.0f} au, born at R0 "
              f"{np.exp(np.interp(lev, 1 - s2, la)):.0f} au")
    ax.set_xscale("log")
    ax.set_xlim(800.0, 38000.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel(r"initial semimajor axis $a$ [au]")
    ax.set_ylabel("fraction surviving 10 Gyr")
    ax.legend(loc="lower left", fontsize=7.5, borderaxespad=0.3, labelspacing=0.15)
    # (d) effective ages of a population with a uniform distribution of ages
    ax = axes[1, 0]
    tu = rng.uniform(0.0, tau, 600000)
    te = tu * m.monte_carlo(tu, rng)[0]
    edges = np.linspace(0.0, 40.0, 81)
    ax.hist(tu, bins=edges, density=True, histtype="step", color="k", lw=1.0, ls="--", label="age")
    ax.hist(te, bins=edges, density=True, histtype="stepfilled", color=BLUE, alpha=0.35, lw=0)
    ax.hist(te, bins=edges, density=True, histtype="step", color=BLUE, lw=1.0,
            label="effective age")
    ax.axvline(13.8, color=MAGENTA, lw=1.0)
    ax.text(14.6, 0.085, "age of the\nUniverse", color=MAGENTA, fontsize=7.5, va="top")
    ax.text(0.97, 0.52, "%.0f%% older than\nthe Universe" % (100 * np.mean(te > 13.8)),
            transform=ax.transAxes, fontsize=7.5, ha="right", va="top")
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.0, 0.125)
    ax.set_xlabel("age or effective age [Gyr]")
    ax.set_ylabel("probability density")
    ax.legend(loc="upper right", fontsize=7.5, borderaxespad=0.3, labelspacing=0.15)
    print(f"  ages uniform in [0, {tau:g}] Gyr: P(tau_eff > 13.8 Gyr) = {np.mean(te > 13.8):.3f}")
    # (e) disrupted fraction against birth radius
    ax = axes[1, 1]
    rb_edges = np.linspace(0.0, 12.0, 25)
    mid = 0.5 * (rb_edges[1:] + rb_edges[:-1])
    k = np.digitize(rb, rb_edges) - 1
    print("  disrupted fraction at 10 Gyr against birth radius (found at R0 today):")
    for a_au, col in ((5000.0, ORANGE), (10000.0, GREEN)):
        fd = F[a_au]["disrupted"](tau * x10)
        prof = np.array([fd[k == j].mean() if np.sum(k == j) > 200 else np.nan
                         for j in range(mid.size)])
        ax.plot(mid, prof, color=col, lw=1.5, label="%d au" % a_au)
        ax.axhline(F[a_au]["disrupted"](tau), color=col, lw=1.0, ls="--")
        print(f"    a = {a_au:.0f} au: " + ", ".join(f"{r:.1f} kpc {v:.3f}" for r, v in
                                                     zip(mid[2::4], prof[2::4])))
    ax2 = ax.twinx()
    ax2.hist(rb, bins=rb_edges, density=True, color="0.8", lw=0, zorder=0)
    ax2.set_ylim(0.0, 0.6)
    ax2.set_yticks([])
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_yscale("log")
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel("birth radius [kpc]")
    ax.set_ylabel("fraction disrupted in 10 Gyr")
    ax.legend(loc="lower left", fontsize=7.5, borderaxespad=0.3, labelspacing=0.15)
    # (f) time spent above e = 0.99
    ax = axes[1, 2]
    for a_au, col in ((2000.0, BLUE), (10000.0, GREEN)):
        name = "occ_%d.npz" % a_au
        if not os.path.exists(name):
            continue
        d = np.load(name)
        grid = np.geomspace(1.0, 1.0e4, 200)
        for t, ls in ((d["t0"], "--"), (d["t1"], "-")):
            ax.plot(grid / 1e3, [np.mean(t > g) for g in grid], color=col, lw=1.3, ls=ls,
                    label=("%d au" % a_au) if ls == "-" else None)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 10.0)
    ax.set_ylim(3e-3, 1.0)
    ax.set_xlabel("time T spent at e > 0.99 [Gyr]")
    ax.set_ylabel("fraction with more than T")
    ax.legend(loc="lower left", fontsize=7.5, borderaxespad=0.3, labelspacing=0.15)
    for ax, lab in zip(axes.flat, "abcdef"):
        right = lab in "cef"
        ax.text(0.96 if right else 0.04, 0.95, "(%s)" % lab, transform=ax.transAxes, fontsize=FS,
                va="top", ha="right" if right else "left")
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.095, top=0.985, wspace=0.36, hspace=0.3)
    fig.savefig("fig_explore.pdf")
    plt.close(fig)


def fig_kr14_check(fname="kr14_check.txt"):
    """Monte Carlo of encounters against the collision formula of Kaib & Raymond (2014)."""
    import re
    rows = []
    for line in open(fname):
        g = re.match(r"\s*(\d+)\s+(\d+) \| within 5R\* (\S+) \+- (\S+) \| collide: barrier (\S+) "
                     r"\+- (\S+) \(.*?\), no barrier (\S+) \+- (\S+) \|.*? s (.*)$", line)
        if g:
            rows.append([float(v) for v in g.groups()[:8]] + [g.group(9).strip()])
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    a = np.geomspace(1000.0, 34000.0, 300) * m.AU
    ax.plot(a / m.AU / 1e3, 1e3 * m.kr14(a)[0], color="k", lw=1.2, ls="--",
            label="Kaib & Raymond (2014)")
    ax.plot(a / m.AU / 1e3, 1e3 * m.kr14(a, ionize=True)[0], color="0.5", lw=1.2, ls=":",
            label="with their ionization term")
    done = set()
    for want, filled in (("(impact parameters to 10a)", True), ("", False)):
        for r in rows:
            if r[8] != want:
                continue
            x = r[0] / 1e3
            kw = dict(ms=4.5 if filled else 3.5, capsize=1.5, lw=0.8, zorder=3 if filled else 2)
            if filled:
                done.add(r[0])
            elif r[0] in done:
                kw["alpha"] = 0.45
            ax.errorbar(x, 1e3 * r[6], 1e3 * r[7], fmt="o", color=ORANGE,
                        mfc=ORANGE if filled else "w", **kw)
            ax.errorbar(x, 1e3 * r[4], 1e3 * r[5], fmt="s", color=GREEN,
                        mfc=GREEN if filled else "w", **kw)
    h = [mpl.lines.Line2D([], [], color=ORANGE, marker="o", ls="", ms=4.5,
                          label=r"simulation, followed to $q<2R_*$"),
         mpl.lines.Line2D([], [], color=GREEN, marker="s", ls="", ms=4.5,
                          label=r"simulation, removed at $q<5R_*$")]
    h0, _ = ax.get_legend_handles_labels()
    ax.legend(handles=h0 + h, loc="upper right", fontsize=7.5, borderaxespad=0.3, labelspacing=0.2)
    ax.set_xlim(0.0, 32.0)
    ax.set_ylim(0.0, 6.0)
    ax.set_xlabel(r"semimajor axis $a$ [$10^3$ au]")
    ax.set_ylabel(r"collision probability [$10^{-3}$]")
    fig.subplots_adjust(left=0.13, right=0.975, bottom=0.165, top=0.97)
    fig.savefig("fig_kr14_check.pdf")
    plt.close(fig)


if __name__ == "__main__":
    set_style()
    rng = np.random.default_rng(20261204)
    which = sys.argv[1:] or ["teff", "kr14", "boost"]
    if "check" in which:
        fig_kr14_check()
    if "teff" in which:
        fig_teff(rng)
    if "kr14" in which:
        fig_kr14(rng)
    if "boost" in which:
        fig_boost(rng)
