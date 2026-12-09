# Radial migration and the effective age of wide binaries

Code for the paper "Radial migration and the effective age of wide binaries" (C. Hamilton).
It produces every figure and every number quoted in the paper.

A wide binary that migrates through the Galactic disk is perturbed by the tide and by passing
stars at a rate that follows the local density. Its *effective age* is

    tau_eff = int_0^tau exp[-(R_g(t) - R_0)/R_d] dt ,

the time for which a binary held at radius R_0 would have to be perturbed to accumulate the same
effect. This code draws migration histories, computes the distribution of tau_eff/tau, and applies
it to simulations of wide binaries.

## Files

| File | Contents |
|---|---|
| `tau_eff_mc.py` | Migration Monte Carlo, the lognormal formula, the binary simulations, and all the numbers. |
| `figures.py` | The three figures of the paper, Figure 3 without ionization (`fig_kr14_noion.pdf`), and two exploratory figures. |
| `kr14_check.py` | An independent Monte Carlo test of the collision formula of Kaib & Raymond (2014). |
| `numbers.txt` | Output of `python -u tau_eff_mc.py all`: every number in the paper, and many that are not in it. |
| `boost_table.txt` | Fractions with and without migration for every separation, event and age. |
| `kr14_check.txt` | Output of `kr14_check.py`. |
| `requirements.txt` | The Python packages needed. |
| `LICENSE` | MIT license. |

## Requirements

Python 3 with `numpy`, `scipy`, `numba` and `matplotlib`; `figures.py` also needs `smplotlib`.

    pip install -r requirements.txt

The numbers in `numbers.txt` were produced with Python 3.14, numpy 2.5, scipy 1.18 and numba 0.67,
and the figures with Python 3.9, numpy 2.0, scipy 1.13, matplotlib 3.9 and smplotlib 1.0.
Peak memory is about 2 GB (for `figs`; about 1 GB otherwise). The dynamics use
`NUMBA_NUM_THREADS` threads.

## Usage

    python tau_eff_mc.py STAGE [STAGE ...]
    python -u tau_eff_mc.py all > numbers.txt      # everything

| Stage | What it does | Needs the cached simulations |
|---|---|---|
| `sims` | Runs the nine fixed-density simulations and caches them as `fp_<a>.npz`. | writes them |
| `tables` | Distribution of tau_eff/tau, tests of the lognormal formula, `boost_table.txt`. | yes |
| `direct` | Test of the effective age by direct integration along migration histories. | yes |
| `conv` | Tide step halved; an independent sample for the statistical error. | yes |
| `sens` | Sensitivity to D, R_d, R_* and the boundary at R_g = 0. | yes |
| `sigma` | A velocity dispersion that rises inward. | yes |
| `occupancy` | Time spent at e > 0.99 and number of pericenter passages within 10 au. | yes |
| `blur` | Epicyclic blurring (binaries found at radius R_0 rather than with guiding radius R_0). | yes |
| `survivors` | Effective age of the binaries that have not been disrupted. | yes |
| `center` | Migration histories that reach R_g = 0, and the weight of the inner Galaxy in the results. | yes |
| `kr14` | The collision model of Kaib & Raymond (2014) with migration, with and without their ionization term. | no |
| `pod` | Reproduces an earlier, encounters-only calculation. Integrates binaries afresh each time. | no |
| `figs` | The figures of the paper. | yes |
| `explore` | Two figures that are not in the paper: other observables (`fig_explore.pdf`) and the test of the Kaib & Raymond formulas (`fig_kr14_check.pdf`, drawn from `kr14_check.txt`). | yes |

The cached simulations (`fp_*.npz`, `occ_*.npz`, about 41 MB) are not in the repository. Delete
one to rerun it. On the laptop on which they were made, the nine runs of `sims` took about an hour
in total; this is inferred from the time stamps of the files and was not measured separately.
With the cached simulations present, `all` takes about eight minutes on an 18-core laptop: two
for `pod`, four for `tables` and `sens`, one for `blur` and one for the figures.

Each stage has its own random-number stream, so a stage prints the same numbers whichever other
stages are run with it.

## Model

| Symbol | Value | Meaning |
|---|---|---|
| D | 1.30 kpc^2/Gyr | Growth rate of the variance of the guiding radius (Modak, Hackshaw & Hawkins 2026: rms 2.79 kpc after 6 Gyr). The random walk has no drift. |
| R_0 | 8 kpc | Reference radius: where the binary is found today, or where it was born. |
| R_d | 2.5 kpc | Scale length of the density that sets the tide and the encounter rate. |
| R_* | 3 kpc | Scale length of the surface density of star formation. Stars form per unit radius in proportion to R exp(-R/R_*). |

**Migration histories.** For binaries found at R_0 today, the birth radius is drawn from the
posterior distribution p(R_b | R_0, tau), and the history between the two is a random walk
conditioned on both ends, sampled on 400 steps. The walk is reflected at R_g = 0; the image term
is included in the distribution of birth radii. For binaries born at R_0 the walk is free.

**Lognormal formula.** `lognormal_params(tau, form="young")` is equation (4) of the paper.
`form="letter"` and `form="full"` are more accurate versions that use the exact mean and variance
of the birth radius; they are not used in the paper.

## Simulations of the binaries

Each binary has total mass 1 Msun in two equal stars, a random orientation, an eccentricity drawn
from the thermal distribution p(e) = 2e, and initial semimajor axis a.

- **Tide.** The orbit-averaged Hamiltonian of Heisler & Tremaine (1986) for the vertical tide,
  H = pi G rho a^2 (5 e_z^2 - j_z^2 + 1 - e^2) with rho = 0.1 Msun/pc^3, written in terms of the
  vectors **j** = (1 - e^2)^(1/2) **ĵ** and **e**, and advanced with a fourth-order Runge-Kutta
  step of 0.005/nu, where nu = pi G rho / n_b and n_b is the mean motion.
- **Encounters.** Perturbers of mass 0.5 Msun and number density 0.1 pc^-3 arrive as a Poisson
  process with impact parameters up to ten times the current semimajor axis. Their velocities
  relative to the binary are Maxwellian with one-dimensional dispersion 40 km/s, weighted by
  speed. Each gives an impulse to each star along a straight path, softened inside the impact
  parameter for a 90-degree deflection, and applied at an orbital phase drawn uniformly in time.
- **Outcomes.** A binary is disrupted when its energy becomes positive or its semimajor axis
  exceeds 2 x 10^5 au. The code records the disruption time and the first times at which e
  exceeds 0.90, 0.95, 0.99 and 0.999 and at which the pericenter distance falls below 100, 30 and
  10 au. A binary is followed until it is disrupted, not merely until the first threshold is
  crossed. A binary born beyond a threshold is excluded from the statistics of that threshold.
- **Size.** 2 x 10^4 to 6 x 10^4 binaries at each of nine values of a from 10^3 to
  3 x 10^4 au, for 40 to 160 Gyr of exposure, so that F(x tau) is available for the largest
  x = tau_eff/tau that occur. Beyond the end of a run F is held at its last value; for disruption
  this lowers the fraction with migration by less than 0.004 at every separation.

The fraction F(t) of binaries in which an event has occurred after exposure t comes from these
runs. Without migration the fraction at age tau is F(tau); with migration it is the mean of
F(x tau) over the migration histories.

## Tests

**Effective age against direct integration** (`direct`). 3 x 10^4 binaries with a = 10^4 au
were integrated for 10 Gyr with the tide and the encounter rate multiplied by the density factor
along a migration history drawn for each binary.

| Event | Direct | Mean of F(x tau) | No migration |
|---|---|---|---|
| disrupted | 0.351 ± 0.003 | 0.350 | 0.118 |
| e > 0.95 | 0.730 ± 0.003 | 0.729 | 0.654 |
| e > 0.99 | 0.567 ± 0.003 | 0.563 | 0.459 |
| e > 0.999 | 0.383 ± 0.003 | 0.382 | 0.266 |
| pericenter < 10 au | 0.341 ± 0.003 | 0.339 | 0.237 |

All eight recorded events agree to within 1.6 standard errors of the direct simulation (the
largest difference, 1.53, is for e > 0.99), or within one standard error when the statistical
error of F is included as well.

**Tide step** (`conv`). With the step halved (2 x 10^4 binaries, 40 Gyr, at 2000 and 10^4 au) the
fractions beyond each eccentricity threshold at 10 Gyr change by 0.005 or less. The largest
difference is in the disrupted fraction at 10^4 au, 0.118 against 0.127. An independent sample of
10^5 binaries at the original step gives 0.1214 ± 0.0010, between the two, so the difference is a
statistical fluctuation.

**Statistical errors.** The errors in F are binomial. The factor by which migration raises the
disrupted fraction at 5000 au is 4.2 ± 0.1; the factors at 10^4 au are uncertain by about 3%.

**Kaib & Raymond (2014).** `stage_kr14` reproduces their critical semimajor axis of 12,740 au
and peak collision probability of 3.6 x 10^-3 (their Figure 8, equations 23 to 25) before migration
is added. Figure 3 of the paper uses their equations 27 and 28, which add the ionization of
binaries by passing stars; the semimajor axis is held fixed along each history, as in their model.
`kr14_check.py` tests both sets of formulas against direct simulations of encounters at fixed
density: with ionization the formula is within about 20% of the simulations up to 8000 au, too
high by a factor of 1.6 at the critical semimajor axis, and too low by factors of 1.1 to 1.8 at
2 to 3 x 10^4 au.

## Citation

If you use this code, please cite the paper: C. Hamilton, "Radial migration and the effective age
of wide binaries" (2026).

## License

MIT; see `LICENSE`.
