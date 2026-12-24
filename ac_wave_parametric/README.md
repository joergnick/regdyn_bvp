# Parametric acoustic wave equation

One neural network `Phi(theta)[x, a] = (p, v)` for the acoustic wave equation

    c^-2 d_t p + div v = 0,   d_t v + grad p = 0   in Omega,   p = 0 on Gamma,
    c(x; a) = c_0(x) + a_max sum_j a_j chi_j(x),   a in [-1, 1]^m,

for all coefficients `a` at once, integrated in time with the regularized parametric implicit midpoint rule
(Gauss-Newton and boundary term as in `../integrators.py` and `../schroedinger/schroedinger_2d_slit_nn.py`).
The results are in `results.pdf`.

## Files

| file | content |
| --- | --- |
| `geometry.py` | domains (square, horseshoe) in strip coordinates, wave speed `c(x; a)` |
| `sampling.py` | quadrature on Omega x A and Gamma x A: randomly shifted Sobol points (default), Gauss, Monte Carlo, leverage scores |
| `network.py` | fully connected networks with closed form Jacobians of values and x-derivatives |
| `integrator.py` | midpoint rule (`MidpointWave`) and fit of the initial value (`fit_krylov`); for large networks the fit sums the normal equations over parts of the nodes (`FIT_BYTES`) |
| `reference.py` | spectral element reference solution, and the midpoint rule without network |
| `experiment.py` | one run = one json configuration; all options and defaults are in `DEFAULTS` |
| `plots.py` | figures (usage at the top of the file) |
| `corner.py` | which norm of a boundary defect controls the error on a sector of any angle (L2, H^1/2, H1 on Gamma) |
| `corner_network.py` | network on such a sector, pulse running into the corner, L2(Gamma) or H1(Gamma); a run is saved in six parts (`checkpoint_corner_*.npz` in the cache) and continues after an interruption |
| `corner_convergence.py` | convergence study at the corner over tau and eps (3363 parameters, both norms); skips finished runs, draws every run (`plots.py corner_runs`) and the convergence plot (`plots.py corner_convergence`). `python corner_convergence.py full`: the same with full Gauss-Newton (Jacobian renewed after every update, up to 40 iterations and 40 rejections) for eps = 1e-5 and 1e-4 only (stopped, too expensive); `gn5`: the same with at most 5 iterations and 20 rejections per step. Several processes may run it at once |
| `corner_plateau.py` | what limits the H1(Gamma) error at the corner: variants of the run N = 480, eps = 1e-4 up to t = 0.6 (nodes, eps, solver, width); `python corner_plateau.py "<variant>" ...`, a claim file per variant lets several processes share the list (`plots.py corner_plateau`) |
| `semilinear.py` | semilinear equation with many bumps in the wave speed at the 270 degree corner, one network for all of them, L2(Gamma) or H1(Gamma) |
| `semilinear_plots.py` | figures for `semilinear.py`: `solution`, `study` (error over the width, t and the effect of a), `effect` (change of p by the bumps), `convergence_eps` (error over tau, one line per eps, one panel per norm), `norms` (L2(Gamma) against H1(Gamma)) |
| `semilinear_corner.py` | semilinear equation, pulse running into the 270 degree corner, any parametrization, L2(Gamma) or H1(Gamma): `convergence` = the runs of `corner_convergence_gn5` for this equation, `jobs list.json out.jsonl` = list of configurations, `traces` = norms of p and of its time integral on Gamma of finished runs. Several processes share the work, runs continue after an interruption |
| `semilinear_networks.py` | parametrizations for `semilinear_corner.py` (class `Flexible`, options at the top of the file): log-polar inputs, learned lenses and coordinates, refinement levels, v = -grad psi, local basis functions, ... None of them satisfies p = 0 on Gamma by construction |
| `semilinear_pretrained.py` | pretrained low-rank network (CoLoRA, trained on `pod_semilinear.py` solutions for other pulses), alone or together with a free network (`Enriched`) |
| `free_space.py` | the semilinear equation in the whole plane (Fourier spectral method): check of the reference, and initial values that also represent later times (option `ahead`) |
| `worker.sh` | runs many configurations one after the other |

## Usage

    python experiment.py results/test.jsonl '{"problem": "horseshoe", "m": 1, "bump": 0.1667, "chi_width": 0.15,
        "width": 20, "activation": "sin", "scale_x": 4.0, "fit_iterations": 60, "T": 2.0, "N": 320, "eps": 1e-4, "alpha": 0}'
    python plots.py solution results/test.jsonl solution_test

Python is `~/.venvs/regdyn_bvp/bin/python`. Every run appends one line to the results file; the parameters at the saved
times and the fitted initial values are cached in `~/.cache/regdyn_bvp/ac_wave`. A run stops itself if less than 6 % of
the system memory is available.

Main options: `alpha` = 0 (L2(Gamma)) or 1 (H1(Gamma)); `sigma` = width of the initial pulse; `bump`, `chi_width` =
position (fraction of the centre line) and width of the perturbation of c for m = 1; `kind` = `qmc` (uniform) or
`leverage` (importance sampling); `beta` = weight of the boundary term, a number or `balance` (both terms of the defect
equal in the step before, limited to [0.1, 10]).

`defect_tol` (default: off) freezes most of the network: in every step only `s` parameters evolve, the output layer and a
new random selection, and the update can also move along the last `memory` updates. `s` is increased until the defect is
below `defect_tol (s / n)^tol_power`. Keep `tol_power` = 2: a constant tolerance (0) is too generous early on, and these
errors stay. `max_evolved` limits `s`; it should stay above about half of the parameters: with at most 2000, networks with
4251, 7395 and 20003 parameters get worse with their size. `fit_evolved` freezes most of the network in every iteration
of the initial fit as well, for networks whose full Jacobian does not fit into the memory.

Options of `semilinear.py`: `corner_terms` = k adds the first k singular functions chi(r) r^(j pi / omega) sin(j pi phi /
omega) of the corner and their gradients to the output layer (they vanish on Gamma); `modulated` makes the output weights
affine in a; `compact` cuts the initial pulse off so that it is compatible with p = 0; `aligned` = fraction of the nodes with
a close to the diagonal of the parameter domain; `vertices` = number of random corners of the parameter domain among the
test parameters; `kappa` = 0 switches the nonlinearity off.

Options of the solver (`integrator.py`, `corner_network.py`): `split` = 1 repeats a step whose defect is above 3 times the
median of the last 5 steps (not converged; this happens with H1(Gamma)) as two half steps; `persist` = true goes on with more
damping when an update is rejected and all Jacobians of the step are used (otherwise the step ends there); if the normal equations are
numerically indefinite (eps <= 1e-5), the damping is increased, and after too many attempts the last accepted iterate is kept; `max_refresh` = largest number of Jacobians per step (2 costs
half as much per step as 5, with about the same defect); `mixed` = normal equations in single precision, Cholesky in double
(larger defect, not faster over complete steps, therefore off); `pool` > 1 = nodes drawn by leverage scores from a larger
set (larger defect than nodes concentrated at the corner with weights, `graded`, therefore off).
`order` = 3 adds the second and third derivative of the defect along the update to every Gauss-Newton update (geodesic acceleration, formula in
`MidpointWave.step`): one directional derivative and one solution with the same Cholesky factor per order. With `gauss_steps` = 8 and `refresh` = 3
(at most 3 Jacobians per step) the defects are within 4 % of those with 5 Jacobians. `scaled` = damping mu diag(J^T J) instead of mu I.

`worker.sh jobs.txt` works through a list of lines `name {configuration}` and writes to `results/name.jsonl`.

## Semilinear wave at the corner: L2(Gamma) or H1(Gamma)

Runs of 24 December 2026 (`semilinear_corner.py`). Equation with c = 1:

    d_t p + div v = -kappa p^3 / (p_s^2 + p^2),   d_t v + grad p = 0,   p = 0 on Gamma,   kappa = 2, p_s = 0.3

on the sector of 270 degrees with radius 1.2; a pulse of width 0.1 starts 0.6 away from the corner on the bisector, T = 1.2. No parametrization
satisfies p = 0 on Gamma by construction, only the boundary term of the integrator imposes it. Every entry of the tables has four relative errors at T in %:

    total / without the time step part (against the midpoint rule with the same tau) / caused by the wrong boundary values alone / v in |x| < 0.1

**Study of `corner_convergence_gn5` for this equation**: sine network with 3363 parameters, at most 5 Gauss-Newton iterations per step, Jacobian renewed after
every update, one random start. `results/semilinear_corner_gn5.jsonl` (18 of 20 runs), figures `plots/semilinear_corner_gn5` (dotted: linear equation) and
`plots/semilinear_corner_errors` (solution and errors with both norms).

| tau | eps | time step alone | L2(Gamma) | H1(Gamma) |
| --- | --- | --- | --- | --- |
| 0.04 | 1e-4 | 57.87 | 74.0 / 50.1 / 46.3 / 37.7 | 56.7 / 14.8 / 1.05 / 0.72 |
| 0.04 | 1e-5 | 57.87 | 59.5 / 21.4 / 12.9 / 7.76 | 60.8 / 26.5 / 0.95 / 1.28 |
| 0.02 | 1e-4 | 18.31 | 27.3 / 20.7 / 17.9 / 15.7 | 18.4 / 4.33 / 1.20 / 0.65 |
| 0.02 | 1e-5 | 18.31 | 31.3 / 25.3 / 21.0 / 17.2 | 20.2 / 7.06 / 1.96 / 1.61 |
| 0.01 | 1e-4 | 5.59 | 10.6 / 9.09 / 9.12 / 8.86 | 6.12 / 2.68 / 0.52 / 0.42 |
| 0.01 | 1e-5 | 5.59 | 19.3 / 18.4 / 10.5 / 8.00 | 6.20 / 2.75 / 0.76 / 0.40 |
| 0.005 | 1e-4 | 1.67 | 9.50 / 9.34 / 9.95 / 9.15 | 3.18 / 2.56 / 0.45 / 0.32 |
| 0.005 | 1e-5 | 1.67 | 3.90 / 3.52 / 2.86 / 1.59 | 2.77 / 2.10 / 0.41 / 0.29 |
| 0.0025 | 1e-4 | 0.46 | 9.29 / 9.26 / 10.1 / 8.80 | 4.45 / 4.37 / 0.38 / 0.50 |
| 0.0025 | 1e-5 | 0.46 | missing | missing |

With L2(Gamma) and eps = 1e-4 the error levels off at 9 to 10 %; it comes from the wrong boundary values and is almost entirely an error of v at the corner, which
appears when the pulse arrives (t = 0.3 to 0.4) and stays. With H1(Gamma) the boundary values alone cause at most 2 %, and less than 0.8 % for tau <= 0.01.
L2(Gamma) depends strongly on eps (tau = 0.005: 9.5 and 3.9 %). With H1(Gamma) and eps = 1e-4 the total error follows the time step down to tau = 0.005 and
rises again at tau = 0.0025 (3.18 to 4.45 %), although the part from the boundary values falls (0.45 to 0.38 %): almost every step ends at the limit of 5
iterations and with about 4 rejections, the defect is 1.5 to 2 times that with tau = 0.005 for t > 0.4.

**Other parametrizations**: at most 3 Jacobians per step, `order` = 3, eps = 1e-4. `results/semilinear_parametrizations.jsonl` (the file also contains tests with
the old solver, `order` = 1, and with 5 Jacobians), list of runs `results/semilinear_parametrizations_jobs3.json`, figures `plots/semilinear_parametrizations`,
`plots/semilinear_norms_convergence`. The formulas are at the top of `semilinear_networks.py`; "knows the corner" = centres start at the corner. d = length in
log sqrt(|x - c|^2 + d^2).

| parametrization | n | knows the corner | tau = 0.01, L2(Gamma) | tau = 0.01, H1(Gamma) | tau = 0.005, L2(Gamma) | tau = 0.005, H1(Gamma) |
| --- | --- | --- | --- | --- | --- | --- |
| sine network | 1947 | no | 10.2 / 8.56 / 9.12 / 8.06 (2 seeds, second value 8.45 to 8.68) | 6.52 / 3.25 / 0.25 / 0.47 (2 seeds, second value 3.09 to 3.40) | 12.2 / 12.0 / 13.1 / 11.0 | 5.42 / 4.97 / 0.30 / 0.67 |
| log-polar inputs, d >= 0.01, random start | 1869 | no | 8.13 / 5.97 / 5.71 / 5.68 | 5.73 / 1.62 / 0.07 / 0.28 | 6.59 / 6.34 / 6.34 / 5.81 | 3.04 / 2.45 / 0.07 / 0.55 |
| log-polar inputs, d >= 0.01 | 1869 | yes | 6.54 / 3.50 / 3.14 / 3.09 (2 seeds, second value 3.36 to 3.64) | 5.77 / 1.85 / 0.06 / 0.35 (2 seeds, second value 1.84 to 1.87) | 4.25 / 3.86 / 3.69 / 2.74 | 3.18 / 2.62 / 0.05 / 0.47 |
| log-polar inputs, d >= 0.003 | 1869 | yes | 5.97 / 2.28 / 2.24 / 1.79 | 5.76 / 1.74 / 0.03 / 0.22 | missing | missing |
| log-polar inputs, d free | 1869 | yes | missing | 6.46 / 3.33 / 0.15 / 1.49 | missing | missing |
| log-polar inputs, 3 centres, d = 0.1, 0.02, 0.004 at t = 0 | 1860 | yes | 5.77 / 1.65 / 1.36 / 1.03 | 5.69 / 1.58 / 0.04 / 0.31 | 3.04 / 2.44 / 1.51 / 0.98 | 2.68 / 2.00 / 0.07 / 0.25 |
| the same, random start | 1860 | no | 10.1 / 8.41 / 8.28 / 8.26 | 5.73 / 1.75 / 0.07 / 0.18 | missing | missing |
| 3 learned lenses | 1959 | yes | 6.11 / 2.63 / 2.39 / 2.18 | 5.70 / 1.53 / 0.04 / 0.24 | 3.58 / 3.12 / 2.56 / 2.10 | 2.70 / 2.02 / 0.05 / 0.22 |
| v = -grad psi | 1922 | no | 11.1 / 9.63 / 8.48 / 7.95 | 5.93 / 1.97 / 0.23 / 0.38 | missing | missing |
| 4 learned powers added | 1869 | yes | 6.71 / 3.77 / 2.78 / 1.92 | 7.08 / 4.36 / 0.14 / 0.68 | missing | missing |
| 3 refinement levels of Gaussians added | 1883 | yes | 13.0 / 11.8 / 12.5 / 11.5 | 6.21 / 2.72 / 0.19 / 1.79 | missing | missing |
| local basis functions, finer at x_i = 0 | 1863 | yes | 8.61 / 6.52 / 6.88 / 5.92 | 6.65 / 3.29 / 0.23 / 0.30 | missing | missing |
| local basis functions, uniform | 1863 | no | 9.00 / 7.00 / 6.98 / 5.60 | 7.09 / 4.43 / 0.27 / 0.49 | missing | missing |
| pretrained and free network | 1877 | yes | 10.1 / 8.54 / 2.66 / 1.03 | missing | missing | missing |
| sine network | 3363 | no | missing | missing | 8.65 / 8.46 / 9.16 / 8.22 | 2.59 / 1.84 / 0.12 / 0.23 |

Without the time step part H1(Gamma) is better in 13 of 14 pairs with tau = 0.01 (1.65 to 11.8 % with L2(Gamma), 1.53 to 4.43 % with H1(Gamma)) and in 6 of 6 pairs with tau = 0.005
(2.44 to 12.0 % with L2(Gamma), 1.84 to 4.97 % with H1(Gamma)). With H1(Gamma) the start of the centres hardly matters, with L2(Gamma) it does. A centre that starts at a random
point moves to the corner by itself while the pulse arrives there and stays within 0.01 of it (figure `plots/semilinear_centers`).

**Which norm of the boundary values measures the error**: with G(t) = int_0^t p ds on Gamma, |G|_{H^{1/2}(Gamma)} is a lower bound for the error of v up to the defect
in Omega (`corner.py`). `results/semilinear_traces.jsonl` (figure `plots/semilinear_traces`): error caused by the boundary values divided by |G(T)|_{H^{1/2}(Gamma)}: 0.99 to 1.07 (median 1.00) in the
runs with L2(Gamma), 1.01 to 5.42 (median 1.51) with H1(Gamma). Divided by the L2(Gamma) norm of G(T): 3.3 to 19.0, in the study above with eps = 1e-4
4.8 / 4.6 / 11.1 / 12.9 / 12.7 for tau = 0.04 to 0.0025: it grows and then stays, so these runs do not show that the error is unbounded relative to the L2(Gamma) norm.

Not useful: pretrained low-rank networks (`semilinear_pretrained.py`; 80 or 275 evolving parameters, old solver): 7 to 8 % with L2(Gamma) in two runs, above 100 % in all
others, both norms; refitting the stored states to the same function with a last layer that also represents time derivatives (defect 0.076 to 0.070).

## Results folders

- `results/*.jsonl`: runs with the sharp pulse (sigma = 0.125) and the square
  (`pulse_033`, `pulse_strong`: amplitude `a_max` = 0.33 and 0.6; `boundary_weight`: weight `beta`; `adaptive`,
  `adaptive_large`: partly frozen networks with 4251 and 7395 parameters; `evolve2000`: at most
  2000 evolving parameters, networks of three sizes). A key `note` marks run times that were corrected because the laptop was asleep
- `results/corner.jsonl`, `corner_extension.json` (norm of the harmonic extension from L2(Gamma)), `corner_network.jsonl`
  (uniform nodes), `corner_graded.jsonl` (half of the nodes concentrated at the corner, option `graded`): boundary norms at
  a corner. H1(Gamma) is better than L2(Gamma) only if the quadrature resolves the corner (3363 parameters, t = 1.2:
  2.8 % and 8.3 %; uniform nodes: 6.7 % and 6.1 %). The laptop was asleep for about 5820 s during the runs with 3363
  parameters and H1(Gamma)
- `results/corner_convergence.jsonl`, log in `results/logs`: the study of `corner_convergence.py` (N = 30 to 240 for eps =
  1e-2, 1e-3, 1e-4, and N = 480 for eps = 1e-4; the runs N = 240, eps = 1e-4 are in `corner_graded.jsonl`), plus two runs with
  915 parameters (width 16) from before the study was restricted to tau and eps. At t = 1.2, eps = 1e-4: L2(Gamma) levels off
  at about 8 % (as large as the error from the boundary values alone), H1(Gamma) reaches 1.7 % at N = 480. Several run times
  include sleep of the laptop (19 to 21 December 2026)
- `results/corner_convergence_full.jsonl`, logs `results/logs/corner_convergence_full_*.log`: the study `corner_convergence.py
  full` (started 21 December 2026, four processes), figure `plots/corner_convergence_full` (dotted: the usual solver);
  per-run figures `plots/corner_runs/*_GN40.png`. Stopped after three runs (L2(Gamma), eps = 1e-2 and 1e-3): too expensive
- `results/corner_convergence_gn5.jsonl`, logs `results/logs/corner_convergence_gn5_*.log`: the study `corner_convergence.py
  gn5` (at most 5 iterations, eps = 1e-5 and 1e-4; 21 December 2026, four processes, 14 to 24 s per step), figures
  `plots/corner_convergence_gn5` (dotted: the usual solver), `plots/corner_runs/*_GN5.png`. Error at t = 1.2, eps = 1e-4,
  N = 120/240/480: L2(Gamma) 8.8/6.7/6.9 % (usual solver 10.5/8.3/7.9 %), H1(Gamma) 5.2/2.0/1.6 % (usual solver
  5.6/2.8/1.7 %); time step alone 4.9/1.2/0.3 %. Most steps end at the limit of 5 iterations (79 to 100 %), except
  L2(Gamma), eps = 1e-4, N = 240 and 480 (31 % and 4 %). eps = 1e-5 fails at N = 480: L2(Gamma) blows up after t = 0.8
  (170 % at t = 1.2; L2(Gamma) N = 120 also jumps, from 8.2 % at t = 1.0 to 25.9 %), H1(Gamma) stops with NaN at step 399
  (LinAlgError or ValueError in the step after 1.8 s, without an iteration; defect about 0.06 before; cause not known, the
  parameters of the steps before were not kept); before that H1(Gamma) N = 480 has 0.45 % at t = 0.6 and 0.73 % at t = 0.8
  (eps = 1e-4: 1.29 % and 1.67 %). `plots/corner_convergence_gn5_t08`: the same plot at t = 0.8, where all runs still exist
- `results/corner_plateau.jsonl`, logs `results/logs/corner_plateau_*.log`: variants of the H1(Gamma) run N = 480,
  eps = 1e-4 up to t = 0.6 (`corner_plateau.py`). Error at t = 0.6: baseline 1.37 %, other nodes 1.66 %, twice the nodes
  2.09 %, width 40 (5163 parameters) 1.07 %, full Gauss-Newton (Jacobian renewed, up to 40 iterations and 40 rejections)
  1.08 %, eps = 1e-5 0.74 %, eps = 1e-5 with full Gauss-Newton 0.41 %; eps = 1e-6 diverges at t = 0.29. The plateau
  comes from the regularisation eps and the solver, not from the quadrature or the size of the network. The first try of
  width 40 failed in the initial fit (time limit, swapping) and is not in the file. `plots/corner_convergence_t06`: the
  convergence plot at t = 0.6 with these runs (stars: full Gauss-Newton)
- `results/semilinear_norms.jsonl` (figure `plots/semilinear_norms`): L2(Gamma) against H1(Gamma) for the semilinear equation
  without bumps (kappa = 2, sigma = 0.1, N = 240, eps = 1e-4, at most 2 Jacobians per step, before the option `split`). Error at
  t = 1.2, network without knowledge of the domain; the time step alone causes 1.6 %. Flat wall (180 degrees), width 32: 1.8 %
  with both norms (one seed). Corner of 270 degrees, three seeds: width 24: L2(Gamma) 7.2 to 9.9 %, H1(Gamma) 8.4 to 10.1 %;
  width 32: L2(Gamma) 7.7 to 7.9 %, H1(Gamma) 2.9 to 4.5 %. The wrong boundary values alone cause 6.7 to 8.8 % with
  L2(Gamma) and at most 0.7 % with H1(Gamma). So in these runs L2(Gamma) is worse at the corner once the
  network has width 32; with the later solver (`order` = 3, section above) H1(Gamma) is better with width 24, too. The file also holds runs with singular functions (`corner_terms` = 2, not in the figure): there L2(Gamma) is
  enough (width 24: 2.7 to 2.9 % against 5.2 to 6.0 %), but such a network has to know the domain
- `results/semilinear.jsonl` (figures `plots/semilinear_study`, `semilinear_effect`, `semilinear_solution`): 16 bumps of at
  most 1.5 % each in the wave speed (about 5 % where they overlap), one network for all of them, sigma = 0.15, T = 1; tested at
  27 vectors a (0, 16 Sobol points, 8 random corners of [-1, 1]^16, all +1, all -1). N = 100, no singular functions, worst error /
  rms over a: L2(Gamma) 7.0 / 5.2 % (width 32) and 9.0 / 6.4 % (width 40), H1(Gamma) with `split` 7.6 / 4.2 % (width 32,
  second seed 7.7 / 4.1 %) and 6.6 / 3.7 % (width 40; only all +1 and all -1 are above 5 %). Boundary values alone (a = 0): 4.2 to
  5.6 % with L2(Gamma), 0.2 to 0.4 % with H1(Gamma). H1(Gamma) without `split`: 8.6 / 4.6 %; eps = 3e-5 is worse (10.1 / 7.2 %).
  The runs with `corner_terms` = 2 and with a_max = 0.025 are earlier tests. The run times of width 40 with L2(Gamma) and of the
  second seed with H1(Gamma) (about 7000 s) include sleep of the laptop. With at most 1 % per bump, width 40 (figure
  `plots/semilinear_study_weak`): L2(Gamma) 7.8 / 6.4 % (all 27 vectors above 5 %), H1(Gamma) 5.1 / 3.1 % (all below 4.1 %
  except all +1); a run with N = 200 was stopped, so it is open whether all +1 gets below 5 %. For small a the error is about
  as large as the effect of the bumps
- `results/semilinear_m2_persist.jsonl`, logs `results/logs/semilinear_m2_*.log` (figure `plots/semilinear_m2_convergence`,
  one line per eps): two strong bumps (m = 2, a_max = 0.2, sigma = 0.15, T = 1, width 32, 3619 parameters, one seed), at most
  10 iterations and 2 Jacobians per step, `persist`. rms error over a at t = 1 in %, N = 25 / 50 / 100 / 200 / 400; time step
  alone 18.6 / 5.8 / 1.8 / 0.5 / 0.1:

  | eps | L2(Gamma) | H1(Gamma) |
  | --- | --- | --- |
  | 1e-3 | 21.1 / 11.4 / 11.7 / 13.7 / 16.4 | 23.1 / 9.9 / 10.7 / 13.1 / 17.3 |
  | 1e-4 | 24.2 / 8.2 / 6.3 / 8.1 / 9.7 | 23.8 / 12.4 / 8.3 / 9.6 / 13.3 |
  | 1e-5 | 28.5 / 12.1 / 6.4 / 6.9 / 8.8 | 24.8 / 11.4 / 9.7 / 11.6 / 14.3 |
  | 1e-6 | 25.8 / 8.5 / 6.1 / 6.8 / 8.1 | 25.1 / 13.1 / 10.3 / 11.9 / 13.4 |

  No convergence in tau below about 0.01. With H1(Gamma) the boundary values alone cause little of it (at most 0.8 % for
  N >= 100, a = 0), but the steps with eps <= 1e-5 end with large defects (0.2 to 0.4), so these runs do not compare the norms
  alone. The first run L2(Gamma), eps = 1e-6, N = 200 stopped with NaN at step 83 (its line is still in the file); the
  second one, with the corrected solver (see `persist`), counts. Run times from 04:40 to 05:15 are longer because of a third process.
  `results/semilinear_m2.jsonl`: six runs before `persist`. `results/semilinear_convergence.jsonl`: tau study without bumps,
  stopped after N = 30
- `results/semilinear_pilot.jsonl`: pilot runs with 8 bumps. `results/night_plan.md`: log of the decisions of 22 December 2026
- `results/wide_pulse`: earlier runs with sigma = 0.25. Their pulse was the lowest transversal mode across the leg; the
  current code has a pulse that is localized in both directions, so they cannot be repeated with it. The same holds for
  `results/sampling.jsonl` (sigma = 0.125, m = 2), whose kind `wave` was removed
- `results/old_solver`, `results/few_boundary_nodes`: runs from before two corrections, not used. Up to 18 December 2026,
  16:58, the solver sometimes stopped after a useless damped update and skipped a time step (largest defect above 1)
- `results/effort.jsonl` (`effort.py`), `results/convergence_grid_j2.jsonl`, `results/convergence_grid_j5.jsonl` (figures of the same names):
  networks with 1800 to 2200 parameters for the pulse at the corner, one seed. Fourier features on a grid (`input_networks.py`, 1875
  parameters) with 2 or 5 Jacobians per step, against the sine network with 3363 parameters of `corner_convergence_gn5`. 5 Jacobians:
  L2(Gamma) levels off at about 5 % (sine network: 7 %), H1(Gamma) at 3 to 4 % (1.6 to 2 %). L2(Gamma), eps = 1e-5, tau = 0.005 blows up. 2
  Jacobians: clearly worse for tau >= 0.02 and with H1(Gamma)
- Few parameters (figure `plots/few_parameters`), error at T = 1.2 without the time step part, tau = 0.005, linear equation. "Other
  pulses": other starting points and directions (`snapshots.py`), the test case and its neighbourhood are never used for training

  | parametrization | file | parameters that evolve | error in % |
  | --- | --- | --- | --- |
  | POD modes of 48 solutions for other pulses | `pod.py`, `results/pod.json` | 100 / 200 / 300 / 400 | 2.1 / 0.23 / 0.05 / 0.01 |
  | Dirichlet eigenfunctions of the Laplacian, no training | `eigenbasis.py` | 400 / 600 / 800 / 960 | 5.4 / 0.9 / 0.15 / 0.04 (max over t) |
  | nonlinear manifold z = E^T q + N(q) in the 300 POD coefficients | `manifold.py`, `results/manifold.jsonl` | 8 / 16 / 32 / 50 | 0.7 / 0.7 / 0.9 / 0.8 |

  The manifold has 2e5 to 4e5 frozen weights, trained on 1000 to 3000 solutions of the POD model. The table contains the best training for each n, and
  only n = 8 and 16 were trained with the optimizer Muon (option `muon`), so it does not show how the error depends on n. The training decides: n = 8
  1.8 % (Adam, width 256), 1.4 % (Adam, 384, 25000 steps), 0.7 % (Muon, 384, 20000 steps); n = 16 1.4, 0.9 (50000 steps: 0.8), 0.7 %. With N = 960 the total
  error is 0.7 % (n = 8) and 0.6 % (n = 16). A second seed of the first training: n = 16 1.55 %, n = 32 1.11 % total (first seed 1.57, 1.08 %). Muon: one seed. Six other
  pulses of the same family at T (Muon): 0.7 to 1.3 % (n = 8), 0.6 to 1.1 % (n = 16). Figure `plots/manifold_n8` (`manifold_plot.py`). Outside of the family it is useless (first training, up to 130 %, `results/manifold_outside.json`); the error of the initial
  fit shows this in advance. POD outside of the family (`pod_generalize.py`): 1 to 9 % with 200 modes, 41 % for another starting
  point. The eigenfunctions do not depend on the pulse, but on its width: 6.5 % (n = 600) for the width 0.08, and 2.4 % for all n if the pulse is
  cut off at the boundary. All of them satisfy p = 0 on Gamma, there is no boundary term and no comparison of L2(Gamma) and H1(Gamma).
  Not good enough: fixed Fourier modes with the defect of the paper (`reduced.py`, n = 1165: 12 % L2(Gamma), 37 % H1(Gamma)), POD modes of random
  superpositions (`universal.py`, n = 900: 11 to 39 %). `pretrained.py`, `pretrained_corner.py` (CoLoRA): training stopped, no time integration
  `results/small.jsonl` (`small.py`): networks with fewer than 1000 parameters without pretraining, stopped after two runs (about 21 and 26 %)
- `results/eigen_semilinear.json`, `results/pod_semilinear_36.json`: the same linear bases for the semilinear equation without bumps, total error at T
  relative to the solution at T, N = 240: eigenfunctions 5.5 / 4.4 / 3.7 % (n = 600 / 800 / 960), POD modes of 36 semilinear solutions 6.4 / 3.0 / 2.4 /
  2.1 % (n = 100 / 200 / 300 / 400)
- Parametrizations of 23 December that can violate p = 0 on Gamma, one run per case, error at t = 1.2 without the time step part, L2(Gamma) / H1(Gamma):
  - `eigen_neurons.py`: eigenfunctions of a larger square or disc alone (`results/eigen_neurons_linear.jsonl`, n = 1000, tau = 0.005: 21 / 45 % disc) and as
    additional neurons (`results/eigen_neurons.jsonl`, tau = 0.01: 915 + 1000 parameters 6.0 / 3.2 %, network with 1947 alone 7.8 / 4.0 %)
  - narrow Gaussian packets x polynomials of degree 2 fitted to the pulse: `packets_fit.py` (closed form integrals, at most 2 Jacobians, steps not converged) and
    `packets_sampled.py` (nodes only in Omega and on Gamma, `results/packets_sampled.jsonl`, tau = 0.01): round pulse 43 packets 6.5 / 8.0 %, 73 packets 7.2 / 1.8 %;
    pulse that travels towards the corner (`across` = 0.25) 57 packets 6.2 / 2.8 %, 77 packets 9.5 / 3.6 %. With L2(Gamma) the error is mostly v within 0.1 of
    the corner (`packets_parts.py`, figures `plots/packets_*`). `packets_convergence.py`: stopped after three runs
  - `shallow.py`: network with one hidden layer and the fields of the pretrained manifold as inputs (`results/shallow.jsonl`), 8 + 114 parameters, every step solved for q first:
    2.05 / 2.11 % (tau = 0.01), 0.78 / 0.77 % (0.005); q alone 2.31 %, 0.74 %. Without solving for q first the steps do not converge (width 32: 100 %)
- `results/scratch`: first tests
