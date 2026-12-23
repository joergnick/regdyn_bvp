# boundary_norm: is the L2 trace norm on Gamma enough?

**Question.** Every scheme here has the boundary term ("diff" variant, homogeneous Dirichlet)

    || (u - u_n)/tau ||_Gamma^2  =  BETA || . ||^2_L2(Gamma)  +  ALPHA || d_tan . ||^2_L2(Gamma)

and the paper and the slit studies use BETA = ALPHA = 1. Does dropping the H1 seminorm (ALPHA = 0, L2 trace only)
lose anything, or are there examples where it helps?

Measured:
* the L2(Omega) error at T;
* the boundary error ||u||_L2(Gamma) and ||d_tan u||_L2(Gamma) (the exact solution vanishes on Gamma);
* robustness (blow-ups, Gauss-Newton ratios).

Nothing outside this folder was changed. `run_slit.py` wraps the Gamma rows of `../qr_integrator/qr_scheme.py`
inside its own process, and `halfplane.py` is a new, independent code.

## Answer in short

* **The L2 trace is enough, everywhere we looked.** No example shows a systematic advantage of the H1 term in the
  L2(Omega) error at fine time steps.
* **Slit (Schroedinger, the paper's experiment).**
  * The H1 term is *harmful* at small eps. At eps = 2^-10 the error at T is roughly halved without it:
    0.069 vs 0.167 at N = 80, 0.037 vs 0.076 at N = 320, 0.031 vs 0.076 at N = 640. At eps = 2^-6 it is
    0.14 - 0.15 vs 0.22 - 0.23.
  * At eps = 1 the two agree within 2 %.
  * The effect is monotone in ALPHA (0, 0.001, 0.1, 1, 10 -> 0.069, 0.070, 0.119, 0.167, 0.272), and ALPHA = 0.001
    changes the error by only 2 %, so it is systematic, not chaotic sensitivity.
* **Half-plane (a flat wall, exact solution).**
  * Schroedinger: at fine N the L2(Omega) errors agree within 4 % for the pulses that reach the wall from a
    distance (S0, S2, S4). For the steep data at the wall (SN) the L2 trace is better by 15 - 20 % (ALPHA = 10:
    60 % worse at N = 320). The H1 term helps by 10 - 20 % only at coarse N for SN, and at the eps floor
    (eps = 2^-4).
  * Heat: the L2 trace is as good or better (up to 20 % at the eps floor), as expected from the smoothing.
* **What the H1 term does buy is a smaller boundary error.** ||u||_Gamma is mostly 2 - 5x smaller (only 1.3x on
  the slit at eps = 2^-10) and ||d_tan u||_Gamma 3 - 10x smaller. If the trace itself matters (fluxes, boundary values as output), that is the reason to keep it;
  for the L2 error in the domain it is not needed.
* **The reason (per time step).** The boundary part of a step error is a boundary layer of the step operator
  1/tau - i theta Delta (or 1/tau - theta Delta). Its L2(Omega) norm is bounded by the L2(Gamma) norm of its trace,
  uniformly in the tangential frequency: high frequencies are damped even more (see below). The H1 seminorm only
  adds a (frequency-weighted) penalty on Gamma. On the slit, that costs volume accuracy at small eps. Making the L2
  part heavier instead (BETA = 17) costs much less, and nearly nothing at fine N.

## Why the L2 trace should be enough (one time step)

Take one step with the step operator A = 1/tau - i theta Delta (Schroedinger) or A = 1/tau - theta Delta (heat).
Split its error e into two parts:
* e_0 with zero trace. For it, Re <A v, v> = ||v||^2 / tau, so ||e_0|| <= tau ||A e_0||.
* e_g with A e_g = 0 and trace tau g, where g is the boundary residual of the "diff" term.

For a tangential frequency xi, e_g = tau g^(xi) exp(-lambda x) with

    lambda^2 = xi^2 - i/(theta tau)  (Schroedinger),   lambda^2 = xi^2 + 1/(theta tau)  (heat),
    Re lambda >= max(|xi|, (2 theta tau)^(-1/2)).

Therefore

    ||e_g||_L2(Omega) <= tau |g^(xi)| / sqrt(2 Re lambda) <= tau (theta tau / 2)^(1/4) ||g||_L2(Gamma).

This bound holds uniformly in xi, and high tangential frequencies are damped even more (by |xi|^(-1/2)). So per step
the L2 trace controls the L2(Omega) error, for Schroedinger as well as for heat. An H1 (or H^1/2) trace would be
needed for the gradient or the normal flux, not for the L2 error. The H1 seminorm then only adds weight to the
boundary rows.

For a flat wall there is one more argument for Schroedinger. A tangential momentum k_y is a Galilean transform: it
leaves the PDE, the Dirichlet condition and the L2 trace unchanged. The H1 seminorm instead weights boundary errors
of such a pulse by about 1 + ALPHA k_y^2. Case S4 below tests exactly this. With ALPHA = 0, BETA = 17 = 1 + 16 (the
same weight without derivatives), S4 at eps = 2^-10, N = 40 lies between L2 and L2 + H1: 0.289 (L2), 0.262 (17 L2),
0.250 (L2 + H1).

## Experiments

**1. The slit.** This is the paper's experiment (`run_slit.py`, fast step of `../fast`):
* 92 Gaussian packets times linear polynomials, rho 0.05, GN 2, T = 0.4;
* reference: the FD solution, as in `../qr_integrator`;
* ALPHA = 1 are the existing QR runs (the fast step agrees with them to 1e-8 .. 1e-15);
* ALPHA in {0, 0.001, 0.1, 10}, BETA in {0.1, 17}, and ALPHA = 1 on the faces with 0 on the wall ends (the two
  segments at the opening that meet the faces in the corners), and the reverse.

**2. A flat wall** (`halfplane.py`). Omega = {x > 0} with the exact solution by the method of images. The ansatz is
the same as on the slit (packets times linear polynomials, all 18 parameters free), and so is the scheme. The packets
are 9 fitted to u_0 plus a checkerboard grid in front of the wall with the incoming and the reflected momentum.
Quadrature is composite Gauss-Legendre with 8 x 8 points on cells of 0.5 (a check on 0.25-cells with 6 x 6 points
changed the errors by < 1e-3 relative); errors are evaluated on an independent rule 4x finer.
* S0: Schroedinger, a pulse hitting the wall head-on (q = (2, 0), sigma 0.7, k = (-4, 0), T = 0.4).
* S2, S4: the same with tangential momentum k_y = 2, 4 (Galilean transforms of S0).
* SN: a narrow pulse starting next to the wall (q = (0.7, 0), sigma 0.35, k = (-4, 0), T = 0.2). The data are
  steep at Gamma (u_0 there is e^-2 of its maximum before the mirror term): a boundary layer from t = 0.
* HN: heat, implicit Euler, a narrow bump next to the wall (q = (0.6, 0), sigma 0.3, T = 0.2).
* H4: heat with a tangential oscillation e^{4iy} (T = 0.1).

## Results: slit

Error at T = 0.4 (relative L2 against the FD reference, including mass outside the FD box):

| eps | N | L2 (ALPHA = 0) | L2 + H1 (ALPHA = 1) | L2 + 10 H1 |
|---|---|---|---|---|
| 2^0 | 8 | 1.66 | 1.66 |  |
| 2^0 | 24 | 0.755 | 0.772 | 0.775 |
| 2^0 | 80 | 0.786 | 0.799 | 0.798 |
| 2^0 | 320 | 0.81 | 0.822 |  |
| 2^-6 | 8 | 2.9 | 3.1 |  |
| 2^-6 | 24 | 1.08 | 1.89 | 0.792 |
| 2^-6 | 80 | 0.142 | 0.234 | 0.258 |
| 2^-6 | 320 | 0.148 | 0.221 | 0.237 |
| 2^-10 | 8 | blow-up | blow-up |  |
| 2^-10 | 24 | blow-up | blow-up | blow-up |
| 2^-10 | 80 | 0.0685 | 0.167 | 0.272 |
| 2^-10 | 320 | 0.0367 | 0.0762 | 0.0843 |
| 2^-10 | 640 | 0.031 | 0.076 |  |

Error at T for all variants at N = 80 (the dependence on the H1 weight is smooth: ALPHA = 0.001 is within 2 % of 0):

| trace norm | eps = 2^-6 | eps = 2^-10 | eps = 2^-10, N = 320 | ||u||_Gamma, ||d_tan u||_Gamma at T (2^-10) |
|---|---|---|---|---|
| L2 | 0.142 | 0.0685 | 0.0367 | 0.034, 0.747 |
| L2 + 0.001 H1 |  | 0.0696 |  | 0.023, 0.789 |
| L2 + 0.1 H1 | 0.194 | 0.119 | 0.0737 | 0.037, 0.219 |
| L2 + H1 | 0.234 | 0.167 | 0.0762 | 0.027, 0.159 |
| L2 + 10 H1 | 0.258 | 0.272 | 0.0843 | 0.041, 0.157 |
| 0.1 L2 | 0.216 | 0.171 |  | 0.118, 1.287 |
| 17 L2 | 0.161 | 0.118 | 0.0396 | 0.064, 0.768 |
| L2 + H1 on the faces only | 0.197 | 0.209 |  | 0.053, 0.682 |
| L2 + H1 on the wall ends only |  | 0.154 |  | 0.033, 0.249 |

![slit](results/slit_trace_norm.png)

* At eps = 1 all variants agree within 2 %: the error is the eps-regularization floor.
* At small eps the variants agree until the pulse reaches the walls (t ~ 0.25). After that, the error grows more
  slowly the less weight the H1 seminorm has.
* The H1 term does what it is built for, and makes the trace on Gamma smaller. At eps = 2^-10, N = 80:
  ||d_tan u||_Gamma at T is 0.75 (L2) vs 0.16 (L2 + H1); ||u||_Gamma is 0.034 vs 0.027. At eps = 2^-6 the H1 term
  makes ||u||_Gamma 4x and ||d_tan u||_Gamma 10x smaller. Those boundary errors are small next to the L2(Omega) error
  (0.07 - 0.25).
* It is not the corners. Putting the H1 term only on the faces, or only on the short wall ends, costs about as much
  as having it everywhere.
* It is the derivative term, not the extra weight. 17 L2 (about the weight the H1 term adds for |k| ~ 4) costs
  half as much as L2 + H1 at N = 80, and almost nothing at N = 320 (0.040 vs 0.037). Even 0.1 H1 doubles the error
  at N = 320 (0.074). A weaker L2 boundary (0.1 L2) is also worse than L2.
* Robustness: the same (eps, N) blow up for every variant (eps = 2^-10 with N <= 24). No variant blew up where
  ALPHA = 1 did not, or the other way round.

## Results: flat wall

Relative L2(Omega) error at T for L2 / L2 + H1 (/ L2 + 10 H1), eps = 2^-10. All tables, including eps = 2^-4, the
boundary errors and the coarse-N blow-ups, are in [results/summary.md](results/summary.md); plots in
`results/halfplane_<case>.png`.

| case | N | L2 | L2 + H1 | L2 + 10 H1 | 17 L2 |
|---|---|---|---|---|---|
| S0 | 40 | 0.0653 | 0.0559 |  |  |
| S0 | 80 | 0.0166 | 0.0174 | 0.0179 |  |
| S0 | 160 | 0.00765 | 0.0077 |  |  |
| S2 | 80 | 0.0259 | 0.0257 |  |  |
| S2 | 160 | 0.0096 | 0.00923 |  |  |
| S4 | 40 | 0.289 | 0.25 | 0.251 | 0.262 |
| S4 | 80 | 0.0651 | 0.065 | 0.0649 | 0.0654 |
| S4 | 160 | 0.0154 | 0.0156 |  |  |
| SN | 40 | 0.125 | 0.11 | 0.121 |  |
| SN | 80 | 0.037 | 0.0303 | 0.029 |  |
| SN | 160 | 0.0158 | 0.0175 | 0.0183 |  |
| SN | 320 | 0.00758 | 0.00915 | 0.0121 |  |
| SN | 640 | 0.0067 | 0.00785 |  |  |
| HN | 40 | 0.0168 | 0.0166 | 0.0166 |  |
| HN | 80 | 0.00817 | 0.00813 | 0.00814 |  |
| HN | 160 | 0.00407 | 0.00406 |  |  |
| HN | 320 | 0.0021 | 0.00205 | 0.00207 |  |
| H4 | 40 | 0.0163 | 0.0165 | 0.0166 |  |
| H4 | 80 | 0.00837 | 0.00851 | 0.00853 |  |
| H4 | 160 | 0.00448 | 0.00462 | 0.0047 |  |
| H4 | 320 | 0.00278 | 0.0029 | 0.003 |  |

* Schroedinger at fine N: the same error for both norms when the pulse comes from a distance (N = 160: S0 0.0077 /
  0.0077, S2 0.0096 / 0.0092, S4 0.0154 / 0.0156). With the steep data SN the L2 trace is better: 0.0076 / 0.0092 /
  0.0121 (ALPHA = 0 / 1 / 10) at N = 320, 0.0067 / 0.0079 at N = 640.
* The only advantages of the H1 term in the domain error are small, and they come in two places. One is coarse N for
  the steep data SN (N = 40 - 80: 0.037 vs 0.030, ALPHA = 10: 0.029). The other is the eps floor of SN at
  eps = 2^-4 (0.234 vs 0.212 at N = 160). Neither persists at fine N with small eps.
* Heat: the L2 trace is as good or better. H4 at eps = 2^-4 (the floor): 0.060 / 0.064 / 0.073. At eps = 2^-10 the
  variants are within 5 %. The H1 term reduces ||u||_Gamma by 2 - 6x and ||d_y u||_Gamma by 5 - 8x (ALPHA = 1;
  up to 15x with ALPHA = 10), but that
  doesn't reach the domain: the heat flow smooths it out (the expected outcome).
* Robustness: the same coarse (eps, N) blow up for both norms.

## Caveats

* Only the "diff" boundary term is tested. In it the boundary values at T are the sum of all per-step boundary
  residuals, so ||u||_Gamma at T reflects the whole trajectory, not only the weight.
* GN 2 iterations as in the study (GN ratios 0.3 - 0.9: not converged); the comparison is between schemes, not
  between exact minimizers.
* Slit at small eps: the late dynamics amplify per-step differences. ALPHA = 0.001 changes the result by 2 % and the
  trend in ALPHA is monotone over 4 orders of magnitude and both small eps, so the differences are systematic. Their
  exact size at one (eps, N) should still not be over-read.
* Errors in H1(Omega) or of the normal flux were not measured. For those, theory suggests the H1 / H^1/2 trace does
  matter.

## Files

* `run_slit.py` (env BN_ALPHA, BN_BETA, BN_ALPHA_ENDS) and `pool.sh todo` (job list): slit runs; `compare_slit.py`,
  `slit_boundary.py` (boundary norms from the cached frames), `plot_slit.py`.
* `halfplane.py CASE eps N ALPHA BETA` and `hp_pool.sh` / `hp_pool2.sh` (2 threads per run): the flat wall;
  `plot_halfplane.py`.
* `summary.py`: all tables -> `results/summary.md`; `watchdog.sh`: the overnight monitor.
* `results/`: jsonl results, logs, plots; slit frames in `~/.cache/regdyn_bvp` (setup name with `_galpha...`),
  half-plane frames in `results/frames`.

