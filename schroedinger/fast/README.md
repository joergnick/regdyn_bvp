# fast: the QR slit grid integrator, accelerated

Same scheme as `qr_integrator/` (92 packets x linear polynomials, rho 0.05, theta 1/2, GN 2, the same adaptive
tree quadrature, the same Gamma rows, the same eps^2/tau^2 regularization; `QR_GAMMA=value` for the
||u_1||_Gamma^2 variant). Only how the least-squares problem of each Gauss-Newton iteration is assembled and solved
changes:

    min_du || J du + r ||^2 + c || du + (w - w_n)/3 ||^2,   c = 3/2 eps^2/tau^2

| | qr_integrator | fast |
|---|---|---|
| volume Jacobian | `jax.jacfwd` of u, Delta u, u_x, u_y (18 real tangents, 4 fields) | analytic: 10 complex directions of (u - u_n)/tau - i theta Delta u per packet, written directly |
| linear algebra | streaming Householder QR of the 2m x 1656 real rows (JAX) | Gram matrix of the m x 920 complex directions from real products (Accelerate), mapped to 1656 x 1656, Jacobi-scaled Cholesky |
| accuracy | backward stable | one step of corrected semi-normal equations (residual from the rows): same du as QR to 1e-14 .. 1e-10 |

One Gauss-Newton update on stored frames of the QR study (M4, machine otherwise idle; `check_fast.py`):

| frame | nodes | QR | fast | speed-up | rel. difference of du |
|---|---|---|---|---|---|
| eps = 1, N = 640, t = 0.35 | 13,600 | 2.6 s | 0.32 s | 8x | 1.4e-14 |
| eps = 2^-10, N = 640, t = 0.20 | 35,400 | 6.2 s | 0.63 s | 10x | 6.9e-12 |
| eps = 2^-10, N = 640, t = 0.35 | 114,400 | 19 s | 1.8 s | 10.5x | 1.3e-10 |
| ||u||_Gamma^2, eps = 2^-10, N = 640, t = 0.30 | ~74,000 | | | | 4.1e-11 |

The quadrature itself is 5e-7 .. 5e-6 (relative, in du) from a 4x finer reference, i.e. the fast update agrees
with the QR update 1e4 .. 1e8 times more closely than either agrees with the exact integrals.

Over whole trajectories (one update at every stored frame, idle machine, `bench_trajectory.py`): eps = 2^-10,
N = 640: QR 59.5 s, fast 7.1 s (**8.4x**, per frame 7.3-9.7x); eps = 1, N = 640: 20.8 s vs 2.6 s (**7.9x**).

## Validation: full runs against the QR study

Nine complete runs (`compare.py`, figure `results/validation_overlay.pdf`: the two QR convergence plots with the
fast runs as red crosses). Relative difference of the error ||u_n - u(t_n)|| to the QR run:

| variant | eps | N | max over t <= 0.3 | at T = 0.4 | error at T (fast / QR) |
|---|---|---|---|---|---|
| original | 2^0 | 640 | 6e-15 | 2e-15 | 0.826416 / 0.826416 |
| original | 2^-4 | 24 | 7e-14 | 0 | 0.526949 / 0.526949 |
| original | 2^-6 | 320 | 1e-13 | 8e-14 | 0.221496 / 0.221496 |
| original | 2^-8 | 40 | 9e-10 | (both blow up after t = 0.35, 1e-6 apart at 0.35) | blew up / blew up |
| original | 2^-10 | 160 | 2e-10 | 3e-8 | 0.074343 / 0.074343 |
| original | 2^-10 | 640 | 1e-11 | 2e-6 | 0.075968 / 0.075968 |
| ||u||_Gamma^2 | 2^-8 | 8 | 7e-10 | 9e-9 | 5.180297 / 5.180297 |
| ||u||_Gamma^2 | 2^-8 | 40 | 4e-12 | 3e-12 | 0.543615 / 0.543615 |
| ||u||_Gamma^2 | 2^-10 | 640 | 2e-12 | 4e-15 | 0.268425 / 0.268425 |

The late-time growth at small eps (eps = 2^-10, N = 640: 1e-11 at t = 0.3 -> 2e-6 at T) is the amplification of
rounding-level per-step differences by the dynamics, see the refinement below; without the refinement the
difference at T was 4.8e-4 (eps = 2^-10, N = 160; now 3e-8).

Wall times of these runs (3 at a time) against the QR study (4 at a time): 5.4-11.5x; both shared the machine, so
the idle per-update numbers above are the fair comparison. Concurrent fast runs compete for the M4 matrix unit and
memory bandwidth, so running several at once gains less than for the QR code.

## The pieces

* **Analytic directions.** P = c0 + c1 eta + c2 xi, so d(P e^phi)/dtheta = Q e^phi with Q a small polynomial times
  P (or a basis function), and Delta(Q e^phi) = (Q_xx + Q_yy + 2 grad Q . grad phi + Q (|grad phi|^2 + Delta phi))
  e^phi. The 18 real parameters per packet are real or imaginary multiples of 10 complex directions (a -> 2a d/dalpha,
  g -> i d/dalpha, Re/Im of p, zeta, c -> 1, i). The rows J_d = E (Q_d (1/tau - i theta L0) - i theta (Q_xx + Q_yy +
  2 grad Q . f)) are written directly as one array (writing u- and Delta u-directions separately and combining
  them was 2.1-2.6x slower). Checked against jacfwd: 1e-15. Row assembly: 3.6 s -> 0.66 s at 114k nodes.
* **Gram of the directions.** G = Re(C^H H C), H = Jd^H Jd (920 x 920), C block diagonal (10 x 18 per packet,
  applied block by block with batched products). H from real products (Accelerate's complex products are 2-3x
  slower): Re H = A^T A + B^T B (symmetric, numpy uses syrk), Im H = X - X^T, X = A^T B, Jd = A + i B, A and B
  returned by JAX as separate contiguous arrays. 1.6x fewer flops than the real 2m x 1656 rows, ~400 GFLOP/s on the
  M4 matrix unit. Linear algebra: 15 s (TSQR) -> 1.1 s at 114k nodes.
* **Semi-normal refinement.** Normal equations alone lose cond(J)^2 u: ~1e-8 relative in du per update. At small
  eps the late-time dynamics (t > 0.25) amplify per-step perturbations by ~1e4: a prototype without refinement ended
  4.8e-4 (relative) from the QR run at T = 0.4 (eps = 2^-10, N = 160), growing like 1e-8 (t = 0.25), 2e-7, 2.5e-5,
  4.8e-4 (t = 0.4); the QR-vs-Cholesky runs of qr_integrator show the same growth. One step with the least-squares
  residual from the rows (kept in memory up to FAST_STORE_GB = 3, else recomputed), solved with the same Cholesky
  factor, brings du to the QR level (2e-8 -> 1.3e-10 at the hardest frame; a second step changes nothing: QR's own
  rounding). Cost: ~0.1 s at 114k nodes.
* Chunks of 4096 nodes, the rest in chunks of 1024 (little padding, two compiled shapes).

## Tried and dropped (scripts kept)

* Coarser quadrature (fewer nodes): every coarser rule tried is 50-3000x less accurate than the current one
  (`quad_study.py`). The node count stays.
* Block sparsity / packet locality: 30-50% of the packet blocks per row are non-negligible; per Morton-ordered chunk
  60-80 of 92 packets at a safe cutoff (e^-30 .. e^-40): Gram cost 0.45-0.75 of dense (`sparsity_probe.py`,
  `locality_probe.py`).
* Separable exponentials on the 10 x 10 tensor cells (2p instead of p^2 exponentials): identical rows, but 1.3-1.6x
  slower; the exponentials are not the bottleneck (the complex arithmetic of the directions is). XLA handles complex
  arithmetic as fast as hand-split real arithmetic. Sub-chunking (lax.map) slower.
* Overlapping the JAX row assembly (CPU cores) with the Gram products (matrix unit) in a second thread: no gain.
* Lagged preconditioner (Cholesky factor of an earlier Gauss-Newton point, preconditioned CGLS with the kept rows):
  already one update later the start is 5e3 (relative) off and 40 iterations do not reach 1e-10: the normal
  equations are too ill-conditioned (c ~ 3.7 at eps = 2^-10, N = 640) for an outdated factor (`pcg_probe.py`).
* Reusing Jacobians between Gauss-Newton iterations: the GN ratio is 0.2-0.5 (2 iterations are far from converged),
  so the result depends on the exact iterates: excluded by the no-accuracy-loss requirement.

## Files

* `fast_scheme.py`: the step (drop-in for `qr_scheme.make_step`); `run_fast.py eps N`: one run (results in
  `results/`); `pool.sh todo`: worker of a job list (`ENV... eps N` lines)
* `check_fast.py eps N k...`: analytic Jacobian vs jacfwd and du vs the QR update on stored frames, with times
* `compare.py`: the validation runs against the QR runs (errors at every frame)
* measurements: `time_parts.py`, `profile_*.py`, `bench_*.py`, `quad_study.py`, `sparsity_probe.py`,
  `locality_probe.py`, `pcg_probe.py`
