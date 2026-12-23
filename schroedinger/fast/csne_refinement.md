# Normal equations with one corrected-semi-normal-equation step (CSNE)

How to solve a tall linear least-squares problem at the cost of the normal equations but with the accuracy of
Householder QR. Self-contained reference implementation and test: `csne.py` (run it to reproduce the table below).

## When to use it

Use it for a problem

    min_x ||A x - b||_2^2   (+ optional c ||x - x_ref||^2),    A real, m x n, m >> n,

where:

* forming A^T A (one matrix product, O(m n^2), fast BLAS-3) is much cheaper than a QR of A, which is the usual
  situation when A is tall and its rows are generated in chunks (quadrature points, samples, time steps);
* plain normal equations are not accurate enough;
* the column-scaled condition number kappa of A (the condition number of A D, with D making the columns unit length)
  is at most about 1e7 in double precision.

If kappa is around 1e8 or more, the method breaks down (see the table) and you need QR.

## The idea

**Why plain normal equations lose accuracy.** They form G = A^T A in floating point and solve G x = A^T b by
Cholesky. Rounding while forming G already perturbs it by about u ||A||^2 (u = 1.1e-16). That gives a solution
error of about u kappa^2. Householder QR works on A itself and reaches about u kappa (plus a term proportional to the
least-squares residual, which QR has too).

**The correction.** Let x0 be the normal-equation solution and x* the exact one. The error e = x* - x0 satisfies,
exactly,

    A^T A e = A^T (b - A x0).

Compute the right-hand side **from the rows**: first the least-squares residual s = b - A x0, then g = A^T s. This
quantity has only ordinary matrix-vector rounding, without the u ||A||^2 error built into G. Solve G e ~ g with the
Cholesky factor you already have, and set x1 = x0 + e. The solve uses the inexact G, so the correction itself is off
by a relative u kappa^2. Each step therefore shrinks the error by about u kappa^2: one step is enough for
kappa < ~1e6, two for ~1e7, and it stops converging near kappa ~ 1e8 (u kappa^2 ~ 1).

This is fixed-precision iterative refinement applied to the least-squares residual. With R taken from a QR of A
instead of a Cholesky of A^T A, the same correction is known as the corrected semi-normal equations (Bjorck,
*Numerical Methods for Least Squares Problems*, SIAM 1996, Ch. 2).

**The trap.** Computing the residual as h - G x (with h = A^T b) instead of A^T (b - A x) is algebraically the same
but gains nothing, because it reuses the rounded G. The rows must enter the residual directly.

## Algorithm

1. **Pass 1 over the row chunks (A_k, b_k):** accumulate G += A_k^T A_k and h += A_k^T b_k. Add the regularization,
   if any: G += c I, h += c x_ref. If memory allows, keep the chunks.
2. **Jacobi scaling:** d = diag(G)^(-1/2). Cholesky-factor D G D, which has a unit diagonal. This prevents failures
   and accuracy loss when column norms differ by orders of magnitude; the kappa that matters is then the
   column-scaled one.
3. **First solution:** x = D (D G D)^(-1) D h.
4. **Refinement, 1 or 2 times:** accumulate g = sum_k A_k^T (b_k - A_k x) over the chunks (kept, or regenerated
   identically), plus c (x_ref - x) for the regularization rows. Then dx = D (D G D)^(-1) D g and x += dx.

Cost of one refinement step: one pass with two matrix-vector products per chunk, O(m n), plus two triangular
solves, O(n^2). That is negligible next to forming G, O(m n^2). No new Gram matrix and no new factorization.

## Reference implementation

```python
import numpy as np
import scipy.linalg as sl


def csne_solve(make_chunks, n, c=0.0, x_ref=None, refine=1, keep=True):
    """min_x ||A x - b||^2 + c ||x - x_ref||^2, rows of (A, b) from make_chunks() as (A_k, b_k) real chunks.

    keep=False: make_chunks() is called again for every refinement step and must then yield exactly the same rows.
    """
    x_ref = np.zeros(n) if x_ref is None else np.asarray(x_ref, float)
    G, h, kept = np.zeros((n, n)), np.zeros(n), []
    for A, b in make_chunks():                      # pass 1: Gram matrix and right-hand side
        G += A.T @ A                                # numpy uses syrk for X.T @ X
        h += A.T @ b
        if keep:
            kept.append((A, b))
    if c:
        G[np.diag_indices(n)] += c
        h += c * x_ref
    diag = np.diag(G)
    if np.any(diag <= 0):
        raise np.linalg.LinAlgError("zero column and no regularization: G singular")
    d = 1 / np.sqrt(diag)                           # Jacobi scaling
    factor = sl.cho_factor(G * d[:, None] * d[None, :], lower=True, check_finite=False)

    def solve(v):
        return d * sl.cho_solve(factor, d * v, check_finite=False)

    x = solve(h)                                    # plain normal equations
    for _ in range(refine):                         # CSNE steps
        g = np.zeros(n)
        for A, b in (kept if keep else make_chunks()):
            g += A.T @ (b - A @ x)                  # residual FROM THE ROWS (not h - G @ x)
        if c:
            g += c * (x_ref - x)                    # the regularization rows sqrt(c) I, rhs sqrt(c) x_ref
        x = x + solve(g)
    return x
```

**Complex rows, real unknowns** (e.g. a complex residual r(x) of real parameters): the real problem has rows
[Re J; Im J] and right-hand side [Re r; Im r], so G = Re(J^H J), A^T b = Re(J^H r) and the refinement residual is
Re(J^H (r - J x)). Either stack real and imaginary parts per chunk (`csne_solve_complex_rows` in `csne.py`), or keep
complex chunks and take the real part of each accumulated product.

**Failure handling.** If Cholesky of the scaled G fails (`LinAlgError`), u kappa^2 > 1: fall back to a QR of the
stacked rows. If you need a cheap check that the refinement converged, compare the relative size of the last
correction ||dx|| / ||x|| with the target accuracy: it should drop by roughly u kappa^2 per step. In the test below
it goes 3e-9, 2e-13, 1e-13 for kappa = 1e4 (converged after one step), 1e-3, 2e-6, 8e-8 for kappa = 1e7, but only
2e-1, 2e-2, 4e-3 for kappa = 1e8 (not converging usefully).

## Measured accuracy

From `python csne.py`: synthetic A with 60,000 x 400 rows and columns spread over 4 orders of magnitude, a residual
orthogonal to range(A), so the exact solution x_true is known. The table gives the relative error ||x - x_true|| /
||x_true||.

| kappa (column-scaled) | Householder QR | normal equations | NE + 1 CSNE step | NE + 2 steps |
|---|---|---|---|---|
| 1e4 | 7e-13 | 3e-9 | 1e-13 | 1e-13 |
| 1e6 | 2e-9 | 1e-5 | 1e-9 | 6e-10 |
| 1e7 | 1e-7 | 1e-3 | 2e-6 | 5e-8 |
| 1e8 | 2e-5 | 2e-1 | 2e-2 | 3e-3 (3 steps: 7e-4) |
| 1e9 | 1e-3 | Cholesky fails | | |

Up to kappa ~ 1e6 one step reaches QR accuracy (at 1e4 it is even more accurate than QR). At 1e7 it needs two
steps. At 1e8 it no longer reaches QR. (The digits vary somewhat between runs because threaded BLAS sums in a
varying order; the orders of magnitude do not.)

## Practical notes

* **Rows identical in both passes.** If the chunks are regenerated instead of kept, they must be bit-for-bit
  reproducible (same nodes, same order, same code path). A different row set makes the refinement solve a
  different problem.
* **Memory.** Keeping the chunks costs m n numbers (complex rows: twice that). In the slit scheme, rows are kept up
  to 3 GB per run and regenerated beyond that; regenerating costs one more assembly pass.
* **Where the time goes.** The method is worthwhile because forming A^T A runs at near-peak BLAS-3 speed (Apple
  Accelerate: ~400 GFLOP/s on an M4 here), while in this project a streamed Householder QR of the same rows took
  15 s against 1.1 s for Gram + Cholesky + refinement (114k quadrature nodes, 1656 unknowns).
* **Why accuracy at roundoff level can matter.** In a time-stepping or Gauss-Newton code with sensitive dynamics,
  per-step differences get amplified. In the slit scheme here (kappa ~ 1e4), plain normal equations left a 1e-8
  relative difference per update; the dynamics amplified that to 4.8e-4 in the final error. With one CSNE step the
  per-update difference to QR is 1e-10 .. 1e-14 and the final error agrees with the QR run to 3e-8.

## In this project

`fast_scheme.py`: `normal_equations` (pass 1, keeps the row chunks), `factor` / `solve_with` (Jacobi-scaled
Cholesky), `ls_gradient` (the residual from the rows, including the Gamma rows), and the loop
`for _ in range(FAST_REFINE)` in `gauss_newton_update` (default 1 step).
