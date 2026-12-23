"""Normal equations with corrected-semi-normal-equation refinement (CSNE) for tall least-squares problems.

Solves  min_x ||A x - b||^2 + c ||x - x_ref||^2  for a tall A (m >> n) whose rows are produced in chunks, with
the cost of the normal equations (one pass forming A^T A, one Cholesky) and the accuracy of a Householder QR.
See csne_refinement.md for the method. Run this file for a self-test against QR on an ill-conditioned problem.
"""
import numpy as np
import scipy.linalg as sl


def csne_solve(make_chunks, n, c=0.0, x_ref=None, refine=1, keep=True, return_info=False):
    """Least-squares solution by normal equations + `refine` CSNE steps.

    make_chunks: callable returning an iterable of (A_k, b_k), A_k real (m_k, n), b_k real (m_k,). The stacked
        rows are the least-squares problem. If keep=False it is called again for every refinement step and must
        then produce exactly the same rows (deterministic).
    c, x_ref: optional Tikhonov / proximal term c ||x - x_ref||^2 (rows sqrt(c) I, right-hand side sqrt(c) x_ref).
    keep: keep the chunks of the first pass in memory for the refinement (else regenerate them).
    """
    x_ref = np.zeros(n) if x_ref is None else np.asarray(x_ref, float)
    G = np.zeros((n, n))
    h = np.zeros(n)
    kept = []
    for A, b in make_chunks():  # pass 1: Gram matrix and right-hand side
        G += A.T @ A
        h += A.T @ b
        if keep:
            kept.append((A, b))
    if c:
        G[np.diag_indices(n)] += c
        h += c * x_ref
    # Jacobi scaling (unit diagonal) before Cholesky: columns of very different size do not spoil the factorization
    diag = np.diag(G)
    if np.any(diag <= 0):
        raise np.linalg.LinAlgError("zero column without regularization: G is singular")
    d = 1 / np.sqrt(diag)
    factor = sl.cho_factor(G * d[:, None] * d[None, :], lower=True, check_finite=False)

    def solve(v):
        return d * sl.cho_solve(factor, d * v, check_finite=False)

    x = solve(h)
    corrections = []
    for _ in range(refine):
        # the least-squares residual b - A x FROM THE ROWS (not h - G x: that would reuse the rounded Gram matrix
        # and gain nothing), then its normal-equation residual A^T (b - A x), solved with the same factor
        g = np.zeros(n)
        for A, b in (kept if keep else make_chunks()):
            g += A.T @ (b - A @ x)
        if c:
            g += c * (x_ref - x)
        dx = solve(g)
        x = x + dx
        corrections.append(np.linalg.norm(dx) / np.linalg.norm(x))
    return (x, {"corrections": corrections}) if return_info else x


def csne_solve_complex_rows(make_chunks, n, **kw):
    """The same for complex rows and residuals with REAL unknowns: min_x ||J x - r||^2, J complex (m_k, n),
    r complex: equivalent to the real rows [Re J; Im J], [Re r; Im r] (G = Re(J^H J), A^T b = Re(J^H r))."""
    def real_chunks():
        for J, r in make_chunks():
            yield np.concatenate([J.real, J.imag]), np.concatenate([r.real, r.imag])
    return csne_solve(real_chunks, n, **kw)


# ------------------------------------------------------------------------------------------------ self-test

def _test_problem(m=60000, n=400, cond=1e6, chunk=5000, seed=0):
    # A = U diag(s) V^T D: singular values of U diag(s) V^T from 1 to 1/cond, columns then scaled over 4 orders of
    # magnitude (D) -- the Jacobi-scaled condition number stays ~ cond; b = A x_true + a residual orthogonal to
    # range(A) (1e-3 of |A x_true|), so x_true is the exact least-squares solution
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0, -np.log10(cond), n)
    A = (U * s) @ V.T * np.logspace(0, 4, n)[None, :]
    x_true = rng.standard_normal(n) / np.logspace(0, 4, n)
    perp = rng.standard_normal(m)
    perp -= U @ (U.T @ perp)
    b = A @ x_true + 1e-3 * perp / np.linalg.norm(perp) * np.linalg.norm(A @ x_true)

    def make_chunks():
        for i in range(0, m, chunk):
            yield A[i:i + chunk], b[i:i + chunk]
    return A, b, x_true, make_chunks


if __name__ == "__main__":
    print("relative error against the exact least-squares solution x_true")
    for cond in (1e4, 1e6, 1e7, 1e8, 1e9):
        A, b, x_true, make_chunks = _test_problem(cond=cond)
        n = A.shape[1]
        As = A / np.linalg.norm(A, axis=0)
        Qm, R = np.linalg.qr(A)
        x_qr = sl.solve_triangular(R, Qm.T @ b)  # Householder QR: the backward-stable reference
        err = lambda x: np.linalg.norm(x - x_true) / np.linalg.norm(x_true)  # noqa: E731
        line = [f"cond(A) {np.linalg.cond(A):.0e}, column-scaled {np.linalg.cond(As):.0e}: QR {err(x_qr):.1e} |"]
        try:
            for k in (0, 1, 2):
                x = csne_solve(make_chunks, n, refine=k)
                line.append(f"NE + {k} step(s) {err(x):.1e}")
            x, info = csne_solve(make_chunks, n, refine=3, keep=False, return_info=True)
            line.append(f"| regenerated rows, 3 steps {err(x):.1e}, corrections "
                        f"{', '.join(f'{v:.0e}' for v in info['corrections'])}")
        except np.linalg.LinAlgError:
            line.append("Cholesky of the Gram matrix fails (u cond^2 > 1): use QR")
        print("  ".join(line), flush=True)
