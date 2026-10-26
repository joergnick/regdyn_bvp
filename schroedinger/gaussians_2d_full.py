import jax
from jax import jit, numpy as jnp
import numpy as np
from scipy.special import comb

from gaussians import gaussian_moments, gaussian_moments_interval
from schroedinger_1d import ThetaSchroedinger1D

# Sum of K Gaussians in 2D with full 2x2 matrices, moved centers and centered polynomial prefactors:
#     u(x; theta) = sum_k P_k(x - b_k) exp(-(x - b_k)^T (conj(L_k)^T L_k + rho I + i S_k) (x - b_k) + p_k^T x + xi_k),
#     P_k(w) = sum_{i+j <= n_poly} c_kij w_1^i w_2^j   (n_poly = 0: the amplitude c_k),   S_k = (M_k + M_k^T)/2,
# with L_k in C^{2x2}, M_k in R^{2x2}, b_k in R^2, p_k in C^2, xi_k, c_kij in C; overparametrized on purpose.
# For real x - b, the quadratic form of the Hermitian matrix conj(L)^T L equals the one of its real part, so in the
# local coordinates w = x - b_k the exponent is -w^T A w + beta^T w + gamma with the complex symmetric
#     A = Re(conj(L)^T L) + rho I + i S  (Re A >= rho I: decay; i S: chirp, e.g. of a spreading packet),
#     beta = p,  gamma = p^T b + xi.
# u is not holomorphic in L, so all parameters are real (real and imaginary parts separately), and Gauss-Newton
# solves Re(J^H J) dtheta = -Re(J^H r).
#
# A family (Q, A, beta, gamma, z) describes the functions
#     f_kr(x) = Q_kr(x - z_k) exp(-(x - z_k)^T A_k (x - z_k) + beta_k^T (x - z_k) + gamma_k),
# grouped by the Gaussian k (shapes (G, R, D, D), (G, 2, 2), (G, 2), (G,), (G, 2) with real centers z), Q[k, r, m, n]
# the coefficient of w_1^m w_2^n in the local coordinates w = x - z_k. Keeping the polynomials local avoids the
# cancellation of large coefficients of monomials of x for Gaussians far from the origin. For a pair of Gaussians,
# both functions are written in the coordinates v = x - s around the midpoint s of their centers, where the moments
# are computed (closed form); the moments only depend on the pair of Gaussians.
#
# Geometry as in gaussians_2d: barrier [-d/2, d/2] x (R \ (-a/2, a/2)), Gamma = faces x = +-d/2 (|y| >= a/2) and
# ends y = +-a/2 (|x| <= d/2). The time stepping integrates the PDE residual over R^2 (2D Gaussian moments) and the
# boundary terms over Gamma (1D Gaussians on the faces and ends, closed form with gaussian_moments_interval).

RHO = 1.0
# Gauss-Legendre nodes across the barrier width for the integrals over the strips (volume="exterior")
STRIP_NODES = 20


def monomials(n_poly):
    return [(s - j, j) for s in range(n_poly + 1) for j in range(s + 1)]


def n_params(n_poly):
    # real parameters per Gaussian: L (8), b (2), p (4), xi (2), coefficients (2 per monomial), M (4)
    return 20 + 2 * len(monomials(n_poly))


def hankel(D):
    return np.add.outer(np.arange(D), np.arange(D))


def unpack(theta, n_poly=0):
    # theta (n_params * K,) real, ordered parameter-major: theta[j * K + k] is parameter j of Gaussian k
    nm = len(monomials(n_poly))
    t = theta.reshape(n_params(n_poly), -1)
    L = (t[0:4] + 1j * t[4:8]).T.reshape(-1, 2, 2)
    b = t[8:10].T
    p = (t[10:12] + 1j * t[12:14]).T
    xi = t[14] + 1j * t[15]
    coeffs = t[16:16 + nm] + 1j * t[16 + nm:16 + 2 * nm]
    M = t[16 + 2 * nm:20 + 2 * nm].T.reshape(-1, 2, 2)
    return L, b, p, xi, coeffs, M


def pack(L, b, p, xi, coeffs, M=None):
    # inverse of unpack: arrays over the K Gaussians -> theta (n_params * K, 1); M = None: no chirp (M = 0)
    K = np.asarray(b).shape[0]
    M = np.zeros((K, 2, 2)) if M is None else np.asarray(M)
    L = np.asarray(L).reshape(-1, 4).T
    rows = [L.real, L.imag, np.asarray(b).T, np.asarray(p).T.real, np.asarray(p).T.imag, np.real(xi)[None],
            np.imag(xi)[None], np.real(coeffs), np.imag(coeffs), M.reshape(-1, 4).T]
    return jnp.array(np.concatenate(rows, axis=0).ravel().reshape(-1, 1))


def local_exponent(theta, n_poly=0):
    # A (K, 2, 2), beta (K, 2), gamma (K,) of the exponent -w^T A w + beta^T w + gamma in w = x - b, and the centers b
    L, b, p, xi, _, M = unpack(theta, n_poly)
    A = (jnp.real(jnp.einsum("kji,kjl->kil", jnp.conj(L), L)) + RHO * jnp.eye(2)
         + 0.5j * (M + jnp.swapaxes(M, 1, 2)))
    return A, p, jnp.einsum("ki,ki->k", p, b) + xi, b


# --- polynomials in (w_1, w_2): arrays (..., D, D), Q[..., m, n] coefficient of w_1^m w_2^n

def shift_x(Q, n):
    return jnp.pad(Q, ((0, 0),) * (Q.ndim - 2) + ((n, 0), (0, 0)))[..., :Q.shape[-2], :]


def shift_y(Q, n):
    return jnp.pad(Q, ((0, 0),) * (Q.ndim - 2) + ((0, 0), (n, 0)))[..., :, :Q.shape[-1]]


def der_x(Q):
    D = Q.shape[-2]
    return jnp.pad(Q[..., 1:, :] * jnp.arange(1, D)[:, None], ((0, 0),) * (Q.ndim - 2) + ((0, 1), (0, 0)))


def der_y(Q):
    D = Q.shape[-1]
    return jnp.pad(Q[..., :, 1:] * jnp.arange(1, D), ((0, 0),) * (Q.ndim - 2) + ((0, 0), (0, 1)))


def mul(Q, P, degree=2):
    # Q * P for a polynomial P of total degree <= degree (truncated to D x D; no truncation occurs in this module)
    return sum(P[..., i, j, None, None] * shift_x(shift_y(Q, j), i)
               for i in range(degree + 1) for j in range(degree + 1 - i))


def exponent_poly(A, beta, gamma, D):
    # The exponent -w^T A w + beta^T w + gamma as a polynomial, shape (K, D, D)
    E = jnp.zeros((A.shape[0], D, D), dtype=jnp.complex128)
    return (E.at[:, 0, 0].set(gamma).at[:, 1, 0].set(beta[:, 0]).at[:, 0, 1].set(beta[:, 1])
            .at[:, 2, 0].set(-A[:, 0, 0]).at[:, 1, 1].set(-2 * A[:, 0, 1]).at[:, 0, 2].set(-A[:, 1, 1]))


def gradient_polys(A, beta, D, shape):
    # E_1 = beta_1 - 2 A_11 w_1 - 2 A_12 w_2 and E_2 = beta_2 - 2 A_12 w_1 - 2 A_22 w_2, broadcast to (G, R, D, D)
    Ex = jnp.zeros((A.shape[0], 1, D, D), dtype=jnp.complex128)
    Ex = Ex.at[:, 0, 0, 0].set(beta[:, 0]).at[:, 0, 1, 0].set(-2 * A[:, 0, 0]).at[:, 0, 0, 1].set(-2 * A[:, 0, 1])
    Ey = jnp.zeros((A.shape[0], 1, D, D), dtype=jnp.complex128)
    Ey = Ey.at[:, 0, 0, 0].set(beta[:, 1]).at[:, 0, 1, 0].set(-2 * A[:, 0, 1]).at[:, 0, 0, 1].set(-2 * A[:, 1, 1])
    return jnp.broadcast_to(Ex, shape), jnp.broadcast_to(Ey, shape)


def solution_family(theta, n_poly=0):
    coeffs = unpack(theta, n_poly)[4]
    A, beta, gamma, b = local_exponent(theta, n_poly)
    D = n_poly + 5
    Q = jnp.zeros((A.shape[0], 1, D, D), dtype=jnp.complex128)
    for c, (i, j) in zip(coeffs, monomials(n_poly)):
        Q = Q.at[:, 0, i, j].set(c)
    return Q, A, beta, gamma, b


def laplace(f):
    # Delta(Q e^E) = (Delta Q + 2 grad Q . grad E + Q (Delta E + |grad E|^2)) e^E, |grad E|^2 = E_1^2 + E_2^2
    Q, A, beta = f[:3]
    Ex, Ey = gradient_polys(A, beta, Q.shape[-1], Q.shape)
    S = (der_x(der_x(Q)) + der_y(der_y(Q)) + 2 * (mul(der_x(Q), Ex, 1) + mul(der_y(Q), Ey, 1))
         - 2 * (A[:, 0, 0] + A[:, 1, 1])[:, None, None, None] * Q + mul(Q, mul(Ex, Ex, 1) + mul(Ey, Ey, 1)))
    return (S, *f[1:])


def laplace_family(theta, n_poly=0):
    return laplace(solution_family(theta, n_poly))


def derivative_x(f):
    Q, A, beta = f[:3]
    Ex, _ = gradient_polys(A, beta, Q.shape[-1], Q.shape)
    return (der_x(Q) + mul(Q, Ex, 1), *f[1:])


def derivative_y(f):
    Q, A, beta = f[:3]
    _, Ey = gradient_polys(A, beta, Q.shape[-1], Q.shape)
    return (der_y(Q) + mul(Q, Ey, 1), *f[1:])


def tangent_polys(theta, n_poly=0, with_laplace=True):
    # Polynomials (local coordinates) of du/dtheta and d(Delta u)/dtheta, grouped by Gaussian: (K, n_params, D, D).
    # For fixed center, d(Q e^E)/dtheta = (dQ/dtheta + Q dE/dtheta) e^E (forward differentiation of the coefficient
    # maps of each Gaussian with respect to its own parameters, vmap over the Gaussians). The center b additionally
    # moves the argument w = x - b: d/db_i F(x - b) = -dF/dw_i. d(Delta u)/dtheta = Delta(du/dtheta) (linearity).
    K = theta.shape[0] // n_params(n_poly)
    D = n_poly + 5
    per_gaussian = theta.reshape(n_params(n_poly), K).T  # (K, n_params)

    def local_polys(t):
        f = solution_family(t.reshape(-1, 1), n_poly)
        return f[0][0, 0], exponent_poly(*f[1:4], D)[0]

    dQ, dE = jax.vmap(jax.jacfwd(local_polys))(per_gaussian)  # (K, D, D, n_params) each
    dQ, dE = jnp.moveaxis(dQ, -1, 1), jnp.moveaxis(dE, -1, 1)
    f = solution_family(theta, n_poly)
    du = dQ + mul(f[0], dE)
    du = du.at[:, 8].add(-derivative_x(f)[0][:, 0]).at[:, 9].add(-derivative_y(f)[0][:, 0])
    du_lap = laplace((du, *f[1:]))[0] if with_laplace else None
    return du, du_lap, f[1:]


def tangent_coefficients(theta, n_poly=0):
    # du/dtheta_r of Gaussian k = sum_j C[k, j, r] m_j(w) g_k with the monomials m_j of total degree <= n_poly + 2
    # (so the n_params tangents per Gaussian lie in the span of these few functions). Since Delta is linear,
    # d(Delta u)/dtheta_r = sum_j C[k, j, r] Delta(m_j g_k).
    du = tangent_polys(theta, n_poly, with_laplace=False)[0]
    return jnp.stack([du[:, :, i, j] for i, j in monomials(n_poly + 2)], axis=1)  # (K, n_basis, n_params)


def basis_family(exponents, n_poly, D):
    # The functions m_j(x - b_k) g_k (monomials m_j of total degree <= n_poly + 2), grouped by Gaussian
    K = exponents[0].shape[0]
    Q = jnp.zeros((K, len(monomials(n_poly + 2)), D, D), dtype=jnp.complex128)
    for r, (i, j) in enumerate(monomials(n_poly + 2)):
        Q = Q.at[:, r, i, j].set(1.0)
    return (Q, *exponents)


def to_matrix(M):
    K, n = M.shape[:2]
    return M.transpose(1, 0, 3, 2).reshape(n * K, n * K)


def to_vector(M):
    return jnp.sum(M, axis=(2, 3)).T.reshape(-1, 1)


def scale(f, s):
    return (s * f[0], *f[1:])


def concat(*families):
    return tuple(jnp.concatenate(parts) for parts in zip(*families))


# --- moments of pairs of Gaussians, in the coordinates v = x - s around the midpoint s of the two centers

def _shift_matrices(delta, D):
    # P[..., i, m] = C(i, m) delta^(i-m) (i >= m): coefficients of (v + delta)^i in powers v^m
    i, m = np.meshgrid(np.arange(D), np.arange(D), indexing="ij")
    powers = jnp.where(i >= m, delta[..., None, None] ** np.maximum(i - m, 0), 0.0)
    return np.where(i >= m, comb(i, m), 0.0) * powers


def _shifted_polys(f, g, M):
    # The polynomials of f and g in v = x - s: Q(v + delta), shape (G_f, G_g, R, D, D)
    D = f[0].shape[-1]
    Pf1, Pf2 = _shift_matrices(M["delta_f"][..., 0], D), _shift_matrices(M["delta_f"][..., 1], D)
    Pg1, Pg2 = _shift_matrices(M["delta_g"][..., 0], D), _shift_matrices(M["delta_g"][..., 1], D)
    Qf = jnp.einsum("kaij,klim,kljn->klamn", f[0], Pf1, Pf2)
    Qg = jnp.einsum("lbij,klim,kljn->klbmn", g[0], Pg1, Pg2)
    return Qf, Qg


def _moments_plane(A, beta, gamma, N):
    # M[m, n] = int_R^2 v_1^m v_2^n exp(-v^T A v + beta^T v + gamma), m, n < N: with Sigma = (2A)^{-1}, mu = Sigma beta,
    # M_00 = pi / sqrt(det A) exp(beta^T mu / 2 + gamma) and (integration by parts)
    # M_{m+1,n} = mu_1 M_mn + Sigma_11 m M_{m-1,n} + Sigma_12 n M_{m,n-1}, and the same with the variables exchanged.
    # For complex symmetric A with positive definite real part, det A = det(Re A) prod_j (1 + i mu_j) (mu_j real) has
    # argument in (-pi, pi), so the principal square root is the correct branch.
    det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    S11, S12, S22 = A[..., 1, 1] / (2 * det), -A[..., 0, 1] / (2 * det), A[..., 0, 0] / (2 * det)
    mu1 = S11 * beta[..., 0] + S12 * beta[..., 1]
    mu2 = S12 * beta[..., 0] + S22 * beta[..., 1]
    M = [[None] * N for _ in range(N)]
    M[0][0] = jnp.pi / jnp.sqrt(det) * jnp.exp(0.5 * (mu1 * beta[..., 0] + mu2 * beta[..., 1]) + gamma)
    for m in range(N - 1):
        M[m + 1][0] = mu1 * M[m][0] + (S11 * m * M[m - 1][0] if m > 0 else 0)
    for m in range(N):
        for n in range(N - 1):
            M[m][n + 1] = (mu2 * M[m][n] + (S12 * m * M[m - 1][n] if m > 0 else 0)
                           + (S22 * n * M[m][n - 1] if n > 0 else 0))
    return jnp.stack([jnp.stack(row, axis=-1) for row in M], axis=-2)


def pair_moments(f, g, barrier=None, strip=False):
    # All moments needed for the inner products of f and g (the same for any polynomials on the same Gaussians).
    # With w_f = v + delta_f (delta_f = s - z_f), the exponent of f is -v^T A v + (beta - 2 A delta)^T v
    # + gamma + beta^T delta - delta^T A delta, and the pair exponent is conj(that of f) + that of g.
    zf, zg = f[4][:, None, :], g[4][None, :, :]
    s = 0.5 * (zf + zg)
    delta_f, delta_g = s - zf, s - zg

    def shifted(A, beta, gamma, delta):
        A_delta = jnp.einsum("...ij,...j->...i", A, delta)
        return (A, beta - 2 * A_delta,
                gamma + jnp.einsum("...i,...i->...", beta, delta) - jnp.einsum("...i,...i->...", delta, A_delta))

    Af, bf, cf = shifted(f[1][:, None], f[2][:, None], f[3][:, None], delta_f)
    Ag, bg, cg = shifted(g[1][None], g[2][None], g[3][None], delta_g)
    A, beta, gamma = jnp.conj(Af) + Ag, jnp.conj(bf) + bg, jnp.conj(cf) + cg
    N = 2 * f[0].shape[-1] - 1
    M = {"delta_f": delta_f, "delta_g": delta_g, "plane": _moments_plane(A, beta, gamma, N)}
    if barrier is not None:
        M.update(_line_moments(A, beta, gamma, N, s, barrier))
        if strip:
            M.update(_strip_moments(A, beta, gamma, N, s, barrier))
    return M


def _strip_moments(A, beta, gamma, N, s, barrier):
    # Moments over the two strips [-d/2, d/2] x (R \ (-a/2, a/2)): for full A the remaining x-integral of
    # erfc(linear) exp(quadratic) is not elementary, so x is integrated with STRIP_NODES Gauss-Legendre nodes over
    # the width d and y in closed form (as on the faces, at the lines x = x_j).
    d, a = barrier
    nodes, weights = np.polynomial.legendre.leggauss(STRIP_NODES)
    v1 = (d / 2 * nodes)[:, None, None] - s[..., 0]
    a_y = jnp.broadcast_to(A[..., 1, 1], v1.shape)
    b_y = beta[..., 1] - 2 * A[..., 0, 1] * v1
    c_y = gamma - A[..., 0, 0] * v1 ** 2 + beta[..., 0] * v1
    lo, hi = jnp.broadcast_to(-a / 2 - s[..., 1], v1.shape), jnp.broadcast_to(a / 2 - s[..., 1], v1.shape)
    lines = gaussian_moments(a_y, b_y, c_y, N - 1) - gaussian_moments_interval(a_y, b_y, c_y, N - 1, lo, hi)
    return {"strip": lines, "strip_v1": v1, "strip_w": jnp.array(d / 2 * weights)}


def _line_moments(A, beta, gamma, N, s, barrier):
    # Moments on the faces x = +-d/2 (in v_2, outside the slit) and on the ends y = +-a/2 (in v_1, over [-d/2, d/2]),
    # in the pair coordinates v = x - s; all four (shifted) intervals in one batched call.
    d, a = barrier
    v1 = np.array([-d / 2, d / 2])[:, None, None] - s[..., 0]  # faces: x = x0
    v2 = np.array([-a / 2, a / 2])[:, None, None] - s[..., 1]  # ends: y = y0
    a_f, a_e = jnp.broadcast_to(A[..., 1, 1], v1.shape), jnp.broadcast_to(A[..., 0, 0], v2.shape)
    b_f = beta[..., 1] - 2 * A[..., 0, 1] * v1
    b_e = beta[..., 0] - 2 * A[..., 0, 1] * v2
    c_f = gamma - A[..., 0, 0] * v1 ** 2 + beta[..., 0] * v1
    c_e = gamma - A[..., 1, 1] * v2 ** 2 + beta[..., 1] * v2
    lo = jnp.concatenate([jnp.broadcast_to(-a / 2 - s[..., 1], v1.shape),
                          jnp.broadcast_to(-d / 2 - s[..., 0], v2.shape)])
    hi = jnp.concatenate([jnp.broadcast_to(a / 2 - s[..., 1], v1.shape),
                          jnp.broadcast_to(d / 2 - s[..., 0], v2.shape)])
    interval = gaussian_moments_interval(jnp.concatenate([a_f, a_e]), jnp.concatenate([b_f, b_e]),
                                         jnp.concatenate([c_f, c_e]), N - 1, lo, hi)
    faces = gaussian_moments(a_f, b_f, c_f, N - 1) - interval[:2]
    return {"faces": [faces[0], faces[1]], "face_v1": [v1[0], v1[1]],
            "ends": [interval[2], interval[3]], "end_v2": [v2[0], v2[1]]}


def inner(f, g, moments=None):
    # (f_ka, g_lb)_{L2(R^2)}, shape (G_f, R_f, G_g, R_g)
    M = pair_moments(f, g) if moments is None else moments
    Qf, Qg = _shifted_polys(f, g, M)
    H = hankel(f[0].shape[-1])
    return jnp.einsum("klamn,klbpq,klmpnq->kalb", jnp.conj(Qf), Qg, M["plane"][:, :, H][:, :, :, :, H],
                      optimize="optimal")


def inner_omega(f, g, barrier=None, moments=None):
    # (f, g)_{L2(Omega)}, Omega = R^2 minus the barrier: R^2 (closed form) minus the strips (_strip_moments)
    if barrier is None:
        return inner(f, g, moments)
    M = pair_moments(f, g, barrier, strip=True) if moments is None else moments
    D = f[0].shape[-1]
    H = hankel(D)
    Qf, Qg = _shifted_polys(f, g, M)
    powers = M["strip_v1"][..., None] ** np.arange(D)
    Rf, Rg = jnp.einsum("klamn,jklm->jklan", Qf, powers), jnp.einsum("klamn,jklm->jklan", Qg, powers)
    strips = jnp.einsum("j,jklan,jklbq,jklnq->kalb", M["strip_w"], jnp.conj(Rf), Rg, M["strip"][:, :, :, H],
                        optimize="optimal")
    return inner(f, g, M) - strips


def _inner_lines(f, g, M, faces=True, ends=True):
    # sum over the faces x = +-d/2 (polynomials at v_1 = x0 - s_1, in v_2) and the ends y = +-a/2 (at v_2 = y0 - s_2)
    D = f[0].shape[-1]
    H = hankel(D)
    Qf, Qg = _shifted_polys(f, g, M)
    result = 0
    if faces:
        for v1, My in zip(M["face_v1"], M["faces"]):
            powers = v1[..., None] ** np.arange(D)
            Rf, Rg = jnp.einsum("klamn,klm->klan", Qf, powers), jnp.einsum("klamn,klm->klan", Qg, powers)
            result += jnp.einsum("klan,klbq,klnq->kalb", jnp.conj(Rf), Rg, My[:, :, H])
    if ends:
        for v2, Mx in zip(M["end_v2"], M["ends"]):
            powers = v2[..., None] ** np.arange(D)
            Rf, Rg = jnp.einsum("klamn,kln->klam", Qf, powers), jnp.einsum("klamn,kln->klam", Qg, powers)
            result += jnp.einsum("klam,klbp,klmp->kalb", jnp.conj(Rf), Rg, Mx[:, :, H])
    return result


def inner_gamma(f, g, barrier, moments=None, alpha=0.0):
    # (f, g)_{L2(Gamma)} + alpha (d_tau f, d_tau g)_{L2(Gamma)}, d_tau = d/dy on the faces and d/dx on the ends
    M = pair_moments(f, g, barrier) if moments is None else moments
    result = _inner_lines(f, g, M)
    if alpha != 0:
        result += alpha * (_inner_lines(derivative_y(f), derivative_y(g), M, ends=False)
                           + _inner_lines(derivative_x(f), derivative_x(g), M, faces=False))
    return result


def norm_sq(f, inner_fn=inner):
    return jnp.maximum(jnp.real(jnp.sum(inner_fn(f, f))), 0.0)


def evaluate(f, x, y):
    Q, A, beta, gamma, z = f
    w1, w2 = x[None, :] - z[:, 0, None], y[None, :] - z[:, 1, None]
    p1, p2 = [jnp.ones_like(w1)], [jnp.ones_like(w2)]
    for _ in range(Q.shape[-1] - 1):
        p1.append(p1[-1] * w1)
        p2.append(p2[-1] * w2)
    values = jnp.einsum("kamn,kmp,knp->kp", Q, jnp.stack(p1, axis=1), jnp.stack(p2, axis=1))
    E = (-A[:, 0, 0, None] * w1 ** 2 - 2 * A[:, 0, 1, None] * w1 * w2 - A[:, 1, 1, None] * w2 ** 2
         + beta[:, 0, None] * w1 + beta[:, 1, None] * w2 + gamma[:, None])
    return jnp.sum(values * jnp.exp(E), axis=0)


def fit_initial_condition(theta, target, reg_eps, steps=100, n_poly=0, barrier=None, alpha=0.0):
    # Regularized dynamical fitting as in IntegratorFittingInitialRK4 (integrators.py): with the misfit
    # f = u_0 - u(theta_0) fixed, integrate (M(theta) + eps^2 I) theta' = Re(J^H f), M = Re(J^H J), over the pseudo-time
    # [0, 1] with the classical Runge-Kutta method (steps steps). All inner products over R^2, analytically.
    # target: u_0 as a family.
    # barrier: fit u_0 on Omega (inner_omega) and the homogeneous bc on Gamma: the misfit is
    #     ||u - u_0||^2_Omega + ||u||^2_Gamma + alpha ||d_tau u||^2_Gamma,
    # i.e. M and the right-hand side get the Gamma terms with the fixed boundary misfit -u(theta_0).
    u_start = solution_family(theta, n_poly)
    f = concat(target, scale(u_start, -1.0))

    def velocity(t):
        du, _, exponents = tangent_polys(t, n_poly, with_laplace=False)
        jac = (du, *exponents)
        if barrier is None:
            mass, rhs = inner(jac, jac), to_vector(inner(jac, f))
        else:
            moments = pair_moments(jac, jac, barrier, strip=True)
            mass = inner_omega(jac, jac, barrier, moments) + inner_gamma(jac, jac, barrier, moments, alpha)
            rhs = (to_vector(inner_omega(jac, f, barrier))
                   - to_vector(inner_gamma(jac, u_start, barrier, alpha=alpha)))
        mass = jnp.real(to_matrix(mass)) + reg_eps ** 2 * jnp.eye(t.shape[0])
        return jnp.linalg.solve(mass, jnp.real(rhs))

    @jit
    def step(t, tau):
        k1 = velocity(t)
        k2 = velocity(t + 0.5 * tau * k1)
        k3 = velocity(t + 0.5 * tau * k2)
        k4 = velocity(t + tau * k3)
        return t + tau / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    for i in range(steps):
        theta = step(theta, 1.0 / steps)
    return theta


class AnalyticThetaSchroedinger2DFull(ThetaSchroedinger1D):
    # The regularized theta-scheme of gaussians_2d.AnalyticThetaSchroedinger2D (Gauss-Newton with the Jacobian
    # frozen at theta_n, L2 + alpha H1 boundary term on Gamma), for the real parameters theta of this module:
    # the normal equations are Re(J^H J + boundary) dtheta = -Re(J^H r + boundary), plus the regularization.
    # volume: "plane": the PDE residual is measured on all of R^2 (including the barrier), the barrier only enters
    # through the boundary term on Gamma; "exterior": on Omega = R^2 minus the two strips (inner_omega).
    # damping: damped Gauss-Newton, the k-th iteration (k = 0, 1, ...) updates by damping^k times the step.
    # recompute_jacobian: Gauss-Newton with the Jacobian (and the system matrix) of the current iterate theta_k:
    #     (Re(J_k^H J_k) + 3/2 eps^2/tau^2 I) dtheta = -(Re(J_k^H r(theta_k)) + 1/2 eps^2/tau^2 (theta_k - theta_n)).
    def __init__(self, params, reg_eps, gauss_iter_steps, barrier=None, theta=0.5, lambda_dampening=1.0, n_poly=0,
                 alpha=1.0, damping=1.0, recompute_jacobian=False, volume="plane"):
        self.volume = volume
        self.recompute_jacobian = recompute_jacobian
        self.params = params
        self.reg_eps = reg_eps
        self.gauss_iter_steps = gauss_iter_steps
        self.barrier = barrier
        self.theta = theta
        self.lambda_dampening = lambda_dampening
        self.n_poly = n_poly
        self.alpha = alpha
        self.damping = damping

    def make_step(self, tau):
        barrier, n_poly = self.barrier, self.n_poly
        exterior = barrier is not None and self.volume == "exterior"

        def moments_of(f, g):
            return pair_moments(f, g, barrier, strip=exterior)

        def inner_volume(f, g, M):
            return inner_omega(f, g, barrier, M) if exterior else inner(f, g, M)

        def residual_family(params, weight_u, weight_lap):
            f = solution_family(params, n_poly)
            return (weight_u * f[0] + weight_lap * laplace_family(params, n_poly)[0], *f[1:])

        def step_recomputed(params):
            params0 = params
            res0 = residual_family(params0, -1/tau, -1j*(1-self.theta))
            u0 = scale(solution_family(params0, n_poly), -self.lambda_dampening/tau)

            def gauss_newton_iteration(k, params):
                C = tangent_coefficients(params, n_poly)
                basis = basis_family(solution_family(params, n_poly)[1:], n_poly, n_poly + 5)
                jac = (basis[0] / tau - 1j * self.theta * laplace(basis)[0], *basis[1:])
                jac_wall = (basis[0] / tau, *basis[1:])

                def project(M):
                    return jnp.einsum("kjr,kj->rk", jnp.conj(C), jnp.sum(M, axis=(2, 3))).reshape(-1, 1)

                # the Jacobian and the residual at theta_k share their Gaussians (moments), those of theta_n differ
                moments = moments_of(jac, jac)
                moments0 = moments_of(jac, res0)
                gram = inner_volume(jac, jac, moments)
                rhs = (project(inner_volume(jac, residual_family(params, 1/tau, -1j*self.theta), moments))
                       + project(inner_volume(jac, res0, moments0)))
                if barrier is not None:
                    gram += inner_gamma(jac_wall, jac_wall, barrier, moments, self.alpha)
                    u = scale(solution_family(params, n_poly), 1/tau)
                    rhs += (project(inner_gamma(jac_wall, u, barrier, moments, self.alpha))
                            + project(inner_gamma(jac_wall, u0, barrier, moments0, self.alpha)))
                system_matrix = (jnp.real(to_matrix(jnp.einsum("kjr,kjlm,lms->krls", jnp.conj(C), gram, C)))
                                 + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(params.shape[0]))
                rhs = jnp.real(rhs) + 1/2.0*self.reg_eps**2/tau**2*(params - params0)
                return params + self.damping ** k * jnp.linalg.solve(system_matrix, -rhs)

            # every iteration assembles everything: lax.fori_loop, so that it is compiled once
            return jax.lax.fori_loop(0, self.gauss_iter_steps, gauss_newton_iteration, params)

        if self.recompute_jacobian:
            return jit(step_recomputed)

        def step(params):
            params0 = params
            # Tangents in the basis m_j g_k: J = B C with the block diagonal C (tangent_coefficients), so all inner
            # products are computed for the few basis functions per Gaussian and transformed with C
            C = tangent_coefficients(params0, n_poly)
            basis = basis_family(solution_family(params0, n_poly)[1:], n_poly, n_poly + 5)
            jac = (basis[0] / tau - 1j * self.theta * laplace(basis)[0], *basis[1:])
            jac_wall = (basis[0] / tau, *basis[1:])
            moments0 = moments_of(jac, jac)

            def project(M):
                # (K, n_basis, G, R) inner products with a family -> C^H (sum over the family), ordering of theta
                return jnp.einsum("kjr,kj->rk", jnp.conj(C), jnp.sum(M, axis=(2, 3))).reshape(-1, 1)

            gram = inner_volume(jac, jac, moments0)
            rhs_0 = project(inner_volume(jac, residual_family(params0, -1/tau, -1j*(1-self.theta)), moments0))
            if barrier is not None:
                gram += inner_gamma(jac_wall, jac_wall, barrier, moments0, self.alpha)
                u0 = scale(solution_family(params0, n_poly), -self.lambda_dampening/tau)
                rhs_0 += project(inner_gamma(jac_wall, u0, barrier, moments0, self.alpha))
            system_matrix = (jnp.real(to_matrix(jnp.einsum("kjr,kjlm,lms->krls", jnp.conj(C), gram, C)))
                             + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(params.shape[0]))
            c, low = jax.scipy.linalg.cho_factor(system_matrix)

            def gauss_newton_iteration(k, params):
                res = residual_family(params, 1/tau, -1j*self.theta)
                moments = moments_of(jac, res)
                rhs = project(inner_volume(jac, res, moments)) + rhs_0
                if barrier is not None:
                    u = scale(solution_family(params, n_poly), 1/tau)
                    rhs += project(inner_gamma(jac_wall, u, barrier, moments, self.alpha))
                rhs = jnp.real(rhs) + 1/2.0*self.reg_eps**2/tau**2*(params - params0)
                return params + self.damping ** k * jax.scipy.linalg.cho_solve((c, low), -rhs)

            # unrolled python loop: with current JAX (>= 0.5) a few seconds more compile time, ~15% faster steps
            for k in range(self.gauss_iter_steps):
                params = gauss_newton_iteration(k, params)
            return params

        return jit(step)
