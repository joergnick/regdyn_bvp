import jax
from jax import jit, numpy as jnp
import numpy as np

from gaussians import gaussian_moments, gaussian_moments_interval
from schroedinger_1d import ThetaSchroedinger1D

# Sum of K complex Gaussians in 2D with separable exponents, each multiplied by a polynomial of total degree n_poly:
#     u(x, y; p) = sum_k P_k(x, y) exp(-ax_k x^2 + bx_k x - ay_k y^2 + by_k y),   P_k = sum_{i+j <= n_poly} c_kij x^i y^j,
#     p = [ax, bx, ay, by, c_00, c_10, c_01, ...] (each of length K, complex).
# The coefficients are linear (n_poly = 0: a linear amplitude). A Gaussian with P_k = 0 contributes nothing but can
# still be switched on by the dynamics (du/dc_k00 = g_k does not vanish), which is needed for the reflected and
# transmitted waves.
#
# A 2D family (Q, ax, bx, ay, by, c) describes the functions
#     f_kr(x, y) = Q_kr(x, y) exp(-ax_k x^2 + bx_k x - ay_k y^2 + by_k y + c_k),
# grouped by the Gaussian k = 1..G: Q has shape (G, R, D, D), with R polynomials per Gaussian and Q[k, r, m, n]
# the coefficient of x^m y^n (D = n_poly + 5: the Laplacian and the derivatives add up to degree 4 in x and y).
# The moments only depend on the pair of Gaussians, so inner products compute them for the G_f x G_g pairs once and
# contract them with all R_f x R_g pairs of polynomials (e.g. the derivatives with respect to the parameters of one
# Gaussian share its exponent).
#
# Geometry of the single slit: the barrier consists of the two half-infinite strips
#     [-d/2, d/2] x [a/2, inf)  and  [-d/2, d/2] x (-inf, -a/2],
# Omega = R^2 minus the barrier, and Gamma = boundary of the barrier: the faces x = +-d/2, |y| >= a/2, and the ends
# y = +-a/2, |x| <= d/2. All integrals are analytic:
#   - over R^2, they factorize into products of 1D Gaussian moments in x and y; the barrier is a product set,
#     [-d/2, d/2] x (R \ (-a/2, a/2)), so int_Omega = int_R^2 - (x-moments on [-d/2, d/2]) (y-moments on R minus slit),
#   - on each face of Gamma, the functions reduce to 1D families (in y on the faces, in x on the ends),
# with the interval moments from gaussians.gaussian_moments_interval.


def monomials(n_poly):
    # Exponents (i, j) of the monomials x^i y^j with i + j <= n_poly, in the order of the coefficients in p
    return [(s - j, j) for s in range(n_poly + 1) for j in range(s + 1)]


def n_params(n_poly):
    return 4 + len(monomials(n_poly))


def hankel(D):
    return np.add.outer(np.arange(D), np.arange(D))


def split_params(params, n_poly=0):
    # ax, bx, ay, by (each of shape (K,)) and the polynomial coefficients (shape (number of monomials, K))
    K = params.shape[0] // n_params(n_poly)
    p = params.ravel()
    return p[:K], p[K:2 * K], p[2 * K:3 * K], p[3 * K:4 * K], p[4 * K:].reshape(-1, K)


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


def mul_x(Q, P):
    # Multiplication by the polynomial P(x), P of shape Q.shape[:-2] + (D,)
    return sum(P[..., i, None, None] * shift_x(Q, i) for i in range(P.shape[-1]))


def mul_y(Q, P):
    return sum(P[..., i, None, None] * shift_y(Q, i) for i in range(P.shape[-1]))


def solution_family(params, n_poly=0):
    ax, bx, ay, by, coeffs = split_params(params, n_poly)
    D = n_poly + 5
    Q = jnp.zeros((ax.shape[0], 1, D, D), dtype=jnp.complex128)
    for c, (i, j) in zip(coeffs, monomials(n_poly)):
        Q = Q.at[:, 0, i, j].set(c)
    return Q, ax, bx, ay, by, jnp.zeros_like(ax)


def laplace_family(params, n_poly=0):
    # Delta(Q g) = Q_xx + 2 Q_x E_x + Q (E_xx + E_x^2) + (same in y), with E the exponent
    Q, ax, bx, ay, by, c = solution_family(params, n_poly)
    D = Q.shape[-1]
    zero = jnp.zeros((ax.shape[0], 1, D), dtype=jnp.complex128)
    Ex = zero.at[:, 0, 0].set(bx).at[:, 0, 1].set(-2 * ax)
    Ey = zero.at[:, 0, 0].set(by).at[:, 0, 1].set(-2 * ay)
    Ex2 = sum(Ex[..., i:i + 1] * jnp.pad(Ex, ((0, 0), (0, 0), (i, 0)))[..., :D] for i in range(D))
    Ey2 = sum(Ey[..., i:i + 1] * jnp.pad(Ey, ((0, 0), (0, 0), (i, 0)))[..., :D] for i in range(D))
    S = (der_x(der_x(Q)) + 2 * mul_x(der_x(Q), Ex) + mul_x(Q, Ex2) - 2 * ax[:, None, None, None] * Q
         + der_y(der_y(Q)) + 2 * mul_y(der_y(Q), Ey) + mul_y(Q, Ey2) - 2 * ay[:, None, None, None] * Q)
    return S, ax, bx, ay, by, c


def tangent_polys(params, n_poly=0):
    # Polynomials of du/dp and d(Delta u)/dp, grouped by Gaussian: shape (K, n_params, D, D), entry [k, j] belongs
    # to the j-th parameter (ax, bx, ay, by, c_00, ...) of Gaussian k. As in the 1D version,
    # d(Q g)/dp = dQ/dp + Q dE/dp, with dE/dp = -x^2, x, -y^2, y for ax, bx, ay, by and 0 for the coefficients.
    K = split_params(params, n_poly)[0].shape[0]
    gaussian, kind = np.arange(K)[:, None], np.arange(n_params(n_poly))[None, :]

    def times_dE(Q):
        return jnp.concatenate([-shift_x(Q, 2), shift_x(Q, 1), -shift_y(Q, 2), shift_y(Q, 1)]
                               + [jnp.zeros_like(Q)] * len(monomials(n_poly)), axis=1)

    def tangent(family_fn):
        Q = family_fn(params, n_poly)[0]
        dQ = jax.jacfwd(lambda p: family_fn(p, n_poly)[0], holomorphic=True)(params)[..., 0]  # (K, 1, D, D, len(p))
        return dQ[gaussian, 0, :, :, kind * K + gaussian] + times_dE(Q)

    return tangent(solution_family), tangent(laplace_family), solution_family(params, n_poly)[1:]


def to_matrix(M):
    # (K, n, K, n) block of inner products of tangent families -> matrix in the ordering of p
    K, n = M.shape[:2]
    return M.transpose(1, 0, 3, 2).reshape(n * K, n * K)


def to_vector(M):
    # (K, n, G, R) inner products of a tangent family with a family -> vector of the sums, ordering of p
    return jnp.sum(M, axis=(2, 3)).T.reshape(-1, 1)


def scale(f, s):
    return (s * f[0], *f[1:])


def pad(f, D):
    # The same family with polynomial coefficient arrays of size D x D
    Q = f[0]
    return (jnp.pad(Q, ((0, 0), (0, 0), (0, D - Q.shape[-2]), (0, D - Q.shape[-1]))), *f[1:])


def concat(*families):
    D = max(f[0].shape[-1] for f in families)
    return tuple(jnp.concatenate(parts) for parts in zip(*(pad(f, D) for f in families)))


def _pair(f, g, i):
    return jnp.conj(f[i])[:, None] + g[i][None, :]


def _contract(f, g, Mx, My):
    H = hankel(f[0].shape[-1])
    return jnp.einsum("kamn,lbpq,klmp,klnq->kalb", jnp.conj(f[0]), g[0], Mx[:, :, H], My[:, :, H],
                      optimize="optimal")


def pair_moments(f, g, barrier=None):
    # Moments of all pairs of Gaussians of f and g, without the constants c of the exponents (they only give the
    # factor exp(conj(c_f) + c_g)). The integrals over Omega and over Gamma use the same moments: the restriction to a
    # face or an end of the barrier only adds a constant to the exponent of the other variable. Hence, for families
    # with the same Gaussians, they are computed once.
    n_max = 2 * f[0].shape[-1] - 2
    Ax, Bx, Ay, By, C = (_pair(f, g, i) for i in range(1, 6))
    M = {"Ax": Ax, "Bx": Bx, "Ay": Ay, "By": By, "C": C,
         "x": gaussian_moments(Ax, Bx, 0.0, n_max), "y": gaussian_moments(Ay, By, 0.0, n_max)}
    if barrier is not None:
        d, a = barrier
        M["x_strip"] = gaussian_moments_interval(Ax, Bx, 0.0, n_max, -d / 2, d / 2)
        M["y_outside_slit"] = M["y"] - gaussian_moments_interval(Ay, By, 0.0, n_max, -a / 2, a / 2)
    return M


def inner_omega(f, g, barrier=None, moments=None):
    # (f_ka, g_lb)_{L2(Omega)}, shape (G_f, R_f, G_g, R_g), with barrier = (d, a) (strip width, slit width);
    # None: Omega = R^2. moments: pair_moments(f, g, barrier), if already available. f and g need the same D.
    M = pair_moments(f, g, barrier) if moments is None else moments
    result = _contract(f, g, M["x"], M["y"])
    if barrier is not None:
        # minus the barrier [-d/2, d/2] x (R \ (-a/2, a/2))
        result -= _contract(f, g, M["x_strip"], M["y_outside_slit"])
    return jnp.exp(M["C"])[:, None, :, None] * result


def inner(f, g):
    # (f_ka, g_lb)_{L2(R^2)}
    return inner_omega(f, g)


def derivative_x(f):
    # d/dx of the family: (Q_x + Q (bx - 2 ax x)) g, with the same Gaussians (no truncation as long as the degree in
    # x is below D - 1)
    Q, ax, bx = f[0], f[1], f[2]
    Ex = jnp.zeros(Q.shape[:2] + (Q.shape[-1],), dtype=Q.dtype)
    Ex = Ex.at[..., 0].set(bx[:, None]).at[..., 1].set(-2 * ax[:, None])
    return (der_x(Q) + mul_x(Q, Ex), *f[1:])


def derivative_y(f):
    Q, ay, by = f[0], f[3], f[4]
    Ey = jnp.zeros(Q.shape[:2] + (Q.shape[-1],), dtype=Q.dtype)
    Ey = Ey.at[..., 0].set(by[:, None]).at[..., 1].set(-2 * ay[:, None])
    return (der_y(Q) + mul_y(Q, Ey), *f[1:])


def _inner_faces(f, g, M, x_faces):
    # Sum over the faces x = x0, y outside the slit. On x = x0 the polynomials reduce to polynomials in y, and the
    # x part of the exponent to the constant -Ax x0^2 + Bx x0 (for the pair).
    D = f[0].shape[-1]
    result = 0
    for x0 in x_faces:
        powers = x0 ** np.arange(D)
        Qf, Qg = jnp.einsum("kamn,m->kan", f[0], powers), jnp.einsum("kamn,m->kan", g[0], powers)
        factor = jnp.exp(M["C"] - M["Ax"] * x0 ** 2 + M["Bx"] * x0)[:, None, :, None]
        result += factor * jnp.einsum("kan,lbq,klnq->kalb", jnp.conj(Qf), Qg, M["y_outside_slit"][:, :, hankel(D)])
    return result


def _inner_ends(f, g, M, y_ends):
    # Sum over the ends y = y0, |x| <= d/2 (as _inner_faces with x and y exchanged)
    D = f[0].shape[-1]
    result = 0
    for y0 in y_ends:
        powers = y0 ** np.arange(D)
        Qf, Qg = jnp.einsum("kamn,n->kam", f[0], powers), jnp.einsum("kamn,n->kam", g[0], powers)
        factor = jnp.exp(M["C"] - M["Ay"] * y0 ** 2 + M["By"] * y0)[:, None, :, None]
        result += factor * jnp.einsum("kam,lbp,klmp->kalb", jnp.conj(Qf), Qg, M["x_strip"][:, :, hankel(D)])
    return result


def inner_gamma(f, g, barrier, moments=None, alpha=0.0):
    # (f_ka, g_lb)_{L2(Gamma)} + alpha (d_tau f_ka, d_tau g_lb)_{L2(Gamma)} on the faces x = +-d/2 (y outside the slit)
    # and ends y = +-a/2 (|x| <= d/2) of the barrier, with the tangential derivative d_tau = d/dy on the faces and
    # d/dx on the ends (L2 plus alpha times the H1 seminorm on Gamma, as in ImplicitHeat2D). The derivatives are
    # families with the same Gaussians, so all terms use the same moments.
    d, a = barrier
    M = pair_moments(f, g, barrier) if moments is None else moments
    faces, ends = (-d / 2, d / 2), (-a / 2, a / 2)
    result = _inner_faces(f, g, M, faces) + _inner_ends(f, g, M, ends)
    if alpha != 0:
        result += alpha * (_inner_faces(derivative_y(f), derivative_y(g), M, faces)
                           + _inner_ends(derivative_x(f), derivative_x(g), M, ends))
    return result


def norm_sq(f, inner_fn=inner):
    # Squared norm of the sum of the family; small norms are not resolved (cancellation, as in the 1D version)
    return jnp.maximum(jnp.real(jnp.sum(inner_fn(f, f))), 0.0)


def evaluate(f, x, y):
    # Sum of the family at the points (x, y) (1D arrays of equal length)
    # Powers by repeated multiplication (x ** 0 would give nan derivatives at x = 0)
    Q, ax, bx, ay, by, c = f
    px, py = [jnp.ones_like(x)], [jnp.ones_like(y)]
    for _ in range(Q.shape[-1] - 1):
        px.append(px[-1] * x)
        py.append(py[-1] * y)
    px, py = jnp.stack(px), jnp.stack(py)
    values = jnp.einsum("kamn,mp,np->kp", Q, px, py)
    return jnp.sum(values * jnp.exp(-ax[:, None] * x ** 2 + bx[:, None] * x - ay[:, None] * y ** 2
                                    + by[:, None] * y + c[:, None]), axis=0)


def free_gaussian_family(ax0, bx0, ay0, by0, amplitude, t, D=5):
    # Exact solution of i u_t = -Delta u on R^2 for u_0 = amplitude * exp(-ax0 x^2 + bx0 x - ay0 y^2 + by0 y): the 1D
    # formulas a = a0/s, b = b0/s, c = i b0^2 t/s - log(s)/2 (s = 1 + 4i a0 t) in each direction
    sx, sy = 1 + 4j * ax0 * t, 1 + 4j * ay0 * t
    c = 1j * bx0 ** 2 * t / sx - 0.5 * jnp.log(sx) + 1j * by0 ** 2 * t / sy - 0.5 * jnp.log(sy)
    Q = jnp.zeros((1, 1, D, D), dtype=jnp.complex128).at[0, 0, 0, 0].set(amplitude)
    return Q, *(jnp.atleast_1d(jnp.asarray(v, dtype=jnp.complex128)) for v in (ax0 / sx, bx0 / sx, ay0 / sy,
                                                                                by0 / sy, c))


class AnalyticThetaSchroedinger2D(ThetaSchroedinger1D):
    # Regularized theta-scheme (theta = 1/2: Crank-Nicolson = implicit midpoint for this linear problem) for
    # i u_t = -Delta u with the 2D Gaussian parametrization; every step solves with Gauss-Newton (Jacobian frozen at
    # p_n)
    #     ||(u_{n+1} - u_n)/tau - i theta Delta u_{n+1} - i (1-theta) Delta u_n||^2_Omega
    #         + |(u_{n+1} - lambda u_n)/tau|^2_Gamma + alpha |d_tau (u_{n+1} - lambda u_n)/tau|^2_Gamma
    #         + regularization,
    # with all integrals evaluated analytically (d_tau: tangential derivative on Gamma, as the H1 boundary term in
    # ImplicitHeat2D). barrier = (d, a): strip width and slit width; None: free space.
    def __init__(self, params, reg_eps, gauss_iter_steps, barrier=None, theta=0.5, lambda_dampening=1.0, n_poly=0,
                 alpha=1.0):
        self.params = params
        self.reg_eps = reg_eps
        self.gauss_iter_steps = gauss_iter_steps
        self.barrier = barrier
        self.theta = theta
        self.lambda_dampening = lambda_dampening
        self.n_poly = n_poly
        self.alpha = alpha

    def make_step(self, tau):
        barrier, n_poly = self.barrier, self.n_poly

        def residual_family(params, weight_u, weight_lap):
            f = solution_family(params, n_poly)
            return (weight_u * f[0] + weight_lap * laplace_family(params, n_poly)[0], *f[1:])

        def step(params):
            params0 = params
            du, du_lap, exponents0 = tangent_polys(params0, n_poly)
            jac = (du / tau - 1j * self.theta * du_lap, *exponents0)
            jac_wall = (du / tau, *exponents0)
            # All families in this step consist of the Gaussians of p_n (Jacobian) and of p (iterate), so there are
            # only two sets of pair moments: (p_n, p_n) here and (p_n, p) in every iteration
            moments0 = pair_moments(jac, jac, barrier)

            system_matrix = (to_matrix(inner_omega(jac, jac, barrier, moments0))
                             + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(params.shape[0]))
            rhs_0 = to_vector(inner_omega(jac, residual_family(params0, -1/tau, -1j*(1-self.theta)), barrier,
                                          moments0))
            if barrier is not None:
                system_matrix += to_matrix(inner_gamma(jac_wall, jac_wall, barrier, moments0, self.alpha))
                # The part of the boundary residual from u_n does not change during the iterations
                u0 = scale(solution_family(params0, n_poly), -self.lambda_dampening/tau)
                rhs_0 += to_vector(inner_gamma(jac_wall, u0, barrier, moments0, self.alpha))
            c, low = jax.scipy.linalg.cho_factor(system_matrix)

            def gauss_newton_iteration(k, params):
                res = residual_family(params, 1/tau, -1j*self.theta)
                moments = pair_moments(jac, res, barrier)
                rhs = to_vector(inner_omega(jac, res, barrier, moments)) + rhs_0
                if barrier is not None:
                    u = scale(solution_family(params, n_poly), 1/tau)
                    rhs += to_vector(inner_gamma(jac_wall, u, barrier, moments, self.alpha))
                rhs += 1/2.0*self.reg_eps**2/tau**2*(params - params0)
                return params + jax.scipy.linalg.cho_solve((c, low), -rhs)

            # lax.fori_loop: compiles in seconds; as fast as the unrolled python loop here
            return jax.lax.fori_loop(0, self.gauss_iter_steps, gauss_newton_iteration, params)

        return jit(step)
