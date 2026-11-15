import jax
from jax import jit, numpy as jnp
import numpy as np
from scipy.special import comb

from schroedinger_1d import ThetaSchroedinger1D

# Sum of K complex Gaussians, each multiplied by a polynomial of degree n_poly:
#     u(x; p) = sum_k (1 + q_1k x + ... + q_nk x^n) exp(-alpha_k x^2 + beta_k x + gamma_k),
#     p = [alpha_1..K, beta_1..K, gamma_1..K, q_11..1K, ..., q_n1..nK] (complex), n_poly = 0 gives plain Gaussians.
# u is holomorphic in p, and u, du/dp, u_xx and du_xx/dp are all of the form  polynomial(x) * Gaussian(x).
# Hence every L2 inner product needed by the Gauss-Newton scheme reduces to Gaussian moments, which are known
# in closed form (for Re alpha > 0): on R via sqrt(pi/A), on an interval via the complex error function.
#
# A "family" is a tuple (Q, a, b, c) describing the functions f_i(x) = Q_i(x) exp(-a_i x^2 + b_i x + c_i), where
# Q has shape (N, DEG) and contains the polynomial coefficients in ascending order.
# A "domain" is either None (the real line) or a tuple (lo, hi) (an interval).

DEG = 7  # polynomials up to degree n_poly + 4 occur (x^2 * u_xx); enough for n_poly <= 2
HANKEL = np.add.outer(np.arange(DEG), np.arange(DEG))


def _weideman_coefficients(N=40):
    # Weideman, "Computation of the complex error function", SIAM J. Numer. Anal. 31 (1994)
    M = 2 * N
    L = np.sqrt(N / np.sqrt(2))
    t = L * np.tan(np.arange(-M + 1, M) * np.pi / M / 2)
    f = np.concatenate([[0], np.exp(-t ** 2) * (L ** 2 + t ** 2)])
    a = np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * M)
    return np.flipud(a[1:N + 1]), L


W_COEFFS, W_L = _weideman_coefficients()


def faddeeva_upper(z):
    # Faddeeva function w(z) = exp(-z^2) erfc(-iz) for Im z >= 0 (relative error ~2e-14 against scipy's wofz)
    Z = (W_L + 1j * z) / (W_L - 1j * z)
    return 2 * jnp.polyval(W_COEFFS, Z) / (W_L - 1j * z) ** 2 + 1 / jnp.sqrt(jnp.pi) / (W_L - 1j * z)


def split_params(params, n_poly=0):
    # Returns alpha, beta, gamma (each of shape (K,)) and the polynomial coefficients q (shape (n_poly, K))
    K = params.shape[0] // (3 + n_poly)
    p = params.ravel()
    return p[:K], p[K:2 * K], p[2 * K:3 * K], p[3 * K:].reshape(n_poly, K)


def make_forward_gaussians(K, n_poly=0):
    # Same signature as the networks: x (1, M) real -> (1, M) complex
    def forward(params, x):
        return evaluate(solution_family(params, n_poly), x[0]).reshape(1, -1)

    return jit(forward), (3 + n_poly) * K


def gaussian_moments(A, B, C, n_max):
    # M_n = int_R x^n exp(-A x^2 + B x + C) dx for n = 0..n_max, using
    # M_0 = sqrt(pi/A) exp(B^2/(4A) + C),  M_{n+1} = (B M_n + n M_{n-1}) / (2A)   (integration by parts)
    m0 = jnp.exp(0.5 * jnp.log(jnp.pi / A) + B ** 2 / (4 * A) + C)
    moments = [m0, B / (2 * A) * m0]
    for n in range(1, n_max):
        moments.append((B * moments[n] + n * moments[n - 1]) / (2 * A))
    return jnp.stack(moments, axis=-1)


def gaussian_moments_interval(A, B, C, n_max, lo, hi):
    # M_n = int_lo^hi x^n exp(-A x^2 + B x + C) dx for n = 0..n_max, from two closed forms:
    #   - the complex error function and integration by parts (accurate unless the interval is short compared to
    #     the distance of the center B/(2A) of the Gaussian: then the recursion amplifies rounding errors),
    #   - the power series of the integrand around the midpoint (accurate on short intervals).
    # The series is used where its terms stay moderate, i.e. |B - 2 A m| h + |A| h^2 < 10 (m midpoint, h half width;
    # with 60 terms accurate to ~1e-13 there). The recursion is accurate (~1e-12) if |B/(2A) - m| <= 1.5 h; on long
    # intervals, wide Gaussian products with centers far outside the interval are covered by neither formula.
    m, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    use_series = jnp.abs(B - 2 * A * m) * h + jnp.abs(A) * h ** 2 < 10
    return jnp.where(use_series[..., None], _moments_interval_series(A, B, C, n_max, lo, hi),
                     _moments_interval_erf(A, B, C, n_max, lo, hi))


def _moments_interval_series(A, B, C, n_max, lo, hi, terms=60):
    # With x = m + s: exp(-A x^2 + B x + C) = exp(C') sum_j p_j s^j, B' = B - 2 A m, C' = C - A m^2 + B m, where
    # (j+1) p_{j+1} = B' p_j - 2 A p_{j-1}. Then int_{-h}^{h} s^q ds = (1 + (-1)^q) h^(q+1) / (q+1), and the
    # moments in x follow from the binomial expansion of (m + s)^n. lo and hi may be arrays (broadcast with A), so
    # several intervals are handled in one call.
    m, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    B_s, C_s = B - 2 * A * m, C - A * m ** 2 + B * m
    q = np.arange(n_max + terms)
    I = (1 + (-1.0) ** q) / (q + 1) * jnp.asarray(h)[..., None] ** (q + 1)  # (..., n_max + terms)

    # S_n = sum_j p_j I_{n + j}, accumulated while the p_j are generated (lax.scan: short compile time; no array of
    # all terms: memory ~ (n_max + 1) instead of terms times the shape of A)
    def add_term(carry, j):
        p_prev, p_j, S = carry
        S = S + p_j[..., None] * jax.lax.dynamic_slice_in_dim(I, j, n_max + 1, axis=-1)
        p_next = (B_s * p_j - 2 * A * p_prev) / (j + 1)
        return (p_j, p_next, S), None

    S0 = jnp.ones_like(B_s)[..., None] * I[..., :n_max + 1]  # p_0 = 1
    (_, _, S), _ = jax.lax.scan(add_term, (jnp.ones_like(B_s), B_s, S0), jnp.arange(1, terms))
    S = jnp.exp(C_s)[..., None] * S
    if np.ndim(m) == 0 and m == 0:
        return S
    n, i = np.meshgrid(np.arange(n_max + 1), np.arange(n_max + 1), indexing="ij")
    binomial = np.where(i <= n, comb(n, i), 0.0)
    m_powers = jnp.asarray(m)[..., None, None] ** np.maximum(n - i, 0)
    return jnp.einsum("...ni,...i->...n", binomial * m_powers, S)


def _moments_interval_erf(A, B, C, n_max, lo, hi):
    # M_0 = F(hi) - F(lo) with the antiderivative F(x) = -1/2 sqrt(pi/A) exp(-A x^2 + B x + C) w(z),
    # z = i sqrt(A) (x - B/(2A)), which follows from erf(-iz) = 1 - exp(-z^2) w(z). For Im z < 0 we use
    # w(z) = 2 exp(-z^2) - w(-z), where exp(-A x^2 + B x + C - z^2) = exp(B^2/(4A) + C) is the Gaussian's peak.
    # Writing everything in terms of w avoids the overflow of erf for complex arguments.
    # The peak terms 2 exp(B^2/(4A) + C) cancel exactly if both endpoints lie on the same side (center of the
    # Gaussian outside the interval); they are only added if the sides differ, which avoids the cancellation.
    def F(x):
        z = 1j * jnp.sqrt(A) * (x - B / (2 * A))
        upper = jnp.imag(z) >= 0
        e_w = jnp.exp(-A * x ** 2 + B * x + C) * faddeeva_upper(jnp.where(upper, z, -z))
        return jnp.where(upper, e_w, -e_w), jnp.where(upper, 0.0, 1.0)

    # Integration by parts now has boundary terms:  M_{n+1} = (B M_n + n M_{n-1} - [x^n exp(...)]_lo^hi) / (2A)
    e_hi = jnp.exp(-A * hi ** 2 + B * hi + C)
    e_lo = jnp.exp(-A * lo ** 2 + B * lo + C)
    (s_hi, lower_hi), (s_lo, lower_lo) = F(hi), F(lo)
    peak = jnp.where(lower_hi != lower_lo, 2 * jnp.exp(B ** 2 / (4 * A) + C) * (lower_hi - lower_lo), 0.0)
    moments = [-0.5 * jnp.sqrt(jnp.pi / A) * (s_hi - s_lo + peak)]
    for n in range(n_max):
        previous = n * moments[n - 1] if n > 0 else 0
        moments.append((B * moments[n] + previous - (hi ** n * e_hi - lo ** n * e_lo)) / (2 * A))
    moments = jnp.stack(moments, axis=-1)
    # For |A| -> 0 (Gaussian products with centers far outside the interval, admissible on a bounded domain)
    # exp(B^2/(4A)) can overflow during the Gauss-Newton iterations; such values are capped.
    return jnp.where(jnp.isfinite(moments), moments, 1e6)


def inner(f, g, domain=None):
    # Matrix of L2 inner products (f_i, g_j) = int conj(f_i) g_j dx over the domain, shape (N_f, N_g)
    (Qf, af, bf, cf), (Qg, ag, bg, cg) = f, g
    A = jnp.conj(af)[:, None] + ag[None, :]
    B = jnp.conj(bf)[:, None] + bg[None, :]
    C = jnp.conj(cf)[:, None] + cg[None, :]
    if domain is None:
        M = gaussian_moments(A, B, C, 2 * DEG - 2)
    else:
        M = gaussian_moments_interval(A, B, C, 2 * DEG - 2, *domain)
    return jnp.einsum("im,jn,ijmn->ij", jnp.conj(Qf), Qg, M[:, :, HANKEL])


def norm_sq(f, domain=None):
    # Squared L2 norm of the sum of all functions in the family. The sum over the O(1) inner products cancels for
    # small norms, so norms below ~1e-8 are not resolved (and the sum can be slightly negative).
    return jnp.maximum(jnp.real(jnp.sum(inner(f, f, domain))), 0.0)


def concat(*families):
    return tuple(jnp.concatenate(parts) for parts in zip(*families))


def evaluate_each(f, x):
    # Every function of the family evaluated at x (1D array), shape (N, len(x))
    # Horner's scheme (x ** 0 would give nan derivatives in x at x = 0)
    Q, a, b, c = f
    values = Q[:, -1:] * jnp.ones_like(x)
    for n in range(DEG - 2, -1, -1):
        values = values * x + Q[:, n:n + 1]
    return values * jnp.exp(-a[:, None] * x ** 2 + b[:, None] * x + c[:, None])


def evaluate(f, x):
    # Sum of the family evaluated at x (1D array)
    return jnp.sum(evaluate_each(f, x), axis=0)


def transform(f, s, d):
    # The family composed with x -> s x + d, s = +-1:
    #   Q(s x + d) exp(-a (s x + d)^2 + b (s x + d) + c) = Q~(x) exp(-a x^2 + s (b - 2 a d) x - a d^2 + b d + c)
    Q, a, b, c = f
    n, m = np.meshgrid(np.arange(DEG), np.arange(DEG), indexing="ij")
    T = np.where(n >= m, comb(n, m) * float(d) ** np.maximum(n - m, 0) * float(s) ** m, 0.0)
    return Q @ T, a, s * (b - 2 * a * d), -a * d ** 2 + b * d + c


def shift(Q, n):
    # Multiplication of the polynomials by x^n
    return jnp.pad(Q, ((0, 0), (n, 0)))[:, :DEG]


def poly_der(Q):
    return jnp.pad(Q[:, 1:] * jnp.arange(1, DEG), ((0, 0), (0, 1)))


def poly_mul(P, Q):
    # Row-wise product, truncated to degree DEG-1
    return sum(P[:, i:i + 1] * shift(Q, i) for i in range(DEG))


def solution_family(params, n_poly=0):
    # The terms R_k(x) exp(-alpha_k x^2 + beta_k x + gamma_k) of u(p), with R_k = 1 + q_1k x + ... + q_nk x^n
    a, b, c, q = split_params(params, n_poly)
    R = jnp.zeros((a.shape[0], DEG), dtype=jnp.complex128).at[:, 0].set(1.0).at[:, 1:n_poly + 1].set(q.T)
    return R, a, b, c


def laplace_family(params, n_poly=0):
    # u_xx = sum_k S_k g_k with S = R'' + 2 R' E' + R (E'' + E'^2), E = -alpha x^2 + beta x + gamma the exponent
    R, a, b, c = solution_family(params, n_poly)
    dE = jnp.zeros_like(R).at[:, 0].set(b).at[:, 1].set(-2 * a)
    dR = poly_der(R)
    S = poly_der(dR) + 2 * poly_mul(dR, dE) + poly_mul(R, poly_mul(dE, dE)) - 2 * a[:, None] * R
    return S, a, b, c


def tangent_polys(params, n_poly=0):
    # Polynomials of du/dp_j and d(u_xx)/dp_j, j = 1..len(p), with respect to the Gaussian g_k(j) of parameter j.
    # d(Q g)/dp = (dQ/dp + Q * dE/dp) g, where dE/dp = -x^2, x, 1 for alpha, beta, gamma and 0 for q.
    # dQ/dp is computed by (holomorphic) automatic differentiation of the coefficient maps.
    a, b, c, _ = split_params(params, n_poly)
    K, P = a.shape[0], params.shape[0]
    k, kind = np.arange(P) % K, (np.arange(P) // K)[:, None]

    def times_dE(Q):
        return jnp.where(kind == 0, -shift(Q, 2), jnp.where(kind == 1, shift(Q, 1), jnp.where(kind == 2, Q, 0)))

    def tangent(family_fn):
        Q = family_fn(params, n_poly)[0]
        dQ = jax.jacfwd(lambda p: family_fn(p, n_poly)[0], holomorphic=True)(params)[..., 0]  # (K, DEG, P)
        return dQ[k, :, np.arange(P)] + times_dE(Q[k])

    return tangent(solution_family), tangent(laplace_family), (a[k], b[k], c[k])


def fit_initial_condition_analytic(params, target, iter_steps, eps=1.0, domain=None, n_poly=0):
    # Levenberg-Marquardt for min_p ||u(p) - u_0||^2_{L2} (+ |u(p) - u_0|^2 at the endpoints of an interval),
    # where u_0 is given as a family. All integrals are computed exactly.
    xx_border = None if domain is None else jnp.array(domain, dtype=jnp.float64)

    def residual(p):
        Q, a, b, c = target
        return concat(solution_family(p, n_poly), (-Q, a, b, c))

    def loss(p):
        l = norm_sq(residual(p), domain)
        if domain is not None:
            l += jnp.sum(jnp.abs(evaluate(residual(p), xx_border)) ** 2)
        return l

    def proposal(p, eps):
        du, _, gaussians = tangent_polys(p, n_poly)
        jac = (du, *gaussians)
        system_matrix = inner(jac, jac, domain) + eps ** 2 * jnp.eye(p.shape[0])
        rhs = -jnp.sum(inner(jac, residual(p), domain), axis=1, keepdims=True)
        if domain is not None:
            jac_border = evaluate_each(jac, xx_border)
            system_matrix += jac_border.conj() @ jac_border.T
            rhs -= jac_border.conj() @ evaluate(residual(p), xx_border).reshape(-1, 1)
        return p + jnp.linalg.solve(system_matrix, rhs)

    loss, proposal = jit(loss), jit(proposal)
    current_loss = loss(params)
    for k in range(iter_steps):
        params_new = proposal(params, eps)
        new_loss = loss(params_new)
        if new_loss < current_loss:
            params, current_loss, eps = params_new, new_loss, max(eps / 2, 1e-8)
        else:
            eps = min(eps * 4, 1e4)
        if k % 500 == 0:
            print(f"LM step {k}, L2 error: {jnp.sqrt(current_loss):.3e}, eps: {eps:.1e}")
    return params


class AnalyticThetaSchroedinger1D(ThetaSchroedinger1D):
    # Same regularized theta-scheme as ThetaSchroedinger1D, but with all integrals evaluated exactly for the
    # Gaussian parametrization. domain=None: the real line, without boundary terms. domain=(lo, hi): the interval,
    # with the boundary term |(u(p) - lambda*u(p0))/tau|^2 at lo and hi (homogeneous Dirichlet bc for lambda=1 and
    # an initial value that vanishes at the boundary).
    def __init__(self, xx_plot, params, reg_eps, gauss_iter_steps, theta=0.5, domain=None, lambda_dampening=1.0,
                 n_poly=0):
        self.params = params
        self.n_poly = n_poly
        self.forward, _ = make_forward_gaussians(params.shape[0] // (3 + n_poly), n_poly)
        self.xx_plot = xx_plot
        self.reg_eps = reg_eps
        self.gauss_iter_steps = gauss_iter_steps
        self.theta = theta
        self.domain = domain
        self.lambda_dampening = lambda_dampening

    def make_step(self, tau):
        domain = self.domain
        n_poly = self.n_poly
        xx_border = None if domain is None else jnp.array(domain, dtype=jnp.float64)

        def residual_family(params, weight_u, weight_u_xx):
            # weight_u * u(p) + weight_u_xx * u_xx(p) as a family
            R, a, b, c = solution_family(params, n_poly)
            S = laplace_family(params, n_poly)[0]
            return weight_u * R + weight_u_xx * S, a, b, c

        def step(params):
            params0 = params

            # Columns of the (frozen) Jacobian of the residual: du/dp / tau - i theta du_xx/dp
            du, du_xx, gaussians0 = tangent_polys(params0, n_poly)
            jac = (du / tau - 1j * self.theta * du_xx, *gaussians0)

            system_matrix = inner(jac, jac, domain) + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(params.shape[0])
            if domain is not None:
                # Shape (len(p), 2): du/dp / tau at both endpoints
                eval_dparam_border = evaluate_each((du / tau, *gaussians0), xx_border)
                system_matrix += eval_dparam_border.conj() @ eval_dparam_border.T
                u0_border = evaluate(solution_family(params0, n_poly), xx_border)
            c, low = jax.scipy.linalg.cho_factor(system_matrix)

            # Residual part from the previous time step: -u(p0)/tau - i (1-theta) u_xx(p0)
            res0 = residual_family(params0, -1/tau, -1j*(1-self.theta))
            rhs_l2_0 = jnp.sum(inner(jac, res0, domain), axis=1, keepdims=True)

            for k in range(self.gauss_iter_steps):
                res = residual_family(params, 1/tau, -1j*self.theta)
                rhs = jnp.sum(inner(jac, res, domain), axis=1, keepdims=True) + rhs_l2_0

                if domain is not None:
                    rhs_eval_border = 1/tau*(evaluate(solution_family(params, n_poly), xx_border)
                                             - self.lambda_dampening*u0_border)
                    rhs += eval_dparam_border.conj() @ rhs_eval_border.reshape(-1, 1)

                rhs += 1/2.0*self.reg_eps**2/tau**2*(params - params0)
                params = params + jax.scipy.linalg.cho_solve((c, low), -rhs)

            return params

        return jit(step)
