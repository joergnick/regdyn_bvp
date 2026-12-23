import os.path
import time
from functools import partial

import jax
from jax import jit, vmap, numpy as jnp
import numpy as np

from gaussians import gaussian_moments_interval
from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im

jax.config.update("jax_enable_x64", True)

# 1D model problem for the study of the regularized theta-scheme (Gauss-Newton, integrator, ansatz, quadrature):
#     i u_t = -u_xx  on Omega = (-X, X), X = 2,  u(-X) = u(X) = 0,
# initial value a Gaussian packet (width SIGMA, momentum K_MOMENTUM as in the 2D slit) centered at X0, which hits
# the wall x = X at t ~ (X - X0)/(2 K_MOMENTUM) and is reflected. Exact solution by the method of images.
#
# Every time step solves (real parameters q, Gauss-Newton with the Jacobian frozen at q0, k-th update damped by
# damping^k)
#     min_q ||(u(q) - u(q0))/tau - i theta u_xx(q) - i (1-theta) u_xx(q0)||^2_Omega
#           + |(u(q) - lambda u(q0))/tau|^2_{-X, X} + 1/2 eps^2/tau^2 |q - q0|^2
# (as ThetaSchroedinger1D; matrix 3/2 eps^2/tau^2, rhs 1/2 eps^2/tau^2). The integrals over Omega are computed by
# composite Gauss-Legendre quadrature (closed forms available for the Gaussian ansatzes, quad=None).

X = 2.0
DOMAIN = (-X, X)
X0, K_MOMENTUM, SIGMA = -0.5, 4.0, 0.5
IMAGES = 4
T_END = 0.5
RHO = 0.5  # minimal width parameter of the Gaussians, alpha = a^2 + RHO
CACHE = os.path.expanduser("~/.cache/regdyn_bvp")
N_MAX = 5120  # maximal number of time steps of Scheme1D.integrate
COMPILED = {}  # compiled integrators of Scheme1D, per ansatz and scheme variant


# ---------------------------------------------------------------- exact solution

def free_gaussian(y, t):
    # Free flow of the normalized packet exp(-a (y - X0)^2 + i k (y - X0)) = exp(-a y^2 + b y + c):
    # a(t) = a/s, b(t) = b/s, c(t) = c + i b^2 t/s - log(s)/2, s = 1 + 4 i a t
    a = 1 / (2 * SIGMA ** 2)
    b = 2 * a * X0 + 1j * K_MOMENTUM
    c = -a * X0 ** 2 - 1j * K_MOMENTUM * X0 + 0.25 * np.log(2 * a / np.pi)
    s = 1 + 4j * a * t
    return jnp.exp(-a / s * y ** 2 + b / s * y + c + 1j * b ** 2 * t / s - 0.5 * jnp.log(s))


def exact(x, t):
    # odd with respect to x = -X and x = X
    return sum(free_gaussian(x + 4 * X * m, t) - free_gaussian(2 * X - x + 4 * X * m, t)
               for m in range(-IMAGES, IMAGES + 1))


def gauss_legendre(n_panels, n_nodes):
    # composite Gauss-Legendre rule on Omega
    t, w = np.polynomial.legendre.leggauss(n_nodes)
    edges = np.linspace(*DOMAIN, n_panels + 1)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    return jnp.array((mid[:, None] + half[:, None] * t).ravel()), jnp.array((half[:, None] * w).ravel())


X_REF, W_REF = gauss_legendre(128, 8)  # errors and defects (exact to rounding for all ansatzes used here)
X_BORDER = jnp.array(DOMAIN)


def l2(v, w=W_REF):
    return jnp.sqrt(jnp.sum(w * jnp.abs(v) ** 2))


# ---------------------------------------------------------------- ansatzes

DEG = 6  # polynomial coefficients per term: degree 1 + 2 (x^2 from d/dalpha) + 2 (laplacian)
HANKEL = np.add.outer(np.arange(DEG), np.arange(DEG))


def shift(Q, n):
    return jnp.pad(Q, ((0, 0), (n, 0)))[:, :DEG]


def poly_der(Q):
    return jnp.pad(Q[:, 1:] * jnp.arange(1, DEG), ((0, 0), (0, 1)))


def laplace_poly(Q, a, b):
    # (Q e^E)'' = S e^E, E = -a x^2 + b x:  S = Q'' + 2 Q' E' + Q (E'^2 + E''), E' = b - 2 a x
    a, b, Qp = a[:, None], b[:, None], poly_der(Q)
    return (poly_der(Qp) + 2 * b * Qp - 4 * a * shift(Qp, 1) + (b ** 2 - 2 * a) * Q - 4 * a * b * shift(Q, 1)
            + 4 * a ** 2 * shift(Q, 2))


def eval_terms(Q, a, b, x):
    # sum_t Q_t(x) exp(-a_t x^2 + b_t x) for Q (T, DEG) or tangents (T, P, DEG): returns (len(x),) or (len(x), P)
    values = Q[..., -1:] * jnp.ones_like(x)
    for n in range(DEG - 2, -1, -1):
        values = values * x + Q[..., n:n + 1]
    e = jnp.exp(-a[:, None] * x ** 2 + b[:, None] * x)  # (T, M)
    return jnp.einsum("t...m,tm->m...", values, e)


class GaussianAnsatz:
    # K packets  g_j(x) phi_j(x),  g_j = exp(-(a_j^2 + RHO)(x - b_j)^2 + p_j (x - b_j) + zeta_j),  a_j, b_j real,
    # p_j, zeta_j complex, and
    #   "poly":    phi_j = d_j + f_j x                      (d_j, f_j complex)
    #   "dpoly":   (X^2 - x^2) times the cpoly packet (u = 0 at +-X by construction; quadrature only)
    #   "cpoly":   phi_j = sum_{m <= degree} c_jm (x - b_j)^m  (centred at the packet: no x^m ~ |b|^m growth for
    #              packets far from 0; quadrature only)
    #   "fourier": phi_j = sum_{k=0}^{3} c_jk e^{ikx}        (c_jk complex)
    # Real parameters q = [a (K), b (K), Re w, Im w] with the complex parameters w = [p (K), zeta (K), coefficients
    # (K, n_coef)]. As a sum of terms Q_t(x) exp(-A_t x^2 + B_t x): "poly" one term per packet, "fourier" one term
    # per mode (exponent B + ik).
    def __init__(self, kind, K=10, degree=1):
        # degree: of the polynomial phi_j = sum_{m <= degree} c_jm x^m ("poly"; degree 1: d_j + f_j x)
        self.kind, self.K = kind, K
        self.n_coef = degree + 1 if kind in ("poly", "cpoly", "dpoly") else 4
        self.n_complex = K * (2 + self.n_coef)
        self.n_params = 2 * K + 2 * self.n_complex
        self.name = f"gauss_{kind}_K{K}" + (f"_deg{degree}" if kind in ("poly", "cpoly", "dpoly") and degree != 1 else "")
        # positions in q of the parameters of packet j: a, b, Re (p, zeta, coefficients), Im (p, zeta, coefficients)
        j = np.arange(K)[:, None]
        own = np.concatenate([j, K + j, 2 * K + j, 3 * K + j, 4 * K + self.n_coef * j + np.arange(self.n_coef)], 1)
        self.index = np.concatenate([own, own[:, 2:] + self.n_complex], 1)

    def unpack(self, q):
        K = self.K
        w = q[2 * K:2 * K + self.n_complex] + 1j * q[2 * K + self.n_complex:]
        return q[:K], q[K:2 * K], w[:K], w[K:2 * K], w[2 * K:].reshape(K, self.n_coef)

    def terms_exponents(self, q):
        # (Q, A, B) with  g_j phi_j = sum_t Q_t(x) exp(-A_t x^2 + B_t x)
        if self.kind in ("cpoly", "dpoly"):
            raise NotImplementedError("closed-form terms not implemented for cpoly, use quadrature")
        a, b, p, zeta, coef = self.unpack(q)
        alpha = a ** 2 + RHO
        B = 2 * alpha * b + p
        scale = jnp.exp(-alpha * b ** 2 - p * b + zeta)
        if self.kind == "poly":
            if self.n_coef > 2:
                raise NotImplementedError("closed-form terms only for degree 1, use quadrature")
            Q = jnp.zeros((self.K, DEG), dtype=jnp.complex128).at[:, :2].set(scale[:, None] * coef)
            return Q, alpha.astype(jnp.complex128), B
        n = self.n_coef
        Q = jnp.zeros((self.K * n, DEG), dtype=jnp.complex128).at[:, 0].set((scale[:, None] * coef).ravel())
        return Q, jnp.repeat(alpha, n).astype(jnp.complex128), (B[:, None] + 1j * jnp.arange(n)).ravel()

    def terms(self, q):
        # (Q, S, A, B): u = sum_t Q_t e^{E_t}, u_xx = sum_t S_t e^{E_t}
        Q, A, B = self.terms_exponents(q)
        return Q, laplace_poly(Q, A, B), A, B

    def tangents(self, q):
        # (Ju, Jxx, A, B): du/dq_k = sum_t Ju[t, k] e^{E_t}, likewise d(u_xx)/dq_k:
        # d(Q e^E)/dq = (dQ/dq + Q (-x^2 dA/dq + x dB/dq)) e^E
        def tangent(poly_fn):
            Q, (_, A, B) = poly_fn(q), self.terms_exponents(q)
            dQ = jax.jacfwd(poly_fn)(q)  # (T, DEG, P)
            dA = jax.jacfwd(lambda r: self.terms_exponents(r)[1])(q)  # (T, P)
            dB = jax.jacfwd(lambda r: self.terms_exponents(r)[2])(q)
            return (jnp.moveaxis(dQ, 2, 1) - shift(Q, 2)[:, None, :] * dA[..., None]
                    + shift(Q, 1)[:, None, :] * dB[..., None])

        _, A, B = self.terms_exponents(q)
        return (tangent(lambda r: self.terms_exponents(r)[0]),
                tangent(lambda r: laplace_poly(*self.terms_exponents(r))), A, B)

    def packet_pair(self, w, x):
        # one packet and its second derivative at x, w = q[index[j]]:  u_j = phi g, E = log g,
        # u_j'' = (phi'' + 2 phi' E' + phi (E'^2 + E'')) g
        n = self.n_coef
        a, b, c = w[0], w[1], w[2:4 + n] + 1j * w[4 + n:]
        p, zeta, coef = c[0], c[1], c[2:]
        alpha, y = a ** 2 + RHO, x - b
        g = jnp.exp(-alpha * y ** 2 + p * y + zeta)
        dE = -2 * alpha * y + p
        if self.kind in ("poly", "cpoly", "dpoly"):
            m = jnp.arange(n)
            s = x if self.kind == "poly" else y
            phi = jnp.polyval(coef[::-1], s)
            dphi = jnp.polyval((m * coef)[:0:-1], s)
            ddphi = jnp.polyval((m * (m - 1) * coef)[:1:-1], s) if n > 2 else 0.0
        else:
            k = jnp.arange(n)
            e = jnp.exp(1j * k[:, None] * x)
            phi, dphi, ddphi = coef @ e, (1j * k * coef) @ e, (-k ** 2 * coef) @ e
        w0, w2 = phi * g, (ddphi + 2 * dphi * dE + phi * (dE ** 2 - 2 * alpha)) * g
        if self.kind == "dpoly":  # u = (X^2 - x^2) w: u'' = -2 w - 4 x w' + (X^2 - x^2) w''
            w1 = (dphi + phi * dE) * g
            return (X ** 2 - x ** 2) * w0, -2 * w0 - 4 * x * w1 + (X ** 2 - x ** 2) * w2
        return w0, w2

    def u_pair(self, q, x):
        # (u, u_xx) at x
        u, u_xx = vmap(self.packet_pair, (0, None))(q[self.index], x)
        return jnp.sum(u, axis=0), jnp.sum(u_xx, axis=0)

    def u(self, q, x):
        return self.u_pair(q, x)[0]

    def u_xx(self, q, x):
        return self.u_pair(q, x)[1]

    def jacobian(self, q, x, c_u, c_xx):
        # c_u du/dq + c_xx d(u_xx)/dq at x, shape (len(x), P): every parameter acts on its own packet only, so
        # the packet derivatives (forward mode over the few parameters of each packet) are scattered into place
        Ju, Jxx = vmap(jax.jacfwd(self.packet_pair), (0, None))(q[self.index], x)  # (K, M, p)
        J = jnp.moveaxis(c_u * Ju + c_xx * Jxx, 0, 1).reshape(x.shape[0], -1)
        return jnp.zeros((x.shape[0], self.n_params), dtype=jnp.complex128).at[:, self.index.ravel()].set(J)

    def initial_guess(self, seed=0):
        # centers b equidistant in Omega (jittered), widths of u_0 (a^2 + RHO = 1/(2 SIGMA^2)), momentum of u_0,
        # amplitude 0.3: phi = 1 ("poly": d = 1, f = 0; "fourier": c_0 = 1)
        rng = np.random.default_rng(seed)
        K = self.K
        h = 2 * X / K
        b = np.linspace(-X + h / 2, X - h / 2, K) + rng.uniform(-h / 4, h / 4, K)
        a = np.full(K, np.sqrt(1 / (2 * SIGMA ** 2) - RHO))
        coef = np.zeros((K, self.n_coef), dtype=np.complex128)
        coef[:, 0] = 1.0
        w = np.concatenate([np.full(K, 1j * K_MOMENTUM), np.full(K, np.log(0.3)), coef.ravel()])
        return jnp.array(np.concatenate([a, b, w.real, w.imag]))


class NetworkAnsatz:
    # tanh network with real weights, outputs Re u and Im u (make_forward_re_im)
    def __init__(self, width=10, depth=3):
        self.width, self.depth = width, depth
        self.forward, self.n_params = make_forward_re_im(1, width, jnp.tanh, depth)
        self.n_params = int(self.n_params)
        self.forward_laplacian, self._jacobian = make_laplacian_jacobian_re_im(1, width, depth)
        self.name = f"nn_w{width}_d{depth}"

    def u(self, q, x):
        return self.forward(q, x[None, :])[0]

    def u_xx(self, q, x):
        return self.forward_laplacian(q, x[None, :])[1]

    def u_pair(self, q, x):
        return self.forward_laplacian(q, x[None, :])

    def jacobian(self, q, x, c_u, c_xx):
        # c_u du/dq + c_xx d(u_xx)/dq at x, shape (len(x), P) (batched forward Laplacian, NN_complex)
        re, im = self._jacobian(q, x[None, :], c_u, c_xx)
        return re + 1j * im

    def initial_guess(self, seed=0):
        # weights N(0, 1/fan_in), first layer scaled by 3 (oscillations e^{4ix} on (-2, 2)), biases N(0, 1/4)
        rng = np.random.default_rng(seed)
        blocks, fan_in = [], 1
        for i in range(self.depth + 1):
            rows = 2 if i == self.depth else self.width
            scale = 3.0 if i == 0 else 1 / np.sqrt(fan_in)
            blocks += [scale * rng.standard_normal(rows * fan_in), 0.5 * rng.standard_normal(rows)]
            fan_in = self.width
        return jnp.array(np.concatenate(blocks))


def make_ansatz(name):
    kind, *rest = name.split("_")
    if kind == "nn":
        return NetworkAnsatz(int(rest[0][1:]), int(rest[1][1:]))
    return GaussianAnsatz(rest[0], int(rest[1][1:]), int(rest[2][3:]) if len(rest) > 2 else 1)


# ---------------------------------------------------------------- initial fit

def fit_initial_condition(ansatz, steps=4000, seed=0, verbose=True):
    # Levenberg-Marquardt for ||u(q) - u_0||^2_Omega + |u(q)(+-X)|^2 (quadrature X_REF), all parameters, cached
    file = os.path.join(CACHE, f"fit1d_{ansatz.name}_rho{RHO}_x{X0}_k{K_MOMENTUM}_s{SIGMA}_seed{seed}.npy")
    if os.path.exists(file):
        return jnp.array(np.load(file))
    target = exact(X_REF, 0.0)
    sw = jnp.sqrt(W_REF)

    def residual(q):
        r = jnp.concatenate([sw * (ansatz.u(q, X_REF) - target), ansatz.u(q, X_BORDER)])
        return jnp.concatenate([r.real, r.imag])

    @jit
    def proposal(q, mu):
        J = jax.jacfwd(residual)(q)
        return q - jnp.linalg.solve(J.T @ J + mu * jnp.eye(q.shape[0]), J.T @ residual(q))

    loss = jit(lambda q: jnp.sum(residual(q) ** 2))
    q, mu = ansatz.initial_guess(seed), 1.0
    current = loss(q)
    for k in range(steps):
        q_new = proposal(q, mu)
        new = loss(q_new)
        if new < current:
            q, current, mu = q_new, new, max(mu / 3, 1e-12)
        else:
            mu = min(mu * 4, 1e8)
        if verbose and k % 500 == 0:
            print(f"LM step {k}: error {np.sqrt(current):.3e}, mu {mu:.1e}", flush=True)
    os.makedirs(CACHE, exist_ok=True)
    np.save(file, np.asarray(q))
    return q


# ---------------------------------------------------------------- the scheme

def moments(a1, b1, a2, b2):
    # H[t, s, m, n] = int_Omega x^(m+n) conj(e^{E1_t}) e^{E2_s} dx
    A = jnp.conj(a1)[:, None] + a2[None, :]
    B = jnp.conj(b1)[:, None] + b2[None, :]
    return gaussian_moments_interval(A, B, jnp.zeros_like(A), 2 * DEG - 2, *DOMAIN)[:, :, HANKEL]


class Scheme1D:
    # quad=None: closed-form integrals (GaussianAnsatz only), quad=(n_panels, n_nodes): composite Gauss-Legendre.
    # Gauss-Newton: gauss_steps iterations, the k-th update scaled by damping^k, Jacobian frozen at q0 or
    # recomputed in every iteration (recompute_jacobian), or in every recompute_every-th iteration.
    def __init__(self, ansatz, reg_eps, gauss_steps=5, theta=0.5, damping=0.9, recompute_jacobian=False,
                 quad=None, lambda_dampening=1.0, boundary_weight=1.0, recompute_every=None):
        self.ansatz, self.reg_eps, self.gauss_steps, self.theta = ansatz, reg_eps, gauss_steps, theta
        self.damping, self.quad = damping, quad
        self.recompute = recompute_every if recompute_every else (1 if recompute_jacobian else 0)
        self.lam, self.wb = lambda_dampening, boundary_weight

    def make_step(self, tau, reg_eps=None):
        ans, theta, lam, wb = self.ansatz, self.theta, self.lam, self.wb
        reg = (self.reg_eps if reg_eps is None else reg_eps) ** 2 / tau ** 2

        if self.quad is None:
            def assemble(qj):
                Ju, Jxx, a, b = ans.tangents(qj)
                J = Ju / tau - 1j * theta * Jxx
                H = moments(a, b, a, b)
                G = jnp.real(jnp.einsum("tjm,tmk->jk", J.conj(), jnp.einsum("tsmn,skn->tmk", H, J)))
                Jb = eval_terms(Ju / tau, a, b, X_BORDER)  # (2, P)
                return G + wb * jnp.real(Jb.conj().T @ Jb), (J, a, b, Jb)

            def gradient(q, q0, ctx):
                J, a, b, Jb = ctx
                Q, S, a1, b1 = ans.terms(q)
                Q0, S0, a0, b0 = ans.terms(q0)
                R = jnp.concatenate([Q / tau - 1j * theta * S, -Q0 / tau - 1j * (1 - theta) * S0])
                H = moments(a, b, jnp.concatenate([a1, a0]), jnp.concatenate([b1, b0]))
                v = jnp.einsum("tjm,tsmn,sn->j", J.conj(), H, R)
                rb = (ans.u(q, X_BORDER) - lam * ans.u(q0, X_BORDER)) / tau
                return jnp.real(v) + wb * jnp.real(Jb.conj().T @ rb)
        else:
            nodes, weights = gauss_legendre(*self.quad)

            def assemble(qj):
                J = ans.jacobian(qj, nodes, 1 / tau, -1j * theta)
                Jb = ans.jacobian(qj, X_BORDER, 1 / tau, 0.0)
                G = jnp.real(J.conj().T @ (weights[:, None] * J)) + wb * jnp.real(Jb.conj().T @ Jb)
                return G, (J, Jb)

            def gradient(q, q0, ctx):
                J, Jb = ctx
                u, u_xx = ans.u_pair(q, nodes)
                u0, u0_xx = ans.u_pair(q0, nodes)
                r = (u - u0) / tau - 1j * theta * u_xx - 1j * (1 - theta) * u0_xx
                rb = (ans.u(q, X_BORDER) - lam * ans.u(q0, X_BORDER)) / tau
                return jnp.real(J.conj().T @ (weights * r)) + wb * jnp.real(Jb.conj().T @ rb)

        eye = jnp.eye(ans.n_params)

        def update(q, q0, factor, ctx):
            return jax.scipy.linalg.cho_solve(factor, -(gradient(q, q0, ctx) + 0.5 * reg * (q - q0)))

        def step(q0):
            # first iteration at q0, then gauss_steps - 1 iterations in a compiled loop (compile time independent
            # of gauss_steps)
            G, ctx = assemble(q0)
            factor = jax.scipy.linalg.cho_factor(G + 1.5 * reg * eye)
            first = update(q0, q0, factor, ctx)

            lower = factor[1]

            def refresh(q):
                G_k, ctx_k = assemble(q)
                return jax.scipy.linalg.cho_factor(G_k + 1.5 * reg * eye)[0], ctx_k

            def iteration(k, carry):
                # the Jacobian (factor, ctx) is reassembled in the iterations k = 0 mod recompute
                q, _, c, ctx_k = carry
                if self.recompute == 1:
                    c, ctx_k = refresh(q)
                elif self.recompute > 1:
                    c, ctx_k = jax.lax.cond(k % self.recompute == 0, refresh, lambda q: (c, ctx_k), q)
                du = update(q, q0, (c, lower), ctx_k)
                return q + self.damping ** k * du, jnp.linalg.norm(du), c, ctx_k

            q, last, _, _ = jax.lax.fori_loop(1, self.gauss_steps, iteration,
                                              (q0 + first, jnp.linalg.norm(first), factor[0], ctx))
            return q, last / jnp.linalg.norm(first)

        return step

    def defect(self, tau):
        # delta_n: the (unregularized) residual of the step in L2(Omega) and at the boundary points
        ans, theta, lam, wb = self.ansatz, self.theta, self.lam, self.wb

        def delta(q, q0):
            u, u_xx = ans.u_pair(q, X_REF)
            u0, u0_xx = ans.u_pair(q0, X_REF)
            r = (u - u0) / tau - 1j * theta * u_xx - 1j * (1 - theta) * u0_xx
            rb = (ans.u(q, X_BORDER) - lam * ans.u(q0, X_BORDER)) / tau
            return jnp.sqrt(jnp.sum(W_REF * jnp.abs(r) ** 2) + wb * jnp.sum(jnp.abs(rb) ** 2))

        return delta

    def integrate(self, q, steps, T=T_END, n_frames=10):
        # returns the parameters at the n_frames + 1 times T i / n_frames, the defects delta_n and the GN ratios.
        # All steps run in one compiled loop, with tau, eps and the number of steps as arguments, so that it is
        # compiled once per ansatz and scheme variant (COMPILED). A run counts as diverged from the first step with
        # non-finite parameters or a defect above 1e8 on (later frames nan).
        if steps > N_MAX or steps % n_frames:
            raise ValueError(f"steps must be a multiple of n_frames and at most {N_MAX}")
        every = steps // n_frames
        key = (self.ansatz.name, self.gauss_steps, self.damping, self.recompute, self.theta, self.quad, self.lam,
               self.wb, n_frames)
        if key not in COMPILED:
            COMPILED[key] = jit(partial(self._integrate_compiled, n_frames=n_frames))
        frames, defects, ratios, finite = COMPILED[key](q, T / steps, self.reg_eps, every)
        defects, ratios = np.asarray(defects)[:steps], np.asarray(ratios)[:steps]
        bad = ~(np.asarray(finite)[:steps] & np.isfinite(defects) & (defects < 1e8))
        frames = [np.asarray(q)] + list(np.asarray(frames))
        if bad.any():
            first = int(np.argmax(bad))
            frames = frames[:first // every + 1] + [np.full(q.shape, np.nan)] * (n_frames - first // every)
            return frames, list(defects[:first]) + [np.inf], list(ratios[:first]), False
        return frames, list(defects), list(ratios), True

    def _integrate_compiled(self, q, tau, reg_eps, every, n_frames):
        step, delta = self.make_step(tau, reg_eps), self.defect(tau)

        def one(n, carry):
            q, defects, ratios, finite = carry
            q_new, ratio = step(q)
            return (q_new, defects.at[n].set(delta(q_new, q)), ratios.at[n].set(ratio),
                    finite.at[n].set(jnp.all(jnp.isfinite(q_new))))

        def chunk(i, state):
            carry, frames = state
            carry = jax.lax.fori_loop(i * every, (i + 1) * every, one, carry)
            return carry, frames.at[i].set(carry[0])

        carry = (q, jnp.zeros(N_MAX), jnp.zeros(N_MAX), jnp.zeros(N_MAX, dtype=bool))
        (_, defects, ratios, finite), frames = jax.lax.fori_loop(
            0, n_frames, chunk, (carry, jnp.zeros((n_frames, q.shape[0]))))
        return frames, defects, ratios, finite


def run(ansatz_name, eps, N, gauss_steps=5, damping=0.9, recompute_jacobian=False, theta=0.5, quad="default",
        T=T_END, n_frames=10, recompute_every=None):
    # Metrics: L2(Omega) error and norm at the frame times, h sum delta_n, runtimes. quad "default": 16 x 8
    # Gauss-Legendre nodes for all ansatzes
    ansatz = make_ansatz(ansatz_name)
    if quad == "default":
        quad = (16, 8)
    start = time.time()
    q = fit_initial_condition(ansatz, verbose=False)
    fit_time = time.time() - start
    scheme = Scheme1D(ansatz, eps, gauss_steps, theta, damping, recompute_jacobian, quad,
                      recompute_every=recompute_every)
    start = time.time()
    frames, defects, ratios, ok = scheme.integrate(q, N, T, n_frames)
    runtime = time.time() - start
    ts = [T * i / n_frames for i in range(n_frames + 1)]
    u = jit(ansatz.u)
    errors, norms = [], []
    for t, p in zip(ts, frames):
        if np.all(np.isfinite(p)):
            v = u(jnp.array(p), X_REF)
            errors.append(float(l2(v - exact(X_REF, t))))
            norms.append(float(l2(v)))
        else:
            errors.append(float("nan"))
            norms.append(float("nan"))
    if ok and not all(0.5 < n < 2 for n in norms):
        ok = False  # collapsed or blown up without overflow (the exact solution has norm 1)
    return {"ansatz": ansatz_name, "params": ansatz.n_params, "eps": eps, "N": N, "tau": T / N,
            "gauss_steps": gauss_steps, "damping": damping, "recompute": scheme.recompute, "theta": theta,
            "quad": None if quad is None else list(quad), "ok": ok, "t": ts, "error": errors, "norm": norms,
            "defect_sum": float(T / N * np.sum(defects)) if ok else float("nan"),
            "gn_ratio_median": float(np.median(ratios)) if ratios else float("nan"),
            "fit_error": errors[0], "runtime": runtime, "fit_time": fit_time, "frames": [p.tolist() for p in frames]}
