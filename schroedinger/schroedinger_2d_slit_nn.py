import os.path
import pickle
import time

from NN_complex import make_forward_re_im, make_laplacian_jacobian_re_im
from schroedinger_1d import FOLDER_2D as FOLDER
from schroedinger_2d_slit import X0, K_MOMENTUM, SIGMA, SLIT, STRIP, fd_reference_cached
import jax
from jax import jit, vmap, random, numpy as jnp
import numpy as np
import scipy.linalg
import scipy.linalg.blas
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# Single-slit experiment of schroedinger_2d_slit (same initial packet, barrier and finite difference reference) with
# the network NN_complex.make_forward_re_im (4 hidden tanh layers, real weights, outputs Re u and Im u) instead of
# Gaussians. As u is not holomorphic in the real parameters, Gauss-Newton uses Re(J^H J) dp = -Re(J^H r). The domain is truncated to the box BOX minus the two strips, with homogeneous
# Dirichlet bc on the outer edges as well (the solution is negligible there for t <= 0.5). All integrals are computed
# with composite Gauss-Legendre quadrature on panels aligned with the barrier (so the panels cover exactly Omega).
# Every step minimizes (Gauss-Newton with the Jacobian frozen at p_n, damped by damping^k, regularized)
#     ||(u_{n+1} - u_n)/tau - i Delta (theta u_{n+1} + (1 - theta) u_n)||^2_Omega + ||(u_{n+1} - u_n)/tau||^2_Gamma
#         + alpha ||d_tau (u_{n+1} - u_n)/tau||^2_Gamma + 1/2 eps^2/tau^2 |p - p_n|^2.

BOX = (-9.0, 6.0, -6.0, 6.0)


def gram_blas(A):
    # A^T A for a tall real matrix A (rows: weighted real and imaginary parts of the Jacobian), with the BLAS of
    # scipy (Accelerate on macOS, ~4x faster than the XLA CPU matrix product): dsyrk computes one triangle
    def host(A):
        G = scipy.linalg.blas.dsyrk(1.0, np.asarray(A).T)  # A.T is Fortran ordered: no copy; G = A^T A (upper)
        return np.triu(G) + np.triu(G, 1).T
    n = A.shape[1]
    return jax.pure_callback(host, jax.ShapeDtypeStruct((n, n), A.dtype), A)


def gauss_legendre_panels(breaks, n_nodes, panel):
    # Composite Gauss-Legendre rule on the union of the intervals [breaks[i], breaks[i+1]], each split into panels
    # of length <= panel with n_nodes nodes per panel
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    xs, ws = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        edges = np.linspace(lo, hi, int(np.ceil((hi - lo) / panel - 1e-9)) + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            xs.append((a + b) / 2 + (b - a) / 2 * nodes)
            ws.append((b - a) / 2 * weights)
    return np.concatenate(xs), np.concatenate(ws)


def quadrature_omega(n_nodes=5, panel=0.5):
    # Omega = BOX minus [-d/2, d/2] x (|y| >= a/2): tensor rules on the columns left of, in and right of the barrier.
    # Returns the nodes (2, M) and the weights (M, 1).
    x0, x1, y0, y1 = BOX
    d, a = STRIP / 2, SLIT / 2
    full_y = gauss_legendre_panels([y0, -a, a, y1], n_nodes, panel)
    pieces = [(gauss_legendre_panels([x0, -d], n_nodes, panel), full_y),
              (gauss_legendre_panels([-d, d], n_nodes, panel), gauss_legendre_panels([-a, a], n_nodes, panel)),
              (gauss_legendre_panels([d, x1], n_nodes, panel), full_y)]
    xs, ws = [], []
    for (gx, wx), (gy, wy) in pieces:
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        xs.append(np.stack([X.ravel(), Y.ravel()]))
        ws.append(np.outer(wx, wy).ravel())
    return jnp.array(np.concatenate(xs, axis=1)), jnp.array(np.concatenate(ws)).reshape(-1, 1)


def quadrature_gamma(n_nodes=5, panel=0.5):
    # Gamma = boundary of Omega: the faces x = +-d/2 (|y| >= a/2) and ends y = +-a/2 (|x| <= d/2) of the strips, and
    # the edges of the box (without the parts in the strips). Returns the nodes (2, M), the weights (M, 1) and the
    # direction of the tangent (0: x, 1: y) per node.
    x0, x1, y0, y1 = BOX
    d, a = STRIP / 2, SLIT / 2
    segments = [  # (fixed coordinate, its value, breaks of the other coordinate)
        (0, -d, [y0, -a]), (0, -d, [a, y1]), (0, d, [y0, -a]), (0, d, [a, y1]),
        (1, -a, [-d, d]), (1, a, [-d, d]),
        (0, x0, [y0, y1]), (0, x1, [y0, y1]),
        (1, y0, [x0, -d]), (1, y0, [d, x1]), (1, y1, [x0, -d]), (1, y1, [d, x1])]
    xs, ws, tangent = [], [], []
    for axis, value, breaks in segments:
        g, w = gauss_legendre_panels(breaks, n_nodes, panel)
        points = np.full((2, len(g)), value)
        points[1 - axis] = g
        xs.append(points)
        ws.append(w)
        tangent.append(np.full(len(g), 1 - axis))
    return (jnp.array(np.concatenate(xs, axis=1)), jnp.array(np.concatenate(ws)).reshape(-1, 1),
            np.concatenate(tangent))


def initial_condition(x):
    return (jnp.exp(-((x[0] - X0) ** 2 + x[1] ** 2) / (2 * SIGMA ** 2) + 1j * K_MOMENTUM * x[0])
            / (np.sqrt(np.pi) * SIGMA))


def network_derivatives(forward):
    # Pointwise u, grad u and Delta u of the network (x real, forward differentiation in x), and their derivatives
    # with respect to the real parameters (reverse differentiation of the real and imaginary part, one point at a
    # time; lax.map in batches keeps the memory small).
    def u(p, x):
        return forward(p, x.reshape(2, 1))[0, 0]

    def grad_x(p, x):
        return jax.jacfwd(u, argnums=1)(p, x)

    def laplace(p, x):
        return jnp.trace(jax.jacfwd(grad_x, argnums=1)(p, x))

    def batched(fn, batch_size=512):
        def apply(p, xx):
            return jax.lax.map(lambda x: fn(p, x), xx.T, batch_size=batch_size)
        return apply

    def d_param(fn):
        # d fn / dp = d Re fn / dp + i d Im fn / dp, shape fn.shape + (n_params,)
        def derivative(p, x):
            jac = jax.jacrev(lambda q: (lambda z: jnp.stack([jnp.real(z), jnp.imag(z)]))(fn(q, x)))(p)
            return jac[0] + 1j * jac[1]
        return derivative

    return {"u": batched(u), "grad": batched(grad_x), "laplace": batched(laplace),
            "du": batched(d_param(u)), "dlaplace": batched(d_param(laplace)), "dgrad": batched(d_param(grad_x))}


class ThetaSchroedingerNN2D:
    def __init__(self, params, forward, reg_eps, gauss_iter_steps, theta=0.5, lambda_dampening=1.0, alpha=1.0,
                 damping=0.9, n_nodes=5, panel=0.5, recompute_jacobian=False, batched=None, quadrature=None,
                 operator=None):
        # operator: (D, W) for u_t = i (D Delta u - W(x) u) (W(x) of the nodes x (2, M)) instead of u_t = i Delta u
        # batched: (forward_laplacian, jacobian) of NN_complex.make_laplacian_jacobian_re_im: u, Delta u and the
        # volume Jacobian for all nodes at once in closed form (same values as the autodiff of network_derivatives)
        self.batched = batched
        self.operator = operator
        # recompute_jacobian: Gauss-Newton with the Jacobian (and system matrix) of the current iterate instead of
        # the Jacobian frozen at p_n
        self.recompute_jacobian = recompute_jacobian
        self.params = params
        self.reg_eps = reg_eps
        self.gauss_iter_steps = gauss_iter_steps
        self.theta = theta
        self.lambda_dampening = lambda_dampening
        self.alpha = alpha
        self.damping = damping
        self.fn = network_derivatives(forward)
        # quadrature: (nodes, weights) of Omega and (nodes, weights, tangent directions) of Gamma as returned by
        # quadrature_omega and quadrature_gamma, for other geometries (default: the slit)
        if quadrature is None:
            quadrature = quadrature_omega(n_nodes, panel) + quadrature_gamma(n_nodes, panel)
        self.xx, self.w, self.xx_border, self.w_border, self.tangent = quadrature
        # the volume Jacobian is assembled in chunks of nodes (memory); padded with nodes of weight 0
        self.chunk = 1024
        pad = -self.xx.shape[1] % self.chunk
        self.xx = jnp.concatenate([self.xx, jnp.repeat(self.xx[:, :1], pad, axis=1)], axis=1)
        self.w = jnp.concatenate([self.w, jnp.zeros((pad, 1))])
        self.sqrt_w = jnp.sqrt(self.w)

    def make_step(self, tau):
        fn, xx, w, xb, wb = self.fn, self.xx, self.w, self.xx_border, self.w_border
        rows = jnp.arange(xb.shape[1])

        def tangential(grad):
            # (M, 2, ...) -> derivative along the boundary at every node; tangent: axis index (M,) or unit vector (M, 2)
            if np.ndim(self.tangent) == 2:
                return jnp.einsum("mi,mi...->m...", jnp.asarray(self.tangent, dtype=grad.real.dtype), grad)
            return grad[rows, self.tangent]

        def gram(J, weights):
            # Re(J^H W J) = Re(J)^T W Re(J) + Im(J)^T W Im(J), in real arithmetic
            return jnp.real(J).T @ (weights * jnp.real(J)) + jnp.imag(J).T @ (weights * jnp.imag(J))

        def project(J, weights, r):
            # Re(J^H W r)
            return jnp.real(J).T @ (weights[:, 0] * jnp.real(r)) + jnp.imag(J).T @ (weights[:, 0] * jnp.imag(r))

        def weighted_parts(v):
            # sqrt(w) [Re v; Im v] chunk by chunk, in the row order of volume_jacobian
            v = (self.sqrt_w[:, 0] * v).reshape(-1, 1, self.chunk)
            return jnp.concatenate([jnp.real(v), jnp.imag(v)], axis=1).reshape(-1)

        def u_laplace(p, x):
            # u and A u (A = Delta, or D Delta - W with operator)
            u, lap = self.batched[0](p, x) if self.batched is not None else (fn["u"](p, x), fn["laplace"](p, x))
            if self.operator is not None:
                lap = self.operator[0] * lap - self.operator[1](x) * u
            return u, lap

        def coefficients(x):
            # J = a du + b d(Delta u): a = 1 / tau, b = -i theta (with operator: a = 1 / tau + i theta W, b = -i theta D)
            if self.operator is None:
                return 1 / tau, -1j * self.theta
            return 1 / tau + 1j * self.theta * self.operator[1](x), -1j * self.theta * self.operator[0]

        def volume_jacobian(p):
            # chunk by chunk (memory): the Jacobian J of the volume residual, stored once as the real matrix
            # A = sqrt(w) [Re J; Im J] (rows interleaved per chunk), and Re(J^H W J) = A^T A (gram_blas)
            n = p.shape[0]
            chunks = (xx.reshape(2, -1, self.chunk).transpose(1, 0, 2), self.sqrt_w.reshape(-1, self.chunk, 1))

            def body(carry, chunk):
                x, sw = chunk
                a, b = coefficients(x)
                if self.batched is not None:
                    return carry, sw * self.batched[1](p, x, a, b)
                J = (a * fn["du"](p, x).T).T + b * fn["dlaplace"](p, x)
                return carry, jnp.stack([sw * jnp.real(J), sw * jnp.imag(J)])

            _, A = jax.lax.scan(body, None, chunks)
            A = A.reshape(-1, n)
            return A, gram_blas(A)

        def jacobians(p):
            jac, G = volume_jacobian(p)
            jac_b = fn["du"](p, xb) / tau
            jac_t = tangential(fn["dgrad"](p, xb)) / tau
            system_matrix = (G + gram(jac_b, wb) + self.alpha * gram(jac_t, wb)
                             + 3/2.0*self.reg_eps**2/tau**2*jnp.eye(p.shape[0]))
            return jac, jac_b, jac_t, jax.scipy.linalg.cho_factor(system_matrix)

        def project_volume(A, r):
            # Re(J^H W r) = A^T sqrt(w) [Re r; Im r]
            return A.T @ weighted_parts(r)

        def step(params):
            params0 = params.ravel()
            p0 = params0
            jac, jac_b, jac_t, (c, low) = jacobians(p0)

            u0, lap0 = u_laplace(p0, xx)
            u0_b, ut0_b = fn["u"](p0, xb), tangential(fn["grad"](p0, xb))
            p = p0
            updates = []
            for k in range(self.gauss_iter_steps):
                if self.recompute_jacobian and k > 0:
                    jac, jac_b, jac_t, (c, low) = jacobians(p)
                u, lap = u_laplace(p, xx)
                r = (u - u0) / tau - 1j * self.theta * lap - 1j * (1 - self.theta) * lap0
                r_b = (fn["u"](p, xb) - self.lambda_dampening * u0_b) / tau
                r_t = (tangential(fn["grad"](p, xb)) - self.lambda_dampening * ut0_b) / tau
                rhs = (project_volume(jac, r) + project(jac_b, wb, r_b) + self.alpha * project(jac_t, wb, r_t)
                       + 1/2.0*self.reg_eps**2/tau**2*(p - p0))
                update = jax.scipy.linalg.cho_solve((c, low), -rhs)
                updates.append(jnp.linalg.norm(update))
                p = p + self.damping ** k * update
            # convergence indicator of the Gauss-Newton iteration: |last update| / |first update|
            return p.reshape(-1, 1), updates[-1] / updates[0]

        if self.batched is None:
            return jit(step)

        # Batched path: JAX (jit) computes the Jacobian and the residuals, the dense linear algebra on the stored
        # Jacobian (Gram matrix, projections) runs in the BLAS of scipy/numpy (Accelerate), which is ~4x (Gram)
        # and ~5x (projections) faster than the XLA CPU kernels. np.asarray shares the memory of the jax arrays.
        @jit
        def assemble(p):
            A = volume_jacobian_rows(p)
            jac_b = fn["du"](p, xb) / tau
            jac_t = tangential(fn["dgrad"](p, xb)) / tau
            boundary = gram(jac_b, wb) + self.alpha * gram(jac_t, wb)
            return A, jac_b, jac_t, boundary

        def volume_jacobian_rows(p):
            chunks = (xx.reshape(2, -1, self.chunk).transpose(1, 0, 2), self.sqrt_w.reshape(-1, self.chunk, 1))
            _, A = jax.lax.scan(lambda c, ch: (c, ch[1] * self.batched[1](p, ch[0], *coefficients(ch[0]))), None, chunks)
            return A.reshape(-1, p.shape[0])

        @jit
        def start_values(p0):
            u0, lap0 = u_laplace(p0, xx)
            return u0, lap0, fn["u"](p0, xb), tangential(fn["grad"](p0, xb))

        @jit
        def residuals(p, p0, jac_b, jac_t, u0, lap0, u0_b, ut0_b):
            # the weighted volume residual (projected on the host) and the boundary and regularization part of rhs
            u, lap = u_laplace(p, xx)
            r = (u - u0) / tau - 1j * self.theta * lap - 1j * (1 - self.theta) * lap0
            r_b = (fn["u"](p, xb) - self.lambda_dampening * u0_b) / tau
            r_t = (tangential(fn["grad"](p, xb)) - self.lambda_dampening * ut0_b) / tau
            rest = (project(jac_b, wb, r_b) + self.alpha * project(jac_t, wb, r_t)
                    + 1/2.0*self.reg_eps**2/tau**2*(p - p0))
            return weighted_parts(r), rest

        def factorize(p):
            A, jac_b, jac_t, boundary = assemble(p)
            A_host = np.asarray(A)
            G = scipy.linalg.blas.dsyrk(1.0, A_host.T)
            G = np.triu(G) + np.triu(G, 1).T + np.asarray(boundary) + 3/2.0*self.reg_eps**2/tau**2*np.eye(p.shape[0])
            return A_host, jac_b, jac_t, scipy.linalg.cho_factor(G)

        def step_host(params):
            p0 = params.ravel()
            try:
                A_host, jac_b, jac_t, factor = factorize(p0)
            except (np.linalg.LinAlgError, ValueError):  # diverged (non-finite or indefinite system matrix)
                return jnp.full_like(params, jnp.nan), np.nan
            start = start_values(p0)
            p = np.asarray(p0)
            updates = []
            for k in range(self.gauss_iter_steps):
                if self.recompute_jacobian and k > 0:
                    try:
                        A_host, jac_b, jac_t, factor = factorize(jnp.asarray(p))
                    except (np.linalg.LinAlgError, ValueError):
                        return jnp.full_like(params, jnp.nan), np.nan
                rv, rest = residuals(jnp.asarray(p), p0, jac_b, jac_t, *start)
                rhs = A_host.T @ np.asarray(rv) + np.asarray(rest)
                update = scipy.linalg.cho_solve(factor, -rhs)
                updates.append(np.linalg.norm(update))
                p = p + self.damping ** k * update
            return jnp.asarray(p).reshape(-1, 1), updates[-1] / updates[0]

        return step_host

    def integrate(self, steps, time_bound, save_frames=4, callback=None):
        # callback(frame, t, params) is called at every saved frame (e.g. to plot during the run)
        saved = []
        self.gn_ratios = []
        self.recomputed = []
        tau = time_bound / steps
        step = self.make_step(tau)
        for i in range(steps):
            params, ratio = step(self.params)
            for _ in range(2):
                # a non-finite step is recomputed from the same state (twice at most): two q10 runs produced a NaN
                # that the recomputation from the saved state did not reproduce; a genuine blow-up repeats
                if jnp.all(jnp.isfinite(params)):
                    break
                print(f"step {i} non-finite, recomputed", flush=True)
                self.recomputed.append(i)
                params, ratio = step(self.params)
            self.params = params
            self.gn_ratios.append(float(ratio))
            if i % 10 == 0:
                print(f"integration step {i}, GN |last update|/|first update| {ratio:.2e}", flush=True)
            if (i + 1) % (steps // save_frames) == 0:
                saved.append(self.params)
                if callback is not None:
                    callback(len(saved), (i + 1) * tau, self.params)
            if not jnp.all(jnp.isfinite(self.params)):
                # diverged: the remaining frames are NaN
                print(f"diverged at step {i}", flush=True)
                saved += [jnp.full_like(self.params, jnp.nan)] * (save_frames - len(saved))
                break
        return saved


def fit_initial_condition_2d(forward, params, xx, w, target_function, iter_steps, eps=1.0, tol=0.0, batched=None):
    # Levenberg-Marquardt as schroedinger_1d.fit_initial_condition, with the batched Jacobian of network_derivatives
    # (the forward mode Jacobian of all nodes at once does not fit into memory here). Stops once the L2 error < tol.
    fn = network_derivatives(forward)
    target = target_function(xx)

    @jit
    def loss(p):
        return jnp.sum(w[:, 0] * jnp.abs(target - fn["u"](p, xx)) ** 2)

    @jit
    def proposal(p, eps):
        res = target - fn["u"](p, xx)
        if batched is not None:
            # A = sqrt(w) [Re du; Im du], Re(J^H W J) = A^T A (BLAS), Re(J^H W res) = A^T sqrt(w) [Re res; Im res]
            sw = jnp.sqrt(w[:, 0])
            A = (batched[1](p, xx, 1.0, 0.0) * sw[None, :, None]).reshape(-1, p.shape[0])
            system_matrix = gram_blas(A) + eps ** 2 * jnp.eye(p.shape[0])
            return p + jnp.linalg.solve(system_matrix, A.T @ jnp.concatenate([sw * jnp.real(res), sw * jnp.imag(res)]))
        jac = fn["du"](p, xx)
        system_matrix = jnp.real(jac.conj().T @ (w * jac)) + eps ** 2 * jnp.eye(p.shape[0])
        return p + jnp.linalg.solve(system_matrix, jnp.real(jac.conj().T @ (w[:, 0] * res)))

    params = params.ravel()
    current_loss = loss(params)
    for k in range(iter_steps):
        params_new = proposal(params, eps)
        new_loss = loss(params_new)
        if new_loss < current_loss:
            params, current_loss, eps = params_new, new_loss, max(eps / 2, 1e-8)
        else:
            eps = min(eps * 4, 1e4)
        if k % 20 == 0:
            print(f"LM step {k}, L2 error: {jnp.sqrt(current_loss):.3e}, eps: {eps:.1e}", flush=True)
        if jnp.sqrt(current_loss) < tol:
            break
    print(f"LM step {k + 1}, L2 error: {jnp.sqrt(current_loss):.3e}")
    return params.reshape(-1, 1)


def initial_params(forward, param_count, hidden_size, iter_steps=200, n_nodes=5, panel=0.5, seed=0, name="tanh",
                   depth=4, tol=0.0, batched=None):
    # Levenberg-Marquardt fit of u_0 on Omega (quadrature as in the time stepping), cached; stops at the L2 error tol
    tag = (f"{name}_hs{hidden_size}{'' if depth == 4 else f'_d{depth}'}_it{iter_steps}{f'_tol{tol}' if tol else ''}"
           f"{'' if (n_nodes, panel) == (5, 0.5) else f'_q{n_nodes}_{panel}'}_seed{seed}")
    file_name = os.path.expanduser(f"~/.cache/regdyn_bvp/nn_slit_{tag}.pickle")
    if os.path.exists(file_name):
        with open(file_name, "rb") as f:
            return pickle.load(f)
    # Standard normal weights of the first layer and biases, 1/sqrt(width) for the other weights
    h = hidden_size
    scales = np.concatenate([np.ones(3 * h)] + [np.r_[np.full(h * h, 1 / np.sqrt(h)), np.ones(h)] for _ in range(depth - 1)]
                            + [np.full(2 * h, 1 / np.sqrt(h)), [1.0, 1.0]]).reshape(-1, 1)
    params = scales * random.normal(random.PRNGKey(seed), (param_count, 1), dtype=jnp.float64)
    xx, w = quadrature_omega(n_nodes, panel)
    params = fit_initial_condition_2d(forward, params, xx, w, initial_condition, iter_steps, tol=tol, batched=batched)
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    with open(file_name, "wb") as f:
        pickle.dump(params, f)
    return params


def final_weights_file(tag):
    return os.path.expanduser(f"~/.cache/regdyn_bvp/nn_slit_final_weights/{tag}_slit{SLIT}_strip{STRIP}.npy")


def solve_slit_nn(hidden_size=20, eps=1e-2, gauss_steps=5, damping=0.9, alpha=1.0, T=0.5, N=100, n_frames=10,
                  fit_steps=200, activation=jnp.tanh, depth=4, n_nodes=5, panel=0.5, plot=True,
                  recompute_jacobian=False, fit_tol=0.0):
    # Returns the metrics per frame (and saves the parameters of the frames in the cache)
    name = activation.__name__ + "_re_im"
    forward, param_count = make_forward_re_im(2, hidden_size, activation, depth)
    batched = make_laplacian_jacobian_re_im(2, hidden_size, depth) if activation is jnp.tanh else None
    start = time.time()
    # the initial fit always uses the default quadrature (the same u_0 fit for all quadratures of the time stepping)
    params = initial_params(forward, param_count, hidden_size, fit_steps, name=name, depth=depth, tol=fit_tol,
                            batched=batched)
    print(f"fit: {time.time() - start:.0f} s")
    integrator = ThetaSchroedingerNN2D(params, forward, eps, gauss_steps, alpha=alpha, damping=damping,
                                       n_nodes=n_nodes, panel=panel, recompute_jacobian=recompute_jacobian,
                                       batched=batched)
    print(f"network: {depth} hidden {name} layers of width {hidden_size}, {param_count} real parameters; "
          f"{integrator.xx.shape[1]} quadrature nodes in Omega, {integrator.xx_border.shape[1]} on Gamma; "
          f"eps = {eps}, {gauss_steps} GN iterations damped by {damping}^k, alpha = {alpha}")
    tag = (f"{name}_hs{hidden_size}_d{depth}_q{n_nodes}_{panel}_alpha{alpha}_T{T}_N{N}_eps{eps}_GN{gauss_steps}"
           f"_damp{damping}{'_recompute' if recompute_jacobian else ''}")

    def snapshot(frame, t, p):
        # during the run, at t = 0.1, 0.2, ...: |u| of the network, of the FD reference and the difference
        if abs(t * 10 - round(t * 10)) > 1e-9:
            return
        g, frames_fd = fd_reference_cached(12.0, 0.05, T, int(round(1000 * T)), n_frames)
        X, Y = np.meshgrid(g, g, indexing="ij")
        inside = ((X >= BOX[0]) & (X <= BOX[1]) & (Y >= BOX[2]) & (Y <= BOX[3])
                  & ~((np.abs(X) < STRIP / 2) & (np.abs(Y) > SLIT / 2)))
        u = np.where(inside, np.array(forward(p, jnp.array(np.stack([X.ravel(), Y.ravel()])))).reshape(X.shape), 0)
        u_fd = frames_fd[frame]
        error = np.sqrt(np.sum(np.abs(u - u_fd) ** 2) * 0.05 ** 2)
        print(f"t = {t:.2f}: ||u - u_FD|| = {error:.3e} (snapshot)", flush=True)
        norm = plt.matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=max(np.abs(v).max() for v in frames_fd))
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
        for ax, values, label in zip(axes, [np.abs(u), np.abs(u_fd), np.abs(u - u_fd)],
                                     ["|u|, network", "|u|, FD", "|difference|"]):
            im = ax.pcolormesh(g, g, values.T, shading="auto", cmap="Blues", norm=norm, rasterized=True)
            for sign in (1, -1):
                ax.add_patch(plt.Rectangle((-STRIP / 2, SLIT / 2 if sign > 0 else -12.0), STRIP, 12.0 - SLIT / 2,
                                           color="0.3"))
            ax.set_xlim(-8, 6)
            ax.set_ylim(-6, 6)
            ax.set_aspect("equal")
            ax.set_title(f"{label}, t = {t:.2f}")
        fig.colorbar(im, ax=axes, shrink=0.8, label="sqrt scale")
        fig.suptitle(f"{tag}: error {error:.3e}")
        plt.savefig(os.path.join(FOLDER, f"slit_2d_nn_{tag}_t{t:.1f}.png"), dpi=100, bbox_inches="tight")
        plt.close(fig)

    start = time.time()
    saved = integrator.integrate(N, T, save_frames=n_frames, callback=snapshot if plot else None)
    runtime = time.time() - start
    print(f"integration: {runtime:.1f} s")
    frames_params = [params] + saved
    with open(os.path.expanduser(f"~/.cache/regdyn_bvp/nn_slit_frames_{tag}.pickle"), "wb") as f:
        pickle.dump([np.array(p) for p in frames_params], f)
    # the final weight vector, with the geometry in the name (for the parameter convergence in tau)
    weights_file = final_weights_file(tag)
    os.makedirs(os.path.dirname(weights_file), exist_ok=True)
    np.save(weights_file, np.array(frames_params[-1]).ravel())
    ts = [T * i / n_frames for i in range(n_frames + 1)]

    L, h = 12.0, 0.05
    g, frames_fd = fd_reference_cached(L, h, T, int(round(1000 * T)), n_frames)
    _, frames_fd_coarse = fd_reference_cached(L, 2 * h, T, int(round(1000 * T)), n_frames)
    X, Y = np.meshgrid(g, g, indexing="ij")
    in_box = (X >= BOX[0]) & (X <= BOX[1]) & (Y >= BOX[2]) & (Y <= BOX[3])
    barrier = (np.abs(X) < STRIP / 2) & (np.abs(Y) > SLIT / 2)
    xs = jnp.array(np.stack([X.ravel(), Y.ravel()]))
    # the network is only defined on the box (zero outside, as the truncated problem)
    u_nn = [np.where(in_box & ~barrier, np.array(forward(p, xs)).reshape(X.shape), 0) for p in frames_params]

    def l2_grid(v, step=h):
        g_ = np.linspace(-L, L, v.shape[0])
        inside = (np.abs(g_)[:, None] < STRIP / 2) & (np.abs(g_)[None, :] > SLIT / 2)
        return np.sqrt(np.sum(np.abs(np.where(inside, 0, v)) ** 2) * step ** 2)

    fn = integrator.fn
    metrics = {"tag": tag, "params": int(param_count), "runtime": runtime, "t": ts, "norm": [], "gamma": [],
               "error": [], "fd": [], "gn_ratio_max": max(integrator.gn_ratios),
               "gn_ratios": integrator.gn_ratios}
    print(f"\n{'t':>5} | {'||u||_Omega':>11} | {'||u||_Gamma':>11} | {'||u - u_FD||':>12} | {'FD: ||u_h - u_2h||':>18}")
    for t, p, u, u_fd, u_fd2 in zip(ts, frames_params, u_nn, frames_fd, frames_fd_coarse):
        p = p.ravel()
        norm = jnp.sqrt(jnp.sum(integrator.w[:, 0] * jnp.abs(fn["u"](p, integrator.xx)) ** 2))
        norm_b = jnp.sqrt(jnp.sum(integrator.w_border[:, 0] * jnp.abs(fn["u"](p, integrator.xx_border)) ** 2))
        print(f"{t:5.2f} | {norm:11.4f} | {norm_b:11.3e} | {l2_grid(u - u_fd):12.3e} | "
              f"{l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h):18.3e}", flush=True)
        for key, value in [("norm", norm), ("gamma", norm_b), ("error", l2_grid(u - u_fd)),
                           ("fd", l2_grid(u_fd[::2, ::2] - u_fd2, 2 * h))]:
            metrics[key].append(float(value))
    if not plot:
        return metrics

    shown = list(range(0, n_frames + 1, max(1, n_frames // 4)))
    vmax = max(np.abs(u).max() for u in frames_fd)
    norm = plt.matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=vmax)
    fig, axes = plt.subplots(3, len(shown), figsize=(4 * len(shown), 11), sharex=True, sharey=True)
    for j, f in enumerate(shown):
        for i, (values, label) in enumerate([(np.abs(u_nn[f]), "|u|, network"), (np.abs(frames_fd[f]), "|u|, FD"),
                                            (np.abs(u_nn[f] - frames_fd[f]), "|difference|")]):
            ax = axes[i, j]
            im = ax.pcolormesh(g, g, values.T, shading="auto", cmap="Blues", norm=norm, rasterized=True)
            for sign in (1, -1):
                ax.add_patch(plt.Rectangle((-STRIP / 2, SLIT / 2 if sign > 0 else -L), STRIP, L - SLIT / 2,
                                           color="0.3"))
            ax.set_xlim(-8, 6)
            ax.set_ylim(-6, 6)
            ax.set_aspect("equal")
            ax.set_title(f"{label}, t = {ts[f]:.2f}")
    fig.colorbar(im, ax=axes, shrink=0.6, label="sqrt scale")
    fig.suptitle(f"Single slit, network ({depth} x {hidden_size}, {name}, real weights, outputs Re u, Im u), Gauss-Legendre quadrature, "
                 f"N = {N}, eps = {eps}, {gauss_steps} GN iterations damped by {damping}^k, alpha = {alpha}")
    plt.savefig(os.path.join(FOLDER, f"slit_2d_nn_{tag}.png"), dpi=120, bbox_inches="tight")
    plt.show()
    return metrics


if __name__ == "__main__":
    solve_slit_nn()
