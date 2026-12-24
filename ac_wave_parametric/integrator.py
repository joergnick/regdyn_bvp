from math import factorial
import time

import jax
from jax import numpy as jnp
import numpy as np
import scipy.linalg
import scipy.linalg.blas

jax.config.update("jax_enable_x64", True)

# Regularized parametric implicit midpoint rule for the acoustic wave equation with Dirichlet conditions p = 0 on Gamma,
#     c^-2 d_t p + div v = 0,   d_t v + grad p = 0   in Omega,   c = c(x; a),
# for all parameters a in A = [-1, 1]^m at once: u(x, a) = (p, v)(x, a) = Phi(theta)[x, a], and the L2(Omega) and
# H1(Gamma) norms of the paper become L2(A; L2(Omega)) and L2(A; H1(Gamma)) (uniform probability measure on A). On
# Omega the natural norm ||(p, v)||^2 = ||p / c||^2 + ||v||^2 is used, for which the operator A_0 is skew-adjoint.
# With d u = (u_{n+1} - u_n) / tau and the midpoint value m u = (u_{n+1} + u_n) / 2, every step minimizes
#     ||d p / c + c div(m v)||^2 + ||d v + grad(m p)||^2                                                  (Omega x A)
#       + beta (||(p_{n+1} - lambda p_n) / tau||^2 + alpha ||d_tan (p_{n+1} - lambda p_n) / tau||^2)      (Gamma x A)
#       + eps^2 |theta_{n+1} - theta_n|^2 / tau^2
# by Gauss-Newton with the regularization of the paper (eq-gn-iteration, as ImplicitHeat2D, ThetaSchroedingerNN2D):
#     (J^T J + 3/2 eps^2 / tau^2 I) d theta = -J^T r - 1/2 eps^2 / tau^2 (theta^k - theta_n).
# JAX (jit) computes the weighted Jacobian J (rows x n_params) and the residuals, the dense linear algebra runs in the
# BLAS / LAPACK of scipy (Accelerate), which shares the memory of the jax arrays.


def gram(J):
    # upper triangle of J^T J for a C-contiguous J
    return scipy.linalg.blas.dsyrk(1.0, np.asarray(J).T)


def solve_regularized(G, shift, rhs):
    G = G.copy(order="F")
    G[np.diag_indices_from(G)] += shift
    return scipy.linalg.cho_solve(scipy.linalg.cho_factor(G, overwrite_a=True), rhs)


class MixedSolver:
    # solves (J^T J + damping I) x = b: the Gram matrix of the columns of J scaled to length one is formed in single
    # precision and factorized in double precision, with the additional damping DELTA (relative to the diagonal; without
    # it the rounding errors of the Gram matrix make it indefinite). This is the preconditioner of a few CG iterations
    # with the products by J in double precision, which remove most of the effect of DELTA
    DELTA, TOL, ITERATIONS = 1e-4, 1e-2, 5

    def __init__(self, J):
        self.J, self.scale = np.asarray(J), np.maximum(np.linalg.norm(J, axis=0), 1e-300)
        self.G = scipy.linalg.blas.ssyrk(1.0, (self.J / self.scale).astype(np.float32).T)

    def factorize(self, damping):
        self.damping, delta = damping, self.DELTA
        while True:
            A = self.G.astype(np.float64, order="F")
            A[np.diag_indices_from(A)] += damping / self.scale ** 2 + delta
            try:
                self.factor = scipy.linalg.cho_factor(A, overwrite_a=True)
                return self
            except np.linalg.LinAlgError:
                delta *= 10
                if delta > 1:
                    raise

    def solve(self, b):
        precondition = lambda v: scipy.linalg.cho_solve(self.factor, v / self.scale) / self.scale
        x, r, z = np.zeros_like(b), b, precondition(b)
        d, rz = z, b @ z
        stop = self.TOL ** 2 * rz
        for _ in range(self.ITERATIONS):
            if rz <= stop:
                break
            Ad = self.J.T @ (self.J @ d) + self.damping * d
            a = rz / (d @ Ad)
            x, r = x + a * d, r - a * Ad
            z = precondition(r)
            rz, old = r @ z, rz
            d = z + rz / old * d
        return x

    def upper(self):
        # (U, lower) with U^T U = the damped matrix without the scaling, as scipy.linalg.cho_factor
        return self.factor[0] * self.scale, self.factor[1]


def restrict(v, basis):
    return v if basis is None else np.concatenate([v[basis[0]], basis[1].T @ v])


def extend(y, basis, n):
    if basis is None:
        return y
    S, Q = basis
    v = Q @ y[len(S):]
    v[S] += y[:len(S)]
    return v


class MidpointWave:
    # refresh: number of Gauss-Newton iterations with a recomputed Jacobian (1: frozen at theta_n as in the paper); it
    #          is recomputed more often, at most max_refresh times, if the linear model turns out to be inaccurate
    # tol_gain: stop if the linear model predicts a relative decrease of the functional below tol_gain
    # resample: new quadrature points in every step (all kinds except "gauss")
    # beta: weight of the boundary term, a number or "balance": the value for which the two defect terms of the previous
    #       step would have been equal, beta = |defect in Omega|^2 / |defect on Gamma|^2, limited to BETA_RANGE (first
    #       step: 1). It enters the compiled functions only through the weights of the nodes on Gamma
    # defect_tol: None: all parameters evolve. Otherwise only s of them do in a step, the output layer and a new random
    #       selection of the others, and the rest is frozen, except for motions along the updates of the last `memory`
    #       steps: the update is sought in the span of s unit vectors and these directions. s is the smallest of the LEVELS (fractions of n_params) for
    #       which the defect is below defect_tol (s / n_params)^tol_power: it is increased and the step continued until this holds (or
    #       s = max_evolved), and decreased for the next step if the defect is far below. The number of quadrature nodes
    #       is proportional to s, so that the Gram matrix costs O(s^3). The defect is measured on a full set of other
    #       nodes ("check"). tol_power = 2: the tolerance grows like the cost of the step, i.e. it is strict as long as
    #       this is cheap; the final error is about proportional to the mean of the defect over all steps. The check is
    #       needed since the defect on the nodes of the step does not show if these are too few
    BETA_RANGE = (0.1, 10.0)
    LEVELS = 2.0 ** (np.arange(-12, 1) / 3)

    def __init__(self, network, params, speed, sampler, eps, gauss_steps=10, refresh=None, alpha=1.0,
                 lambda_dampening=1.0, tol_gain=1e-2, resample=True, max_rejections=20, max_refresh=4, beta=1.0,
                 defect_tol=None, max_evolved=None, memory=6, tol_power=2, mixed=False,
                 nonlinearity=None, relax=10, split=0, split_factor=3.0, persist=False, search=False, scaled=False, order=1):
        # order: 2 or 3 adds higher-order terms to the Gauss-Newton updates ("geodesic acceleration", Transtrum, Sethna 2012), see step
        self.order = order
        # scaled: Marquardt damping mu diag(J^T J) instead of mu I, for parameters of very different sensitivity (learned coordinates)
        self.scaled = scaled
        # persist: if an update is rejected and no further Jacobian is allowed, go on with more damping (at most
        #          max_rejections in total) instead of ending the step
        self.persist = persist
        # split: a step whose defect is above split_factor times the median of the last 5 steps (not converged) is
        #        repeated as two half steps, which may be halved again, at most `split` times (0: off)
        self.split, self.split_factor = split, split_factor
        # relax: factor by which the damping mu is reduced after a good update and from one step to the next
        self.relax = relax
        # nonlinearity: g in c^-2 d_t p + div v = g(p), only in the residual (J_0 = A as in the paper)
        # mixed: single precision for the Gram matrix, see MixedSolver
        self.mixed = mixed
        self.network, self.params, self.speed, self.sampler = network, params, speed, sampler
        assert not (scaled and (mixed or search)) and not (order > 1 and (mixed or search or defect_tol is not None))
        assert alpha in (0, 1), "alpha = 0: L2(Gamma), alpha = 1: H1(Gamma)"
        assert beta == "balance" or (not isinstance(beta, str) and beta >= 0)
        self.balance, self.beta = beta == "balance", 1.0 if beta == "balance" else float(beta)
        self.eps, self.gauss_steps, self.alpha = eps, gauss_steps, int(alpha)
        self.refresh = gauss_steps if refresh is None else refresh
        self.lambda_dampening, self.resample = lambda_dampening, resample
        self.tol_gain, self.max_rejections, self.max_refresh, self.mu = tol_gain, max_rejections, max_refresh, 0.0
        self.history = []
        n = network.n_params
        self.defect_tol, self.sizes = defect_tol, [n]
        if defect_tol is not None:
            assert sampler.kind in ("qmc", "mc") and beta != "balance"
            top = min(max_evolved or n, n)
            self.sizes = sorted({int(round(q * n)) for q in self.LEVELS if q * n < 0.9 * top} | {top})
        self.search = search
        self.samplers = [sampler if s == n else sampler.resized(s / n) for s in self.sizes]
        # if at most half of the parameters evolve: twice as many nodes as in the largest step are enough for the check
        self.check_sampler = None if sampler.kind == "gauss" else sampler.resized(min(1.0, 2 * self.sizes[-1] / n), seed=99)
        self.level, self.subset_rng = 0, np.random.default_rng(2)
        self.tolerances = [defect_tol and defect_tol * (q / n) ** tol_power for q in self.sizes]
        self.tol_power = tol_power
        self.memory, self.updates = memory, np.zeros((n, memory))

        def interior_coefficients(z, w, tau):
            # rows 1 / (c tau) p + c / 2 div v, 1 / tau v_d + 1 / 2 d_d p, times sqrt(w); alpha (3, M, 3), beta (3, M, 2, 3)
            c, sw = speed(z[:2], z[2:]), jnp.sqrt(w)
            M = z.shape[1]
            al, be = jnp.zeros((3, M, 3)), jnp.zeros((3, M, 2, 3))
            al = al.at[0, :, 0].set(sw / (c * tau))
            be = be.at[0, :, 0, 1].set(sw * c / 2).at[0, :, 1, 2].set(sw * c / 2)
            for d in range(2):
                al = al.at[1 + d, :, 1 + d].set(sw / tau)
                be = be.at[1 + d, :, d, 0].set(sw / 2)
            return al, be

        def boundary_coefficients(z, w, t, tau):
            # rows p / tau and, for alpha = 1, d_tan p / tau, times sqrt(w); w contains the weight beta
            sw, M = jnp.sqrt(w), z.shape[1]
            al, be = jnp.zeros((2, M, 3)), jnp.zeros((2, M, 2, 3))
            al, be = al.at[0, :, 0].set(sw / tau), be.at[1, :, :, 0].set((sw * t).T / tau)
            return al[:1 + self.alpha], be[:1 + self.alpha]

        def functional(al, be, out, grad):
            return jnp.einsum("kmo,mo->km", al, out) + jnp.einsum("kmdo,mdo->km", be, grad)

        def jacobian(params, zi, wi, zb, wb, tb, tau, basis=None):
            # basis = (S, Q): only the columns S, followed by J Q
            def select(rows):
                return rows if basis is None else jnp.concatenate([rows[:, basis[0]], rows @ basis[1]], axis=1)
            blocks = []
            for z, (al, be) in [(zi, interior_coefficients(zi, wi, tau)), (zb, boundary_coefficients(zb, wb, tb, tau))]:
                blocks += [select(network._rows(params, z, al[k], be[k])) for k in range(al.shape[0])]
            return jnp.concatenate(blocks)

        @jax.jit
        def residual(params, params0, zi, wi, zb, wb, tb, tau):
            al, be = interior_coefficients(zi, wi, tau)
            (u, g), (u0, g0) = network._values(params, zi), network._values(params0, zi)
            inner = functional(al, be, u - u0, g + g0)
            if nonlinearity is not None:  # row 1 is multiplied by c, as the other terms
                inner = inner.at[0].add(-jnp.sqrt(wi) * speed(zi[:2], zi[2:]) * nonlinearity((u[:, 0] + u0[:, 0]) / 2))
            al, be = boundary_coefficients(zb, wb, tb, tau)
            (u, g), (u0, g0) = network._values(params, zb), network._values(params0, zb)
            outer = functional(al, be, u - self.lambda_dampening * u0, g - self.lambda_dampening * g0)
            return jnp.concatenate([inner.ravel(), outer.ravel()])

        @jax.jit
        def curve_derivative(params, params0, terms, *args):
            # derivative of order k = len(terms) + 1 with respect to s of r(theta(s)) at s = 0, theta(s) = params + sum_{j < k} s^j / j! w_j
            def along(s):
                return residual(params + sum(s ** (j + 1) / factorial(j + 1) * w for j, w in enumerate(terms)), params0, *args)
            for _ in range(len(terms) + 1):
                along = (lambda f: lambda s: jax.jvp(f, (s,), (1.0,))[1])(along)
            return along(0.0)

        @jax.jit
        def scores(params, V, z, w, t, tau):
            # sum over the rows of every node of |J V|^2 / k, V (n, k), by forward differentiation
            al, be = interior_coefficients(z, w, tau) if t is None else boundary_coefficients(z, w, t, tau)

            def directional(v):
                _, (du, dg) = jax.jvp(lambda q: network._values(q, z), (params,), (v,))
                return jnp.sum(functional(al, be, du, dg) ** 2, axis=0)
            return jnp.mean(jax.vmap(directional, in_axes=1)(V), axis=0)

        self._jacobian, self._residual, self._scores, self._curve_derivative = jax.jit(jacobian), residual, scores, curve_derivative
        self._jacobian_subset = jax.jit(lambda params, basis, *args: jacobian(params, *args, basis))
        self.factor, self.rng = None, np.random.default_rng(1)

    def sample(self, tau=None):
        # "leverage": nodes of the pool are kept with probabilities proportional to 1/2 uniform + 1/2 the ridge leverage
        # scores |(J^T J + shift)^{-1/2} J_i^T|^2 (systematic sampling, weights divided by the expected number of
        # copies). The scores are estimated with the Cholesky factor U of the last step and 4 random directions:
        # |J_i U^{-1}|^2 ~ mean_k (J_i U^{-1} omega_k)^2
        zi, wi = self.sampler.interior()
        zb, wb, tb = self.sampler.boundary()
        if self.sampler.kind != "leverage" or self.factor is None:
            return zi, wi, zb, wb, tb
        U, lower = self.factor
        V = scipy.linalg.solve_triangular(U, self.rng.standard_normal((U.shape[0], 4)), lower=lower)

        def select(z, w, t, n):
            s = np.asarray(self._scores(self.params, V, z, w if t is None else self.beta * w, t, tau))
            w = np.asarray(w)
            q = n * (0.5 * w / w.sum() + 0.5 * s / s.sum())  # expected number of copies
            i = np.searchsorted(np.cumsum(q), np.arange(n) + self.rng.random())
            return np.minimum(i, len(w) - 1), w / q
        i, w_new = select(zi, wi, None, self.sampler.n_keep[0])
        j, v_new = select(zb, wb, tb, self.sampler.n_keep[1])
        return zi[:, i], jnp.array(w_new[i]), zb[:, j], jnp.array(v_new[j]), tb[:, j]

    def step(self, params, tau, points, basis=None, start=None):
        # Gauss-Newton for F(theta) = |r(theta)|^2 + shift / 2 |theta - theta_n|^2, shift = eps^2 / tau^2, with the
        # matrix J^T J + (3/2 shift + mu) I. For mu = 0 these are the iterates of the paper; mu > 0 is a Levenberg-
        # Marquardt damping that is only used where the linearization is not valid: an update is accepted if F decreases
        # by at least 1/10 of the decrease predicted by the linear model. Otherwise mu is increased, and after two
        # rejections with a Jacobian from an earlier iterate the Jacobian is recomputed. The iteration stops when the
        # predicted decrease is below tol_gain F; a small actual decrease is no sign of convergence (it made the step
        # fail occasionally). basis = (S, Q): the update is sought in the span of the unit vectors e_i, i in S,
        # and of the columns of Q, which are orthonormal (or zero) and vanish on S (None: all parameters). start: first
        # iterate (default: theta_n)
        # order > 1: the update is theta(1) - theta on the curve theta(s) = theta + s w_1 + s^2 / 2 w_2 + s^3 / 6 w_3 along which
        # r(theta(s)) = r + s J w_1 up to terms of order s^(order + 1) in the tangent space: w_1 is the usual update and
        #     w_k = -(J^T J + (3/2 shift + mu) I)^{-1} J^T d^k/ds^k r(theta + s w_1 + ... + s^(k-1) / (k-1)! w_(k-1)) at s = 0,
        # i.e. one directional derivative and one solution with the same Cholesky factor for each further order
        beta, (zi, wi, zb, wb, tb) = self.beta, points
        points = (zi, wi, zb, beta * wb, tb)
        p0 = np.asarray(params)
        p, shift, mu = p0 if start is None else start, self.eps ** 2 / tau ** 2, self.mu
        r = np.asarray(self._residual(p, p0, *points, tau))
        start_defect, F = np.linalg.norm(r), r @ r + 0.5 * shift * np.sum((p - p0) ** 2)
        refreshes, rejected, in_a_row, iterations, renew, factor, first_mu = 0, 0, 0, 0, True, None, None
        last = None  # factor of the last accepted update, for the leverage scores of the next step
        while iterations < self.gauss_steps:
            if renew:
                J = np.asarray(self._jacobian(p, *points, tau) if basis is None else
                               self._jacobian_subset(p, basis, *points, tau))
                G, factor, fresh, renew, refreshes = MixedSolver(J) if self.mixed else gram(J), None, True, False, refreshes + 1
                D = np.diag(G).copy() if self.scaled else 1.0
            if factor is None and self.mixed:
                factor = G.factorize(1.5 * shift + mu)
            elif factor is None:
                A = G.copy(order="F")
                A[np.diag_indices_from(A)] += 1.5 * shift + mu * D
                try:
                    factor = scipy.linalg.cho_factor(A, overwrite_a=True)
                except np.linalg.LinAlgError:  # numerically indefinite (tiny eps): more damping instead of giving up
                    rejected += 1
                    if not np.all(np.isfinite(G)) or (rejected > self.max_rejections and iterations == 0):
                        raise
                    if rejected > self.max_rejections:  # keep the last accepted iterate
                        print(f"  Cholesky failed after {iterations} accepted updates, mu {mu:.1e}, "
                              f"defect {np.linalg.norm(r):.2e}: iterate kept", flush=True)
                        break
                    mu, factor = max(10 * mu, shift), None
                    continue
            rhs = J.T @ r + 0.5 * shift * restrict(p - p0, basis)
            update = -(factor.solve(rhs) if self.mixed else scipy.linalg.cho_solve(factor, rhs))
            model = r + J @ update
            p_new = p + extend(update, basis, len(p))
            distance = 0.5 * shift * np.sum((p_new - p0) ** 2)
            predicted = F - model @ model - distance
            if predicted < self.tol_gain * F:
                if mu <= shift:
                    break
                mu, factor = mu / 100, None  # converged only for the damped problem
                continue
            if self.order > 1:
                terms = [update]
                for k in range(2, self.order + 1):
                    terms.append(-scipy.linalg.cho_solve(factor, J.T @ np.asarray(self._curve_derivative(p, p0, terms, *points, tau)), check_finite=False))
                p_new = p + sum(w / factorial(k + 1) for k, w in enumerate(terms))
                distance = 0.5 * shift * np.sum((p_new - p0) ** 2)
            r_new = np.asarray(self._residual(p_new, p0, *points, tau))
            F_new = r_new @ r_new + distance
            quality = (F - F_new) / predicted if np.isfinite(F_new) else -1.0
            if quality < 0.1:
                rejected, in_a_row = rejected + 1, in_a_row + 1
                if rejected > self.max_rejections:
                    break
                mu, factor = max(10 * mu, shift), None
                if not fresh and in_a_row >= 2:
                    if refreshes < self.max_refresh:
                        renew = True
                    elif not self.persist:
                        break
                continue
            first_mu, last = mu if first_mu is None else first_mu, factor
            p, r, F, iterations, in_a_row, fresh = p_new, r_new, F_new, iterations + 1, 0, False
            renew = refreshes < self.refresh
            if quality > 0.5 and mu > 0 and renew:
                mu = mu / self.relax if mu > shift else 0.0
        # the next step starts with the damping that was needed at the beginning of this one
        self.mu = (first_mu or 0.0) / self.relax if (first_mu or 0.0) > shift else 0.0
        last = factor if last is None else last
        if last is not None:  # otherwise the factor of an earlier step is still good enough for the scores
            self.factor = last.upper() if self.mixed else last
        # defects in Omega and, without the factor beta, on Gamma
        n_inner = 3 * zi.shape[1]
        inner, outer = np.linalg.norm(r[:n_inner]), np.linalg.norm(r[n_inner:]) / np.sqrt(beta) if beta > 0 else np.nan
        if self.balance and np.isfinite(inner) and outer > 0:
            self.beta = float(np.clip(inner ** 2 / outer ** 2, *self.BETA_RANGE))
        return p, {"gn": iterations, "defect": float(np.linalg.norm(r)), "start": float(start_defect),
                   "interior": float(inner), "boundary": float(outer), "beta": beta,
                   "dtheta": float(np.linalg.norm(p - p0) / tau), "rejected": rejected, "refreshes": refreshes}

    def search_step(self, params, tau, points):
        # as step, but the damping mu of every iteration is chosen: starting from the last one, mu is changed by factors of 10
        # as long as F gets smaller, and the best update is taken. Costs factorizations and residuals, no Jacobians. The
        # Jacobian is renewed after every update until max_refresh of them are used; then the last one is kept
        beta, (zi, wi, zb, wb, tb) = self.beta, points
        points = (zi, wi, zb, beta * wb, tb)
        p0 = np.asarray(params)
        p, shift, mu = p0, self.eps ** 2 / tau ** 2, self.mu or 1.0
        r = np.asarray(self._residual(p, p0, *points, tau))
        start_defect, F = np.linalg.norm(r), r @ r
        iterations, jacobians, trials, first_mu, G = 0, 0, 0, None, None
        while iterations < self.gauss_steps:
            if jacobians < self.max_refresh:
                J = np.asarray(self._jacobian(p, *points, tau))
                G, jacobians = gram(J), jacobians + 1
            rhs = J.T @ r + 0.5 * shift * (p - p0)

            def trial(mu):
                A = G.copy(order="F")
                A[np.diag_indices_from(A)] += 1.5 * shift + mu
                try:
                    factor = scipy.linalg.cho_factor(A, overwrite_a=True)
                except np.linalg.LinAlgError:
                    return np.inf, mu, p, r, None
                new = p - scipy.linalg.cho_solve(factor, rhs)
                r_new = np.asarray(self._residual(new, p0, *points, tau))
                value = r_new @ r_new + 0.5 * shift * np.sum((new - p0) ** 2)
                return (value if np.isfinite(value) else np.inf), mu, new, r_new, factor
            best = trial(mu)
            trials += 1
            for factor in (10.0, 0.1):
                moved = False
                for _ in range(8):
                    new = trial(best[1] * factor)
                    trials += 1
                    if not new[0] < best[0]:
                        break
                    best, moved = new, True
                if moved:
                    break
            if not best[0] < F:
                break
            gain, (F, mu, p, r, self.factor) = 1 - best[0] / F, best
            iterations, first_mu = iterations + 1, first_mu or mu
            if gain < self.tol_gain and jacobians >= self.max_refresh:
                break
        self.mu = first_mu or mu
        n_inner = 3 * zi.shape[1]
        inner, outer = np.linalg.norm(r[:n_inner]), np.linalg.norm(r[n_inner:]) / np.sqrt(beta)
        return p, {"gn": iterations, "defect": float(np.linalg.norm(r)), "start": float(start_defect), "interior": float(inner),
                   "boundary": float(outer), "beta": beta, "dtheta": float(np.linalg.norm(p - p0) / tau),
                   "rejected": trials - iterations, "refreshes": jacobians}

    def safe_step(self, params, tau, points, usual, depth):
        # step, repeated with half the step size if it did not converge; usual: defect of the last steps
        mu, factor = self.mu, self.factor
        try:
            new, info = self.step(params, tau, points)
        except (np.linalg.LinAlgError, ValueError):
            if depth == 0:
                raise
            new, info = None, {"defect": np.inf, "gn": 0, "rejected": 0, "refreshes": 0}
        if depth == 0 or info["defect"] <= self.split_factor * usual:
            return new, info
        after = self.mu, self.factor
        self.mu, self.factor = mu, factor
        half, first = self.safe_step(params, tau / 2, self.sample(tau / 2), usual, depth - 1)
        end, second = self.safe_step(half, tau / 2, self.sample(tau / 2), usual, depth - 1)
        defect = float(np.sqrt((first["defect"] ** 2 + second["defect"] ** 2) / 2))  # rms over the time step
        work = {k: info[k] + first[k] + second[k] for k in ("gn", "rejected", "refreshes")}
        parts = first.get("parts", 1) + second.get("parts", 1)
        if not defect < info["defect"]:  # no improvement
            self.mu, self.factor = after
            return new, {**info, **work}
        return end, {**second, **work, "defect": defect, "parts": parts}

    def check(self, params, params0, tau):
        # defect on nodes that are independent of the nodes of the step
        (zi, wi), (zb, wb, tb) = self.check_sampler.interior(), self.check_sampler.boundary()
        return float(np.linalg.norm(np.asarray(self._residual(params, params0, zi, wi, zb, self.beta * wb, tb, tau))))

    def basis(self, S):
        # (S, Q) with an orthonormal basis Q of the last updates without their components S, filled up with zeros
        if len(S) == self.network.n_params:
            return None
        U = self.updates.copy()
        U[S] = 0.0
        U /= np.maximum(np.linalg.norm(U, axis=0), 1e-300)
        Q, sigma, _ = np.linalg.svd(U, full_matrices=False)
        return S, Q * (sigma > 1e-6)

    def adaptive_step(self, params, tau):
        n, n_out = self.network.n_params, int(np.prod(self.network.shapes[-2])) + self.network.d_out
        order = np.concatenate([np.arange(n - n_out, n), self.subset_rng.permutation(n - n_out)])  # nested selections
        start, best, gn, attempts = None, self.check(params, params, tau), 0, 0
        while True:
            size, sampler = self.sizes[self.level], self.samplers[self.level]
            basis = self.basis(np.sort(order[:size]))
            attempts += 1
            try:
                new, info = self.step(params, tau, (*sampler.interior(), *sampler.boundary()), basis, start)
                defect = self.check(new, params, tau)
            except (np.linalg.LinAlgError, ValueError):
                new, info, defect = np.full_like(params, np.nan), {"gn": 0, "defect": np.nan}, np.inf
            gn += info["gn"]
            tol = self.tolerances[self.level]
            if defect <= tol or self.level == len(self.sizes) - 1:
                break
            if defect < best:  # continue from this iterate with more parameters, otherwise from theta_n
                start, best = new, defect
            # the defect decays at least like s^-2 (measured), so smaller s than this are not worth an attempt
            target = size * min(defect / max(tol, 1e-300), 4.0) ** (1 / (2 + self.tol_power))
            self.level = min(max(self.level + 1, int(np.searchsorted(self.sizes, target, side="right")) - 1),
                             len(self.sizes) - 1)
        if self.level > 0 and defect < 0.4 * self.tolerances[self.level - 1]:
            self.level -= 1
        if self.memory:
            self.updates = np.hstack([self.updates[:, 1:], ((new - params) / tau)[:, None]])
        return new, {**info, "gn": gn, "check": defect, "evolved": size, "attempts": attempts}

    def integrate(self, steps, T, save_frames=4, verbose=True, time_limit=None):
        # parameters at t = 0, T / save_frames, ..., T (NaN after a blow-up or when the time limit is exceeded)
        assert steps % save_frames == 0
        tau, frames, start = T / steps, [np.asarray(self.params)], time.time()
        points = self.sample(tau) if self.defect_tol is None else None
        every = max(1, steps // 10)
        for n in range(steps):
            begin = time.time()
            if self.defect_tol is not None:
                new, info = self.adaptive_step(self.params, tau)
            else:
                if n > 0 and self.resample and self.sampler.kind != "gauss":
                    points = self.sample(tau)
                try:
                    if self.split and n > 0:
                        usual = float(np.median([h["defect"] for h in self.history[-5:]]))
                        new, info = self.safe_step(self.params, tau, points, usual, self.split)
                    else:
                        new, info = (self.search_step if self.search else self.step)(self.params, tau, points)
                    if self.check_sampler is not None:
                        info["check"] = self.check(new, self.params, tau)
                except (np.linalg.LinAlgError, ValueError) as error:  # non-finite or numerically indefinite system
                    print(f"  step {n + 1} failed: {error!r}", flush=True)
                    new, info = np.full_like(self.params, np.nan), {"gn": 0, "defect": np.nan}
            info["seconds"] = time.time() - begin
            self.params = new
            self.history.append(info)
            if verbose and (n + 1) % every == 0:
                print(f"  step {n + 1}/{steps}, {time.time() - start:.0f} s, GN {info['gn']} ({info.get('rejected', 0)} rejected), "
                      f"defect {info['defect']:.2e}" + (f", on other nodes {info['check']:.2e}" if "check" in info else "")
                      + (f", {info['evolved']} parameters evolve" if "evolved" in info else ""), flush=True)
            if not np.all(np.isfinite(new)) or (time_limit and time.time() - start > time_limit):
                print(f"  stopped at step {n + 1}/{steps}", flush=True)
                frames += [np.full_like(new, np.nan)] * (save_frames + 1 - len(frames))
                break
            if (n + 1) % (steps // save_frames) == 0:
                frames.append(new)
        self.runtime = time.time() - start
        return frames


FIT_BYTES = (1.5e9, 0.5e9)  # above the first size the fit forms J^T J in chunks of J of about the second size


def fit_initial_condition(network, params, u0, sampler, iterations=200, eps=1.0, tol=1e-5, grad_weight=0.1,
                          boundary_weight=1.0, verbose=True, time_limit=600, evolved=None):
    # Levenberg-Marquardt for ||u - u_0||^2_{Omega x A} + grad_weight^2 ||grad(u - u_0)||^2 + boundary terms of p, as
    # schroedinger_2d_slit_nn.fit_initial_condition_2d; new quadrature points in every iteration (the decrease is
    # tested on the points of the iteration). u0: z (2 + m, M) -> (M, d_out). Stops at the relative L2 error tol.
    # Only the outputs 0, 1, 2 are (p, v); further outputs are auxiliary targets, see fit_krylov. evolved: number of
    # parameters that change per iteration (the output layer and a new random selection, None: all), for networks whose
    # full Jacobian does not fit into the memory
    def target(z):
        u = u0(z)
        g = jax.vmap(jax.jacfwd(lambda y: u0(y[:, None])[0]), in_axes=1)(z)[:, :, :2]  # (M, d_out, 2)
        return u, jnp.swapaxes(g, 1, 2)

    d_out = network.d_out
    unit = np.eye(d_out)

    def coefficients(z, w, zb, wb):
        sw, M = jnp.sqrt(w), z.shape[1]
        inner = [(sw[:, None] * unit[o], jnp.zeros((M, 2, d_out))) for o in range(d_out)]
        if grad_weight > 0:
            inner += [(jnp.zeros((M, d_out)), grad_weight * sw[:, None, None] * np.multiply.outer(np.eye(2)[d], unit[o]))
                      for d in range(2) for o in range(d_out)]
        outer = [(boundary_weight * jnp.sqrt(wb)[:, None] * unit[0], jnp.zeros((zb.shape[1], 2, d_out)))]
        return inner, outer

    @jax.jit
    def jacobian(params, z, w, zb, wb, S=slice(None)):
        inner, outer = coefficients(z, w, zb, wb)
        return jnp.concatenate([network._rows(params, z, *c)[:, S] for c in inner]
                               + [network._rows(params, zb, *c)[:, S] for c in outer])

    @jax.jit
    def residual(params, z, w, zb, wb):
        inner, outer = coefficients(z, w, zb, wb)
        parts = []
        for y, cs, clamp in [(z, inner, False), (zb, outer, True)]:
            u, g = network._values(params, y)
            ue, ge = target(y)
            ue = ue.at[:, 0].set(0.0) if clamp else ue
            parts += [jnp.sum(al * (u - ue), axis=1) + jnp.sum(be * (g - ge), axis=(1, 2)) for al, be in cs]
        return jnp.concatenate(parts)

    @jax.jit
    def relative_error(params, z, w):
        u, ue = network._values(params, z)[0][:, :3], u0(z)[:, :3]
        return jnp.sqrt(jnp.sum(w[:, None] * (u - ue) ** 2) / jnp.sum(w[:, None] * ue ** 2))

    start, error = time.time(), np.inf
    params = np.asarray(params)
    n, n_out, rng = network.n_params, d_out * (network.width + 1), np.random.default_rng(3)
    for k in range(iterations):
        (z, w), (zb, wb, _) = sampler.interior(), sampler.boundary()
        S = ()
        if evolved is not None and evolved < n:
            S = (np.sort(np.concatenate([np.arange(n - n_out, n), rng.permutation(n - n_out)[:evolved - n_out]])),)
        r = np.asarray(residual(params, z, w, zb, wb))
        loss, n_cols = np.linalg.norm(r), len(S[0]) if S else n
        rows = (len(r) - zb.shape[1]) // z.shape[1]
        if rows * z.shape[1] * n_cols * 8 < FIT_BYTES[0]:
            J = np.asarray(jacobian(params, z, w, zb, wb, *S))
            G, rhs = gram(J), J.T @ r
        else:
            # J^T J and J^T r over chunks of the interior nodes (the nodes on Gamma with the first chunk), so that J
            # (rows of the interior: node index fastest, then the terms) is never formed as a whole
            G, rhs = np.zeros((n_cols, n_cols)), np.zeros(n_cols)
            parts = np.array_split(np.arange(z.shape[1]), min(z.shape[1], int(np.ceil(rows * z.shape[1] * n_cols * 8 / FIT_BYTES[1]))))
            for j, i in enumerate(parts):
                Jk = np.asarray(jacobian(params, z[:, i], w[i], zb, wb if j == 0 else 0 * wb, *S))
                rk = np.concatenate([r[q * z.shape[1] + i] for q in range(rows)] + ([r[rows * z.shape[1]:]] if j == 0 else
                                    [np.zeros(zb.shape[1])]))
                G += gram(Jk)
                rhs += Jk.T @ rk
                del Jk
        for _ in range(8):
            new = params.copy()
            new[S[0] if S else slice(None)] -= solve_regularized(G, eps ** 2, rhs)
            if np.linalg.norm(np.asarray(residual(new, z, w, zb, wb))) < loss:
                params, eps = new, max(eps / 2, 1e-8)
                break
            eps = min(4 * eps, 1e4)
        error = float(relative_error(params, z, w))
        if verbose and k % 20 == 0:
            print(f"  LM {k}: relative L2 error {error:.2e}, eps {eps:.1e}, {time.time() - start:.0f} s", flush=True)
        if error < tol or time.time() - start > time_limit:
            break
    print(f"  LM {k + 1}: relative L2 error {error:.2e}, {time.time() - start:.0f} s", flush=True)
    return params, error


def krylov_targets(u0, speed, scale_points, terms=2):
    # (u_0, A u_0, ..., A^terms u_0) with A (p, v) = (-c^2 div v, -grad p) as functions of z = (x, a), by automatic
    # differentiation; the additional terms are scaled to the L2 norm of u_0 (components that vanish are dropped)
    def apply_A(u):
        def Au(y):  # one point y (2 + m,)
            g = jax.jacfwd(u)(y)[:, :2]
            c = speed(y[:2, None], y[2:, None])[0]
            return jnp.stack([-c ** 2 * (g[1, 0] + g[2, 1]), -g[0, 0], -g[0, 1]])
        return Au

    powers = [lambda y: u0(y[:2, None])[0]]
    for _ in range(terms):
        powers.append(apply_A(powers[-1]))
    size = [np.sqrt(np.mean(np.asarray(jax.vmap(f, in_axes=1)(scale_points)) ** 2, axis=0)) for f in powers]
    total = np.linalg.norm(size[0])
    keep = [[i for i in range(3) if v[i] > 1e-8 * total] for v in size[1:]]

    def targets(z):
        def point(y):
            parts = [powers[0](y)] + [f(y)[jnp.array(k)] * total / np.linalg.norm(v)
                                      for f, k, v in zip(powers[1:], keep, size[1:]) if k]
            return jnp.concatenate(parts)
        return jax.vmap(point, in_axes=1)(z)
    return targets, 3 + sum(len(k) for k in keep)


def fit_krylov(network, u0, speed, sampler, terms=2, seed=0, scale_x=1.0, scale_a=0.3, **options):
    # Initial parameters for which not only Phi(theta_0) = u_0, but also the tangent space contains good approximations
    # of A u_0, ..., A^terms u_0: the hidden layers are fitted with auxiliary outputs for these functions, which are
    # dropped afterwards (the tangent space contains the span of the last hidden layer for every output). Without
    # this, the first step has a large defect, e.g. d_t v = -grad p_0 is not representable if v_0 = 0.
    z, _ = sampler.interior()
    targets, d_out = krylov_targets(u0, speed, z, terms)
    wide = type(network)(network.m, network.width, network.depth, network.name, network.residual, d_out,
                         network.inject, network.modulated)
    params, error = fit_initial_condition(wide, wide.init(seed, scale_x, scale_a), targets, sampler, **options)
    blocks = wide.unpack(params)
    return np.concatenate([np.ravel(b) for b in blocks[:-2]] + [np.ravel(blocks[-2][:3]), np.ravel(blocks[-1][:3])]), error
