import fcntl, json, sys, time
import jax
jax.config.update("jax_enable_x64", True)
from jax import numpy as jnp
import numpy as np
import scipy.linalg

import analytic
from architectures import Packets
from semilinear import DEFAULTS, extrapolated, nonlinearity, reference

# Semilinear wave equation at the corner of 270 degrees without bumps, with K moving packets (axis-aligned Gaussian x polynomial of
# degree 2) instead of a neural network. J^T J, J^T r and |r|^2 of the linear part in closed form (analytic.py); only the
# nonlinearity g(p) uses quadrature (values, no Jacobian): Gauss points on the three quadrants. Omega has no outer arc; the
# reference solution is computed on a sector of radius 2, which the wave does not reach (option R).
# The initial pulse is exactly one packet; the other packets start with the coefficients 0 around it.
# usage: python packets.py results.jsonl '{"K": 46, "N": 240, "eps": 1e-4, "alpha": 1}' ...

OPTIONS = dict(K=46, N=240, T=1.2, frames=6, eps=1e-4, alpha=1, seed=0, gauss_steps=10, max_refresh=2, max_rejections=20, spread=0.2,
               width=0.1, R=2.0, cells=16, points=8, size=1.6, kappa=2.0, w_center=1.0, w_width=1.0)
# w_center, w_width: the regularisation is eps^2 |D (theta - theta_n)|^2 with D = these weights for the centres and the
# log widths, 1 for the coefficients (packets with small coefficients otherwise move and shrink at no cost)


def initial(c, net):
    # p_0 = -d grad psi_0, v_0 = -grad psi_0, psi_0 = sigma exp(-|x - x_0|^2 / (2 sigma^2)): one packet with linear polynomials
    d = -np.array([np.cos(0.75 * np.pi), np.sin(0.75 * np.pi)])
    center, sigma, rng = -DEFAULTS["distance"] * d, DEFAULTS["sigma"], np.random.default_rng(c["seed"])
    q = np.zeros((net.K, net.per))
    q[:, :2] = center + c["spread"] * rng.standard_normal((net.K, 2)) * np.array(1.0)
    q[:, 2:4] = -np.log(c["width"]) + 0.3 * rng.standard_normal((net.K, 2))
    q[0, :2], q[0, 2:4] = center, -np.log(sigma)
    C = np.zeros((3, 6))
    C[0, 1:3], C[1, 1], C[2, 2] = d, 1.0, 1.0  # -grad psi_0 = (s, t) exp(-(s^2 + t^2) / 2)
    q[0, 4:] = C.ravel()
    return q.ravel()


class PacketMidpoint:
    # the step of integrator.MidpointWave (persist), with closed form integrals
    def __init__(self, net, params, c):
        self.D = np.tile(np.r_[[c["w_center"] ** 2] * 2, [c["w_width"] ** 2] * 2, np.ones(18)], net.K)
        self.net, self.params, self.c, self.mu, self.history = net, np.asarray(params), c, 0.0, []
        g, w = np.polynomial.legendre.leggauss(c["points"])
        e = np.linspace(0, c["size"], c["cells"] + 1)
        s, h = ((e[1:] + e[:-1])[:, None] / 2 + np.diff(e)[:, None] / 2 * g).ravel(), np.diff(e)[0] / 2
        z = jnp.array(np.concatenate([-s[::-1], s]))  # tensor grid; the quadrant x > 0, y < 0 has weight 0
        w = np.tile(h * w, 2 * c["cells"])
        W = jnp.array(np.outer(w, w) * ~np.logical_and.outer(np.asarray(z) > 0, np.asarray(z) < 0))
        g, alpha = nonlinearity({**DEFAULTS, "kappa": c["kappa"]}), c["alpha"]

        def factors(params):  # s^a exp(-s^2 / 2) and t^b exp(-t^2 / 2) at the nodes, (K, D, nodes)
            center, L, _ = analytic.split(params)
            out = []
            for i in (0, 1):
                q = L[:, i, None] * (z - center[:, i, None])
                out.append(jnp.exp(-q ** 2 / 2)[:, None] * q[:, None] ** jnp.arange(analytic.D)[:, None])
            return out

        def field(T, Ex, Ey):  # sum_k T_k(s, t) exp(..) on the grid; T (K, D, D)
            half = jnp.einsum("kab,kbj->kaj", T, Ey)
            return Ex.reshape(-1, Ex.shape[-1]).T @ half.reshape(-1, half.shape[-1])

        def rows(params, tau, sign):  # p / tau + div v / 2 and p as polynomials
            L, U = analytic.split(params)[1], analytic.solution(params)
            return analytic.interior_rows(U, L, tau, sign)[:, 0], U[:, 0]

        @jax.jit
        def residual(params, params0, tau):
            # (J^T r, |r|^2) with r = linear part - g((p + p_0) / 2) in the first row
            b, F = analytic.linear_residual(params, params0, tau, alpha)
            if g is None:
                return b, F
            E, E0 = factors(params), factors(params0)
            (R, P), (R0, P0) = rows(params, tau, 1.0), rows(params0, tau, -1.0)
            G = g((field(P, *E) + field(P0, *E0)) / 2)
            V = jnp.einsum("kai,ij->kaj", E[0], W * G)
            V = jnp.einsum("kaj,kbj->kab", V, E[1])
            T = analytic.interior_rows(analytic.tangents(params), analytic.split(params)[1], tau)[:, :, 0]
            return b - jnp.einsum("kiab,kab->ki", T, V).ravel(), F + jnp.sum(W * G * (G - 2 * (field(R, *E) + field(R0, *E0))))
        self.residual, self.gram = residual, lambda q, tau: np.asarray(analytic.gram(q, tau, alpha))

    def step(self, tau):
        c, p0 = self.c, self.params
        p, shift, mu = p0, c["eps"] ** 2 / tau ** 2, self.mu
        b, F = self.residual(p, p0, tau)
        b, F = np.asarray(b), float(F)
        start = F
        G, factor, jacobians, rejected, in_a_row, gn, fresh, first_mu = self.gram(p, tau), None, 1, 0, 0, 0, True, None
        while gn < c["gauss_steps"] and rejected <= c["max_rejections"]:
            if factor is None:
                A = G.copy()
                A[np.diag_indices_from(A)] += (1.5 * shift + mu) * self.D
                try:
                    factor = scipy.linalg.cho_factor(A, overwrite_a=True)
                except np.linalg.LinAlgError:
                    rejected, mu = rejected + 1, max(10 * mu, shift)
                    continue
            update = -scipy.linalg.cho_solve(factor, b + 0.5 * shift * self.D * (p - p0))
            new = p + update
            far, far_new = 0.5 * shift * np.sum(self.D * (p - p0) ** 2), 0.5 * shift * np.sum(self.D * (new - p0) ** 2)
            predicted = -(2 * b @ update + update @ (G @ update)) + far - far_new
            if predicted < 1e-3 * (F + far):
                if mu <= shift:
                    break
                mu, factor = mu / 100, None
                continue
            b_new, F_new = self.residual(new, p0, tau)
            F_new = float(F_new)
            quality = (F + far - F_new - far_new) / predicted if np.isfinite(F_new) else -1.0
            if quality < 0.1:
                rejected, in_a_row, mu, factor = rejected + 1, in_a_row + 1, max(10 * mu, shift), None
                if not fresh and in_a_row >= 2 and jacobians < c["max_refresh"]:
                    G, jacobians, fresh, in_a_row = self.gram(p, tau), jacobians + 1, True, 0
                continue
            first_mu = mu if first_mu is None else first_mu
            p, b, F, gn, in_a_row, fresh = new, np.asarray(b_new), F_new, gn + 1, 0, False
            if jacobians < c["max_refresh"]:
                G, factor, jacobians, fresh = self.gram(p, tau), None, jacobians + 1, True
                if quality > 0.5:
                    mu = mu / 10 if mu > shift else 0.0
        self.mu = (first_mu or 0.0) / 10 if (first_mu or 0.0) > shift else 0.0
        self.params = p
        self.history.append((float(np.sqrt(max(F, 0.0))), gn, rejected))

    def integrate(self):
        c, frames, start = self.c, [self.params], time.time()
        for n in range(c["N"]):
            self.step(c["T"] / c["N"])
            if (n + 1) % (c["N"] // 6) == 0:
                h = np.array(self.history[-(c["N"] // 6):])
                print(f"  step {n + 1}, {time.time() - start:.0f} s, defect median {np.median(h[:, 0]):.2e} max {h[:, 0].max():.2e}, GN {h[:, 1].mean():.1f}, "
                      f"rejected {h[:, 2].mean():.1f}, smallest width {np.exp(-self.params.reshape(self.net.K, -1)[:, 2:4].max()):.1e}", flush=True)
            if (n + 1) % (c["N"] // c["frames"]) == 0:
                frames.append(self.params)
        self.runtime = time.time() - start
        return frames


def run(config, results):
    c = {**OPTIONS, **config}
    net = Packets(c["K"], "poly", axis=True)
    s = {**DEFAULTS, "m": 0, "R": c["R"], "T": c["T"], "frames": c["frames"], "kappa": c["kappa"], "N": c["N"]}
    scheme = PacketMidpoint(net, initial(c, net), c)
    frames = scheme.integrate()
    ref, exact = extrapolated(s, np.zeros((0, 1)))
    _, midpoint = reference(s, c["N"], np.zeros((0, 1)))
    x = jnp.array(ref.domain.x)
    u = np.array([np.asarray(net.values(q, x)[0]) for q in frames[1:]])
    size = ref.norm(exact[0])
    error, alone = 100 * ref.norm(u - exact[0]) / size, 100 * ref.norm(midpoint[0] - exact[0]) / size
    out = {"config": config, "n_params": net.n_params, "runtime": scheme.runtime, "error": error.tolist(), "error_time": alone.tolist(),
           "trace": [ref.domain.boundary_norms(v[:, 0]).tolist() for v in u], "history": scheme.history, "params": [q.tolist() for q in frames]}
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    pc = lambda v: " ".join("%.2f" % q for q in v)
    print(json.dumps(config), f"\n  {net.n_params} parameters, {scheme.runtime:.0f} s | error % {pc(error)} | time step alone {pc(alone)}", flush=True)


if __name__ == "__main__":
    for text in sys.argv[2:]:
        run(json.loads(text), sys.argv[1])
