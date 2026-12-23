import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import jax
from jax import numpy as jnp

# Reference solution for given parameters a: spectral elements (Gauss-Lobatto-Legendre nodes, lumped mass) in the strip
# coordinates (s, r), element boundaries at the curvature jumps, for the velocity potential psi with
#     p = d_t psi,  v = -grad psi,   c^-2 d_tt psi = Laplace psi,   psi = 0 on Gamma,
# and RK4 in time with a step well below the stability limit (the time error is negligible against the space error).


def gll(n):
    # nodes, weights and differentiation matrix of the Gauss-Lobatto-Legendre rule of degree n
    P = np.polynomial.legendre.Legendre.basis(n)
    x = np.concatenate([[-1.0], np.sort(P.deriv().roots().real), [1.0]])
    w = 2 / (n * (n + 1) * P(x) ** 2)
    D = (P(x)[:, None] / P(x)[None]) / (x[:, None] - x[None] + np.eye(n + 1))
    D[np.diag_indices(n + 1)] = 0.0
    D[0, 0], D[n, n] = -n * (n + 1) / 4, n * (n + 1) / 4
    return x, w, D


def elements(breaks, size, degree):
    # 1D mesh: global nodes, sparse maps (element-local, global): evaluation Q and derivative B, local weights, and the
    # element index of every local node
    x, w, D = gll(degree)
    edges = np.concatenate([np.linspace(a, b, int(np.ceil((b - a) / size - 1e-9)) + 1)[:-1]
                            for a, b in zip(breaks[:-1], breaks[1:])] + [[breaks[-1]]])
    n_el = len(edges) - 1
    local = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(edges[:-1], edges[1:])])
    weights = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])])
    Q = sp.csr_matrix((np.ones(len(local)), (np.arange(len(local)),
                                             (np.arange(n_el)[:, None] * degree + np.arange(degree + 1)).ravel())))
    B = sp.block_diag([2 / (b - a) * D for a, b in zip(edges[:-1], edges[1:])], format="csr") @ Q
    nodes = np.concatenate([local.reshape(n_el, -1)[:, :-1].ravel(), [breaks[-1]]])
    return nodes, Q, B, weights, np.repeat(np.arange(n_el), degree + 1), (edges[:-1] + edges[1:]) / 2


class Reference:
    def __init__(self, domain, speed, psi0, p0, size=0.25, degree=8):
        self.domain, self.speed = domain, speed
        s, Qs, Bs, ws, el, mid = elements(domain.breaks, size, degree)
        r, Qr, Br, wr, _, _ = elements([-domain.w, domain.w], size, degree)
        kappa = domain.kappas[np.searchsorted(domain.breaks, mid, side="right") - 1][el]  # per local node in s
        Wr = Qr.T @ wr
        Is, Ir = sp.identity(len(s)), sp.identity(len(r))
        S, R = np.meshgrid(s, r, indexing="ij")
        h_local = 1 - kappa[:, None] * r[None]  # (local s, global r)
        Ds, Dr = sp.kron(Bs, Ir, "csr"), sp.kron(Is, Br, "csr")
        self.mass = (Qs.T @ (ws[:, None] * h_local) * Wr[None]).ravel()  # lumped, without c^-2
        coeff_s = (ws[:, None] * Wr[None] / h_local).ravel()
        # h is continuous in r: coefficient of the r-part at (global s, local r)
        h_s = Qs.T @ (ws[:, None] * h_local)
        coeff_r = ((Qr @ h_s.T).T * wr[None]).ravel()
        self.K = (Ds.T @ sp.diags(coeff_s) @ Ds + Dr.T @ sp.diags(coeff_r) @ Dr).tocsr()
        self.interior = ((S > 1e-12) & (S < domain.length - 1e-12) & (np.abs(R) < domain.w - 1e-12)).ravel()
        x, _, e_s, e_r = domain.map(jnp.array(S.ravel()), jnp.array(R.ravel()))
        self.x, self.shape = np.asarray(x), S.shape
        # physical gradient: averaged element derivatives (spectrally accurate on both sides of a break)
        mult = sp.diags(1 / np.asarray(Qs.sum(axis=0)).ravel()) @ Qs.T
        d_s = sp.kron(mult, Ir) @ sp.diags(1 / h_local.ravel()) @ Ds
        d_r = sp.kron(Is, sp.diags(1 / np.asarray(Qr.sum(axis=0)).ravel()) @ Qr.T) @ Dr
        self.grad = [(sp.diags(np.asarray(e_s[i])) @ d_s + sp.diags(np.asarray(e_r[i])) @ d_r).tocsr() for i in (0, 1)]
        self.psi0, self.p0 = np.asarray(psi0(x)), np.asarray(p0(x))

    def solve(self, a, times):
        # a (m, K): solutions (len(times), K, N, 3) at the nodes self.x
        K, N = a.shape[1], self.x.shape[1]
        c = np.stack([np.asarray(self.speed(jnp.array(self.x), jnp.repeat(jnp.array(a[:, k:k + 1]), N, axis=1)))
                      for k in range(K)], axis=1)
        factor = c ** 2 * (self.interior / self.mass)[:, None]
        f = lambda psi: -factor * (self.K @ psi)
        v = np.random.default_rng(0).standard_normal((N, K)) * self.interior[:, None]
        for _ in range(60):
            v = f(v / np.linalg.norm(v))
        dt_max = 1.2 / np.sqrt(np.linalg.norm(v))
        psi, p = (np.repeat((self.interior * q)[:, None], K, axis=1) for q in (self.psi0, self.p0))
        out, t = [], 0.0
        for t_end in times:
            n = int(np.ceil((t_end - t) / dt_max - 1e-9))
            dt = (t_end - t) / max(n, 1)
            for _ in range(n):
                k1, l1 = p, f(psi)
                k2, l2 = p + dt / 2 * l1, f(psi + dt / 2 * k1)
                k3, l3 = p + dt / 2 * l2, f(psi + dt / 2 * k2)
                k4, l4 = p + dt * l3, f(psi + dt * k3)
                psi, p = psi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), p + dt / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
            t = t_end
            out.append(np.stack([p, -(self.grad[0] @ psi), -(self.grad[1] @ psi)], axis=-1).transpose(1, 0, 2))
        return np.array(out)

    def solve_midpoint(self, a, T, steps, frames):
        # the (non-parametric) implicit midpoint rule with the given number of steps, at t = 0, T / frames, ..., T
        (K, N), tau, i = (a.shape[1], self.x.shape[1]), T / steps, np.flatnonzero(self.interior)
        stiffness = self.K[i][:, i].tocsc()
        out = np.zeros((frames + 1, K, N, 3))
        for k in range(K):
            c = np.asarray(self.speed(jnp.array(self.x), jnp.repeat(jnp.array(a[:, k:k + 1]), N, axis=1)))
            M = sp.diags((self.mass / c ** 2)[i]).tocsc()
            solve = splu(M + tau ** 2 / 4 * stiffness).solve
            psi, p = self.psi0[i], self.p0[i]
            for n in range(steps + 1):
                if n % (steps // frames) == 0:
                    full = np.zeros((2, N))
                    full[:, i] = p, psi
                    out[n // (steps // frames), k] = np.stack([full[0], -(self.grad[0] @ full[1]),
                                                               -(self.grad[1] @ full[1])], axis=-1)
                p_new = solve(M @ p - tau * (stiffness @ (psi + tau / 4 * p)))
                psi, p = psi + tau / 2 * (p + p_new), p_new
        return out

    def norms(self, u):
        # L2(Omega) norms of u (..., N, 3)
        return np.sqrt(np.sum(u ** 2, axis=-1) @ self.mass)
