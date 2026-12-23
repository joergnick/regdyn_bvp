import json
import os
import sys
import time

import numpy as np
import scipy.linalg

from corner_network import DEFAULTS, SectorSampler, problem, reference

# Few parameters for the pulse that runs into the corner (corner_network.py): u(t) = (p, v) with p = sum_i a_i(t) f_i, v = grad sum_i b_i(t) f_i
# (v stays a gradient, since d_t v = -grad p and v_0 = -grad psi_0). The f_i are fixed, only the coefficients evolve, as in a DeepONet with
# a fixed trunk or a reduced basis method; the time step is the regularized midpoint rule of integrator.py (defect in L2(Omega) and in
# L2(Gamma) or H1(Gamma), eps^2 |d theta|^2 / tau^2), here one linear least squares problem with the same matrix in every step.
# f_i: waves cos(k x), sin(k x), k = 2 pi (i, j) / period, |k| <= 2 pi b_max, and combinations of them (`compress`, `pod`).


class Waves:
    def __init__(self, period=3.0, b_max=4.0):
        K = int(np.floor(period * b_max))
        g = [(i, j) for i in range(K + 1) for j in range(-K, K + 1) if (i > 0 or j > 0) and i * i + j * j <= (period * b_max) ** 2]
        self.k = 2 * np.pi / period * np.array(g, dtype=float)
        self.n_f = 2 * len(self.k)
        self.n = 2 * self.n_f + 1  # p: also the constant

    def tables(self, x):
        # f, d_1 f, d_2 f, Laplace f at the nodes x (2, M)
        q = np.asarray(x).T @ self.k.T
        c, s, k = np.cos(q), np.sin(q), self.k
        return np.hstack([c, s]), np.hstack([-s * k[:, 0], c * k[:, 0]]), np.hstack([-s * k[:, 1], c * k[:, 1]]), -np.hstack([c, s]) * np.tile(np.sum(k ** 2, 1), 2)

    def values(self, x):
        # (3, M, n): p, v_1, v_2
        f, f1, f2, _ = self.tables(x)
        M, out = len(f), np.zeros((3, x.shape[1], self.n))
        out[0, :, 0], out[0, :, 1:1 + self.n_f] = 1, f
        out[1, :, 1 + self.n_f:], out[2, :, 1 + self.n_f:] = f1, f2
        return out

    def system(self, sampler, alpha):
        # weighted matrices D, S with the defect D (theta_{n+1} - theta_n) / tau + S (theta_{n+1} + theta_n) / 2
        (zi, wi), (zb, wb, tb) = sampler.interior(), sampler.boundary()
        zi, zb, tb, wi, wb = (np.asarray(q) for q in (zi, zb, tb, wi, wb))
        n_f, wi, wb = self.n_f, np.sqrt(wi)[:, None], np.sqrt(wb)[:, None]
        f, f1, f2, lap = (wi * q for q in self.tables(zi))
        M, O = len(f), np.zeros_like(f)
        one, zero = wi, 0 * wi
        D = [np.hstack([one, f, O]), np.hstack([zero, O, f1]), np.hstack([zero, O, f2])]
        S = [np.hstack([zero, O, lap]), np.hstack([zero, f1, O]), np.hstack([zero, f2, O])]
        g, g1, g2, _ = self.tables(zb)
        O = np.zeros_like(g)
        D += [np.hstack([wb, wb * g, O])] + ([np.hstack([0 * wb, wb * (tb[0][:, None] * g1 + tb[1][:, None] * g2), O])] if alpha else [])
        S += [np.zeros((len(g), self.n))] * (1 + alpha)
        return np.vstack(D), np.vstack(S)


def lsq(A, s):
    # function y -> argmin |A x - y|^2 + s^2 |x|^2
    Q, R = scipy.linalg.qr(np.vstack([A, s * np.eye(A.shape[1])]), mode="economic", overwrite_a=True, check_finite=False)
    return lambda y: scipy.linalg.solve_triangular(R, Q[:len(y)].T @ y, check_finite=False)


def propagator(D, S, tau, eps):
    # theta_{n+1} = P theta_n
    return np.eye(D.shape[1]) - lsq(D / tau + S / 2, eps / tau)(S)


def evolve(P, theta, N):
    out = [theta]
    for _ in range(N):
        out.append(P @ out[-1])
    return np.array(out)


class Problem:
    # quadrature nodes, initial values and reference of the test case, once for all parametrizations
    def __init__(self, n_interior=8000, n_boundary=3000, **config):
        self.c = {**DEFAULTS, **config}
        self.omega, _, self.u0 = problem(self.c)
        self.sampler = SectorSampler(self.omega, self.c["R"], n_interior, n_boundary, seed=0, graded=True)
        self.domain, _ = reference(self.c, ())

    def errors(self, V, thetas, N):
        # V = values at domain.x (3, M, n), thetas (N + 1, n): total error, and error against the midpoint rule without network
        exact, midpoint = reference(self.c, (3840, N))[1]
        every, m = N // self.c["frames"], self.domain.mass
        u = np.einsum("omn,tn->tmo", V, thetas[every::every], optimize=True)
        size = lambda q: np.sqrt(np.einsum("tmo,m->t", q ** 2, m))
        n = size(exact[:1])[0]
        return size(u - exact) / n, size(u - midpoint) / n


def fit_values(waves, sampler, u0, s=1e-6):
    z, w = (np.asarray(q) for q in sampler.interior())
    V, w = waves.values(z), np.sqrt(w)
    A = np.vstack([w[:, None] * V[o] for o in range(3)])
    y = np.asarray(u0(z))
    return lsq(A, s), lambda u: np.concatenate([w * np.asarray(u(z))[:, o] for o in range(3)]), A


if __name__ == "__main__":
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    pr = Problem()
    for period, b in [(3.0, 3.0), (3.0, 4.0), (3.0, 5.0)]:
        start, w = time.time(), Waves(period, b)
        solve, data, A = fit_values(w, pr.sampler, pr.u0)
        y = data(pr.u0)
        th0, V = solve(y), w.values(pr.domain.x)
        print("period", period, "b", b, "n", w.n, "fit %.1e" % (np.linalg.norm(A @ th0 - y) / np.linalg.norm(y)), "|theta| %.1e" % np.linalg.norm(th0), flush=True)
        for alpha in (0, 1):
            D, S = w.system(pr.sampler, alpha)
            for eps in (1e-3, 1e-5):
                for N in (240, 960):
                    e, q = pr.errors(V, evolve(propagator(D, S, 1.2 / N, eps), th0, N), N)
                    print("  %s eps %.0e N %d total %s | without time step %s | %.0f s" % ("L2 H1".split()[alpha], eps, N, pc(e), pc(q), time.time() - start), flush=True)
