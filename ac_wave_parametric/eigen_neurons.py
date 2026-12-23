import fcntl
import json
import os
import sys
import time

import numpy as np
from scipy.special import jn_zeros, jv, jvp

from corner_network import reference
from reduced import Problem, Waves, evolve, fit_values, propagator

# Dirichlet eigenfunctions f_k of the Laplacian on a larger domain B that contains Omega (a square or a disc around the origin), restricted to Omega:
# p = sum_k b_k(t) f_k, v = sum_k a_k(t) grad f_k / sqrt(lambda_k), n = 2 K parameters. They do not vanish on Gamma, so the condition p = 0 enters
# only through the boundary defect of the paper, in L2(Gamma) or H1(Gamma). In Omega the wave equation can be satisfied exactly
# (d_t a_k = -sqrt(lambda_k) b_k, d_t b_k = sqrt(lambda_k) a_k).
# usage: python eigen_neurons.py check | linear          (results/eigen_neurons_linear.jsonl)
FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "eigen_neurons_linear.jsonl")


class Eigen(Waves):
    def __init__(self, shape, size, K):
        # shape "square": (-size, size)^2, "disc": radius size; the K smallest eigenvalues
        self.shape, self.size, self.n_f, self.n = shape, size, K, 2 * K
        if shape == "square":
            m = int(2 * np.sqrt(K)) + 6
            i, j = (q.ravel() for q in np.meshgrid(np.arange(1, m), np.arange(1, m), indexing="ij"))
            lam = (np.pi / (2 * size)) ** 2 * (i ** 2 + j ** 2)
            o = np.argsort(lam, kind="stable")[:K]
            self.index, self.lam = np.stack([i[o], j[o]]), lam[o]
        else:
            m = int(2 * np.sqrt(K)) + 6
            q = [(z / size, nu, part) for nu in range(m) for z in jn_zeros(nu, m) for part in ((0,) if nu == 0 else (0, 1))]
            q = sorted(q)[:K]
            self.index, self.lam = np.array([(nu, part) for _, nu, part in q]).T, np.array([k for k, _, _ in q]) ** 2

    def tables(self, x):
        # f, d_1 f / sqrt(lambda), d_2 f / sqrt(lambda), Laplace f / sqrt(lambda); f has the L2(B) norm 1
        x, L, root = np.asarray(x), self.size, np.sqrt(self.lam)
        if self.shape == "square":
            a, b = (np.pi / (2 * L) * q for q in self.index)
            s, t = a * (x[0][:, None] + L), b * (x[1][:, None] + L)
            f, f1, f2 = np.sin(s) * np.sin(t) / L, a * np.cos(s) * np.sin(t) / L, b * np.sin(s) * np.cos(t) / L
        else:
            r, phi = np.maximum(np.hypot(*x), 1e-12)[:, None], np.arctan2(x[1], x[0])[:, None]
            nu, part = self.index
            c, d = np.where(part == 0, np.cos(nu * phi), np.sin(nu * phi)), nu * np.where(part == 0, -np.sin(nu * phi), np.cos(nu * phi))
            norm = L * np.abs(jv(nu + 1, root * L)) * np.sqrt(np.where(nu == 0, np.pi, np.pi / 2))
            J, dJ = jv(nu, root * r) / norm, root * jvp(nu, root * r) / norm
            f, fr, fp = J * c, dJ * c, J * d / r
            f1, f2 = np.cos(phi) * fr - np.sin(phi) * fp, np.sin(phi) * fr + np.cos(phi) * fp
        return f, f1 / root, f2 / root, -root * f

    def system(self, sampler, alpha):
        # as Waves.system: defect D (theta_{n+1} - theta_n) / tau + S (theta_{n+1} + theta_n) / 2
        (zi, wi), (zb, wb, tb) = sampler.interior(), sampler.boundary()
        root, tb, wi, wb = np.sqrt(self.lam), np.asarray(tb), np.sqrt(np.asarray(wi))[:, None], np.sqrt(np.asarray(wb))[:, None]
        f, f1, f2, lap = (wi * q for q in self.tables(zi))
        g, g1, g2, _ = (wb * q for q in self.tables(zb))
        O, o = np.zeros_like(f), np.zeros_like(g)
        D = [np.hstack([f, O]), np.hstack([O, f1]), np.hstack([O, f2]), np.hstack([g, o])]
        S = [np.hstack([O, lap]), np.hstack([root * f1, O]), np.hstack([root * f2, O]), np.hstack([o, o])]
        if alpha:
            D, S = D + [np.hstack([root * (tb[0][:, None] * g1 + tb[1][:, None] * g2), o])], S + [np.hstack([o, o])]
        return np.vstack(D), np.vstack(S)

    def values(self, x):
        f, f1, f2, _ = self.tables(x)
        O = np.zeros_like(f)
        return np.stack([np.hstack([f, O]), np.hstack([O, f1]), np.hstack([O, f2])])


def check():
    x, h = np.random.default_rng(0).uniform(-0.8, 0.8, (2, 50)), 1e-4
    for shape, size in (("square", 1.4), ("disc", 1.4)):
        e = Eigen(shape, size, 300)
        f, f1, f2, lap = e.tables(x)
        root = np.sqrt(e.lam)
        s = [e.tables(x + h * np.array(d)[:, None])[0] for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        g = np.linspace(-size, size, 301)
        g = (g[1:] + g[:-1]) / 2
        X = np.stack([q.ravel() for q in np.meshgrid(g, g)])
        X = X if shape == "square" else X[:, np.hypot(*X) < size]
        F = e.tables(X)[0]
        G = F.T @ F * (g[1] - g[0]) ** 2
        rel = lambda a, b: np.max(np.abs(a - b)) / np.max(np.abs(b))
        print(shape, "gradient %.1e %.1e, Laplacian %.1e, orthonormal up to %.1e, eigenvalues %.2f ... %.0f, shortest wave length %.3f" % (
            rel((s[0] - s[1]) / (2 * h) / root, f1), rel((s[2] - s[3]) / (2 * h) / root, f2), rel((sum(s) - 4 * f) / h ** 2 / root, lap),
            np.max(np.abs(G - np.eye(300))), e.lam[0], e.lam[-1], 2 * np.pi / root[-1]), flush=True)


    # the motion d_t a = -sqrt(lambda) b, d_t b = sqrt(lambda) a has no defect in Omega
    for shape in ("square", "disc"):
        e, pr = Eigen(shape, 1.4, 50), Problem(500, 200)
        D, S = e.system(pr.sampler, 0)
        root, m = np.sqrt(e.lam), 1500
        A = np.block([[np.zeros((50, 50)), np.diag(root)], [-np.diag(root), np.zeros((50, 50))]])
        print(shape, "defect in Omega of the exact motion %.1e, of its reverse %.1f (relative)" % tuple(np.linalg.norm((D @ B + S)[:m]) / np.linalg.norm(S) for B in (A, -A)))


def linear(jobs, eps=(1e-3, 1e-5), steps=(240,)):
    pc, pr = (lambda v: " ".join("%.1f" % (100 * q) for q in v)), Problem()
    for shape, size, K in jobs:
        start, e = time.time(), Eigen(shape, size, K)
        solve, data, A = fit_values(e, pr.sampler, pr.u0)
        y, V = data(pr.u0), e.values(pr.domain.x)
        th = solve(y)
        fit = float(np.linalg.norm(A @ th - y) / np.linalg.norm(y))
        # best approximation of the reference at the six output times (what this span could do at all)
        exact, w = reference(pr.c, (3840,))[1][0], np.sqrt(pr.domain.mass)
        B = np.vstack([w[:, None] * V[o] for o in range(3)])
        U = np.concatenate([w * exact[:, :, o] for o in range(3)], axis=1).T
        c = np.linalg.lstsq(B, U, rcond=1e-10)[0]
        best = (np.linalg.norm(B @ c - U, axis=0) / np.linalg.norm(U[:, 0])).tolist()
        print(f"{shape} {size} n {e.n} | initial fit {100 * fit:.2f} % | best {pc(best)}", flush=True)
        for alpha in (0, 1):
            D, S = e.system(pr.sampler, alpha)
            for ep in eps:
                for N in steps:
                    total, net = pr.errors(V, evolve(propagator(D, S, 1.2 / N, ep), th, N), N)
                    r = dict(shape=shape, size=size, n=e.n, alpha=alpha, eps=ep, N=N, fit=fit, best=best, total=total.tolist(), network=net.tolist())
                    with open(FILE, "a") as f:
                        fcntl.flock(f, fcntl.LOCK_EX)
                        f.write(json.dumps(r) + "\n")
                    print("   %s eps %.0e N %d | without time step %s | total at T %.1f | %.0f s" % ("L2 H1".split()[alpha], ep, N, pc(net), 100 * total[-1], time.time() - start), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        linear([tuple(q) for q in json.loads(sys.argv[2])], *[tuple(json.loads(q)) for q in sys.argv[3:]])
