import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from reference import elements

# Which norm of a boundary defect controls the error of the acoustic wave equation, on a domain with a corner?
# Omega = sector {0 < r < R, 0 < phi < omega}: convex for omega < pi, reentrant for omega > pi, a slit for omega = 2 pi.
# The error e = (p, v) caused by wrong boundary values g alone solves
#     d_t p + div v = 0,   d_t v + grad p = 0,   p = g on Gamma,   e(0) = 0,
# i.e. p = d_t psi, v = -grad psi with d_tt psi = Laplace psi and psi = G := int_0^t g on Gamma. With the harmonic
# extension H, grad(psi) = grad(psi - H G) + grad(H G) is an orthogonal sum in L2(Omega), therefore
#     ||e(t)||^2 = ||p||^2 + ||grad(psi - H G)||^2 + |G(t)|^2_{H^{1/2}(Gamma)},   |G|_{H^{1/2}(Gamma)} := ||grad H G||.
# usage: python corner.py check | run results.jsonl [angles]; figure: plots.py corner


class Sector:
    # spectral elements in polar coordinates, all nodes on Gamma carry prescribed values, implicit midpoint rule
    def __init__(self, omega, radii, n_phi, degree=8):
        self.omega, self.R = omega, radii[-1]
        r, Qr, Br, wr, _, _ = elements(radii, 10.0, degree)
        f, Qf, Bf, wf, _, _ = elements(np.linspace(0, omega, n_phi + 1), 10.0, degree)
        r_local = Qr @ r
        inverse = np.divide(wr, r_local, out=np.zeros_like(wr), where=r_local > 0)  # d_phi vanishes at r = 0
        Wf = Qf.T @ wf
        self.K = (sp.kron(Br.T @ sp.diags(wr * r_local) @ Br, sp.diags(Wf))
                  + sp.kron(sp.diags(Qr.T @ inverse), Bf.T @ sp.diags(wf) @ Bf)).tocsr()
        self.mass = np.multiply.outer(Qr.T @ (wr * r_local), Wf).ravel()
        self.r, self.phi = (q.ravel() for q in np.meshgrid(r, f, indexing="ij"))
        self.x = np.stack([self.r * np.cos(self.phi), self.r * np.sin(self.phi)])
        shape, index = (len(r), len(f)), np.arange(len(r) * len(f)).reshape(len(r), len(f))
        self.shape, self.sides = shape, (index[:, 0], index[:, -1])
        inner = np.zeros(shape, bool)
        inner[1:-1, 1:-1] = True
        self.I, self.B = np.flatnonzero(inner), np.flatnonzero(~inner)
        self.K_II, self.K_IB = self.K[self.I][:, self.I].tocsc(), self.K[self.I][:, self.B].tocsr()
        self.harmonic = splu(self.K_II)
        self.Q, self.D, self.w = Qr, Br, wr
        self.arc, self.Wf, self.Df, self.wf = index[-1], Wf, Bf, wf
        # derivatives d_r and d_phi / r at the nodes, averaged over the elements (r = 0 has no weight in the norms)
        average = lambda Q, D: sp.diags(1 / np.asarray(Q.sum(axis=0)).ravel()) @ Q.T @ D
        inv_r = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0)
        self.d_r = sp.kron(average(Qr, Br), sp.identity(len(f))).tocsr()
        self.d_phi = sp.kron(sp.diags(inv_r), average(Qf, Bf)).tocsr()

    def boundary_norms(self, g):
        # L2(Gamma), H^{1/2}(Gamma) (seminorm) and H1(Gamma) (seminorm) of nodal values
        l2 = sum(self.w @ (self.Q @ g[s]) ** 2 for s in self.sides) + self.R * self.Wf @ g[self.arc] ** 2
        h1 = sum(self.w @ (self.D @ g[s]) ** 2 for s in self.sides) + self.wf @ (self.Df @ g[self.arc]) ** 2 / self.R
        u = np.zeros(len(self.mass))
        u[self.B] = g[self.B]
        u[self.I] = -self.harmonic.solve(self.K_IB @ g[self.B])
        return np.sqrt([l2, max(u @ (self.K @ u), 0.0), h1])

    def fields(self, psi, p):
        # (p, v) = (p, -grad psi) at the nodes
        a, b, c, s = self.d_r @ psi, self.d_phi @ psi, np.cos(self.phi), np.sin(self.phi)
        return np.stack([p, -(c * a - s * b), -(s * a + c * b)], axis=1)

    def solve(self, G, g, T, steps, every, psi0=None, p0=None):
        # G(x, t), g = d_t G as functions of the nodes (2, N) and t; yields t, psi, p
        tau, I, B = T / steps, self.I, self.B
        M = self.mass[I]
        step = splu((sp.diags(M) + tau ** 2 / 4 * self.K_II).tocsc())
        psi, p = (np.zeros(len(self.mass)) if q is None else q.copy() for q in (psi0, p0))
        Gn = G(self.x, 0.0)[B]
        for n in range(1, steps + 1):
            Gp = G(self.x, n * tau)[B]
            rhs = M * p[I] - tau * (self.K_II @ (psi[I] + tau / 4 * p[I]) + self.K_IB @ (0.5 * (Gn + Gp)))
            new = step.solve(rhs)
            psi[I] += tau / 2 * (p[I] + new)
            p[I], psi[B], Gn = new, Gp, Gp
            if n % every == 0:
                p[B] = g(self.x, n * tau)[B]
                yield n * tau, psi, p


def radial_mesh(R, smallest, size, growth=1.8):
    # elements growing from the corner until they have the given size
    edges, h = [0.0], smallest
    while edges[-1] < R - 1e-12:
        edges.append(edges[-1] + h)
        h = min(growth * h, size)
    edges = np.array(edges[:-1] if R - edges[-2] < 0.5 * (edges[-1] - edges[-2]) and len(edges) > 2 else edges)
    return edges * R / edges[-1]


def cutoff(r, a=0.6, b=1.0):
    # smooth: 1 for r < a, 0 for r > b
    q = np.clip((r - a) / (b - a), 0, 1)
    f = lambda s: np.where(s > 0, np.exp(-1 / np.maximum(s, 1e-12)), 0.0)
    return f(1 - q) / (f(1 - q) + f(q))


def travelling(omega, sigma, direction, localized=True):
    # G = cutoff * f(q), q = (d x - t + D) / sigma, f = Gauss: trace of the free plane pulse psi = f(q), p = -f'(q) / sigma,
    # which runs into the corner (passes it at t = D) as if there were no walls; d: bisector or along the wall phi = 0
    angle = omega / 2 if direction == "bisector" else 0.0
    d, D = -np.array([np.cos(angle), np.sin(angle)]), 1.0 + 5 * sigma
    if not localized:
        D = 1.5 + 5.5 * sigma
    chi = (lambda x: cutoff(np.hypot(*x))) if localized else (lambda x: 1.0)
    q = lambda x, t: (d @ x - t + D) / sigma
    f = lambda s: np.exp(-s ** 2 / 2)
    G = lambda x, t: chi(x) * f(q(x, t))
    g = lambda x, t: chi(x) * q(x, t) / sigma * f(q(x, t))
    dg = lambda x, t: chi(x) * (q(x, t) ** 2 - 1) / sigma ** 2 * f(q(x, t))
    return G, g, dg, D + 1.0


def resting(rho):
    # defect d_t g = exp(-r^2 / (2 rho^2)) on both walls, constant in time
    f = lambda x: np.where(np.hypot(*x) < 1.4, np.exp(-(x[0] ** 2 + x[1] ** 2) / (2 * rho ** 2)), 0.0)
    return lambda x, t: t ** 2 / 2 * f(x), lambda x, t: t * f(x), lambda x, t: f(x), 1.0


def experiment(kind, omega, width, direction="bisector", R=1.5, fine=1.0):
    if kind == "travelling":
        size = 2 * width / fine
        G, g, dg, T = travelling(omega, width, direction)
        domain = Sector(omega, radial_mesh(R, size / 30, size), max(3, int(np.ceil(omega * R / size))))
        steps = int(np.ceil(T / (width / 35) * fine / 100)) * 100
    else:
        G, g, dg, T = resting(width)
        domain = Sector(omega, radial_mesh(R, width / 8 / fine, 0.25 / fine), int(np.ceil(omega / 0.4 * fine)))
        steps = int(200 * fine)
    every = max(1, steps // 100)
    times, parts, norms_g, norms_dg = [], [], [], []
    for t, psi, p in domain.solve(G, g, T, steps, every):
        half = domain.boundary_norms(G(domain.x, t))[1]
        times.append(t)
        parts.append([np.sqrt(domain.mass @ p ** 2), np.sqrt(psi @ (domain.K @ psi)), half])
        norms_g.append(domain.boundary_norms(g(domain.x, t)))
        norms_dg.append(domain.boundary_norms(dg(domain.x, t)))
    parts, ng, nd, dt = np.array(parts), np.array(norms_g), np.array(norms_dg), times[0]
    full = lambda n: np.stack([n[:, 0], np.hypot(n[:, 0], n[:, 1]), np.hypot(n[:, 0], n[:, 2])])  # L2, H^{1/2}, H1
    error = np.hypot(parts[:, 0], parts[:, 1])
    bounded = np.sqrt(np.maximum(error ** 2 - parts[:, 2] ** 2, 0))  # p and grad(psi - H G)
    return {"kind": kind, "omega": omega, "width": width, "direction": direction, "fine": fine, "nodes": len(domain.mass),
            "error": float(error.max()), "pressure": float(parts[:, 0].max()), "velocity": float(parts[:, 1].max()),
            "half": float(parts[:, 2].max()), "rest": float(bounded.max()),
            "defect": (full(nd).sum(axis=1) * dt).tolist(),  # int_0^T ||d_t g|| dt in L2, H^{1/2}, H1(Gamma)
            "g_L2": float(np.sqrt(np.sum(ng[:, 0] ** 2) * dt))}  # L2(0, T; L2(Gamma))


def harmonic_extension_norm(omega, smallest, R=1.5, iterations=200):
    # largest ratio ||H phi||_{L2(Omega)} / ||phi||_{L2(Gamma)} on a mesh that is refined down to `smallest` at the corner
    d = Sector(omega, radial_mesh(R, smallest, 0.25), int(np.ceil(omega / 0.4)))
    n_r, n_phi = d.shape
    weight = np.zeros(d.shape)
    for j in (0, -1):
        weight[:, j] += d.Q.T @ d.w
    weight[-1] += R * d.Wf
    weight[0] = weight[0].sum()  # all nodes with r = 0 are the same point
    W = weight.ravel()[d.B]
    corner = d.B < n_phi  # nodes with r = 0
    g = np.random.default_rng(0).standard_normal(len(d.B))
    g[corner] = g[0]
    norm = lambda g: np.sqrt(np.sum((W * g ** 2)[~corner]) + (W * g ** 2)[0])
    for _ in range(iterations):
        g = g / norm(g)
        u = -d.harmonic.solve(d.K_IB @ g)
        value = np.sqrt(d.mass[d.I] @ u ** 2)
        q = -(d.K_IB.T @ d.harmonic.solve(d.mass[d.I] * u))
        q[corner] = q[corner].sum()
        g = q / W
    return float(value)


def check():
    # boundary values of the free pulse on all of Gamma: the solution is the free pulse itself
    for omega in (np.pi / 2, 1.5 * np.pi, 2 * np.pi):
        for fine in (1, 1.5):
            sigma, R, size = 0.15, 1.5, 0.3 / fine
            G, g, _, _ = travelling(omega, sigma, "bisector", localized=False)
            domain = Sector(omega, radial_mesh(R, size / 30, size), int(np.ceil(omega * R / size)))
            for t, psi, p in domain.solve(G, g, 2.5, int(1000 * fine), int(1000 * fine)):
                e, n = psi - G(domain.x, t), G(domain.x, t)
                ep, np_ = p - g(domain.x, t), g(domain.x, t)
                print("omega %3.0f deg, refinement %.1f: relative error p %.1e, v %.1e"
                      % (np.degrees(omega), fine, np.sqrt(domain.mass @ ep ** 2 / (domain.mass @ np_ ** 2)),
                         np.sqrt(e @ (domain.K @ e) / (n @ (domain.K @ n)))), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "run":
        with open(sys.argv[2], "w") as f:
            for omega in np.radians([float(v) for v in sys.argv[3:]] or [90, 180, 270, 330, 360]):
                cases = [("resting", w, "-") for w in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625)]
                cases += [("travelling", w, d) for d in ("bisector", "wall") for w in (0.2, 0.14, 0.1, 0.07, 0.05)]
                for kind, width, direction in cases:
                    out = experiment(kind, omega, width, direction)
                    f.write(json.dumps(out) + "\n")
                    f.flush()
                    print("%3.0f deg %-10s %-8s width %.4f: error %.3e (p %.3e, v %.3e, half %.3e, rest %.3e) | error / defect in L2 %.3f, H1/2 %.3f, H1 %.3f | rest / |g|_L2L2 %.3f"
                          % (np.degrees(omega), kind, direction, width, out["error"], out["pressure"], out["velocity"], out["half"],
                             out["rest"], *[out["error"] / d for d in out["defect"]], out["rest"] / out["g_L2"]), flush=True)
