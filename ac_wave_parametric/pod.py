import json
import os
import sys
import time

import numpy as np

from corner_network import DEFAULTS, reference
from experiment import CACHE
from snapshots import data, pulse, solve

# Reduced basis for the pulse that runs into the corner: (psi, p) = sum_i q_i(t) (psi_i, p_i), v = -grad psi, with the n leading POD modes
# of the solutions for other pulses (snapshots.py), orthonormal in the energy product (p, p') + (grad psi, grad psi'). Only q in R^n evolves.
# Galerkin: d_t q = A q with A_ij = (grad psi_i, grad p_j) - (grad p_i, grad psi_j), skew symmetric, so that the energy |q|^2 is conserved.
# Implicit midpoint rule. All modes satisfy p = 0 on Gamma, there is no boundary term (and no difference between L2(Gamma) and H1(Gamma)).


def modes(sims, n_max=400, every=2):
    file = os.path.join(CACHE, f"pod_corner_{sims}_{n_max}_{every}.npz")
    domain = reference(DEFAULTS, ())[0]
    if not os.path.exists(file):
        y = data(max(sims, 48), 0)[2][:sims, ::every].reshape(-1, 2, len(domain.mass))
        psi, p = y[:, 0].astype(np.float64), y[:, 1].astype(np.float64)
        G = psi @ (domain.K @ psi.T) + (p * domain.mass) @ p.T
        e, U = np.linalg.eigh((G + G.T) / 2)
        U = U[:, ::-1][:, :n_max] / np.sqrt(np.maximum(e[::-1][:n_max], 1e-14 * e[-1]))
        a, b = U.T @ psi, U.T @ p
        for _ in range(2):  # orthonormal up to rounding, in the order of the modes
            L = np.linalg.cholesky(a @ (domain.K @ a.T) + (b * domain.mass) @ b.T)
            a, b = np.linalg.solve(L, a), np.linalg.solve(L, b)
        C = a @ (domain.K @ b.T)
        np.savez(file, psi=a, p=b, A=C - C.T, energies=e[::-1])
    f = np.load(file)
    return domain, f["psi"], f["p"], f["A"]


def integrate(A, q, tau, steps):
    n, out = len(q), [q]
    P = np.linalg.solve(np.eye(n) - tau / 2 * A, np.eye(n) + tau / 2 * A)
    for _ in range(steps):
        out.append(P @ out[-1])
    return np.array(out)


def norm(domain, psi, p):
    return np.sqrt(np.sum(psi * (domain.K @ psi.T).T, -1) + np.sum(p ** 2 * domain.mass, -1))


def error(basis, mu, n, N, exact, T=1.2):
    # exact (6, 2, nodes) at T / 6, ..., T -> relative errors of the simulation and of the projection
    domain, psi, p, A = basis
    a, b = psi[:n], p[:n]
    s, u = pulse(mu)(domain.x)
    p0 = u[:, 0].copy()
    s[domain.B], p0[domain.B] = 0, 0
    coefficients = lambda s, q: (domain.K @ s.T).T @ a.T + (q * domain.mass) @ b.T
    q = integrate(A[:n, :n], coefficients(s, p0), T / N, N)[N // 6::N // 6]
    size = norm(domain, exact[:1, 0], exact[:1, 1])[0]
    c = coefficients(exact[:, 0], exact[:, 1])
    return [norm(domain, k @ a - exact[:, 0], k @ b - exact[:, 1]) / size for k in (q, c)]


def exact_solution(mu, steps=3840):
    domain = reference(DEFAULTS, ())[0]
    file = os.path.join(CACHE, "exact_corner_%s_%d.npy" % ("_".join("%.6f" % m for m in mu), steps))
    if not os.path.exists(file):
        np.save(file, solve(domain, mu, steps, 6)[1:])
    return np.load(file)


if __name__ == "__main__":
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    test, start = [0.6, 0.0, 0.0], time.time()
    exact = exact_solution(test)
    print("reference %.0f s" % (time.time() - start), flush=True)
    for sims in [int(s) for s in sys.argv[1:]] or [48]:
        basis = modes(sims)
        for n in (50, 75, 100, 150, 200, 300):
            for N in (240, 960, 3840):
                begin = time.time()
                e, q = error(basis, test, n, N, exact)
                print("sims %d n %3d N %4d | total %s | projection %s | %.2f s" % (sims, n, N, pc(e), pc(q), time.time() - begin), flush=True)
