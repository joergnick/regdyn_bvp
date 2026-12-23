import json
import sys

import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from pod import *
from pod_generalize import TESTS, full
from universal import start_points

# Without training data: psi = sum_k a_k(t) f_k, p = sum_k b_k(t) f_k with the first n / 2 Dirichlet eigenfunctions of the Laplacian on Omega (computed
# numerically, for any domain). n = 2 K parameters (a, b) evolve; d_t a_k = b_k, d_t b_k = -lambda_k a_k. Implicit midpoint rule with the step of the full problem.


def eigenbasis(K):
    file, domain = os.path.join(CACHE, f"eigen_corner_{K}.npz"), reference(DEFAULTS, ())[0]
    if not os.path.exists(file):
        M = sp.diags(domain.mass[domain.I])
        lam, U = eigsh(domain.K_II, k=K, M=M.tocsc(), sigma=0.0)
        np.savez(file, lam=lam, U=U)
    f = np.load(file)
    F = np.zeros((len(f["lam"]), len(domain.mass)))
    F[:, domain.I] = f["U"].T
    return domain, f["lam"], F


def simulate(basis, y, K, steps=480):
    # y (7, 2, nodes): full solution at 0, T / 6, ..., T; relative errors at T / 6, ..., T
    domain, lam, F = basis[0], basis[1][:K], basis[2][:K]
    y, tau = y.astype(np.float64), 1.2 / steps
    a, b = F @ (domain.mass * y[0, 0]), F @ (domain.mass * y[0, 1])
    s, out = tau ** 2 / 4 * lam, []
    for n in range(1, steps + 1):
        a, b = ((1 - s) * a + tau * b) / (1 + s), ((1 - s) * b - tau * lam * a) / (1 + s)
        if n % (steps // 6) == 0:
            k = len(out) + 1
            out.append(norm(domain, (a @ F - y[k, 0])[None], (b @ F - y[k, 1])[None])[0])
    return np.array(out) / norm(domain, y[:1, 0], y[:1, 1])[0]


if __name__ == "__main__":
    start = time.time()
    basis = eigenbasis(480)
    print("eigenfunctions %.0f s, largest frequency %.2f" % (time.time() - start, np.sqrt(basis[1][-1]) / 2 / np.pi), flush=True)
    rng, out, sizes = np.random.default_rng(77), {}, (100, 200, 300, 400, 500, 600, 700, 800, 960)
    cases = {"test case": ((0.6, 0, 0), 0.1), **TESTS, **{f"anywhere {i}": (mu, 0.1) for i, mu in enumerate(start_points(5, rng))}}
    for k, v in cases.items():
        y = full(basis[0], *v)
        out[k] = {n: simulate(basis, y, n // 2).tolist() for n in sizes}
        print("%-15s" % k, "  ".join("n %d: %.2f" % (n, 100 * max(e)) for n, e in out[k].items()), flush=True)
    json.dump(out, open("results/eigenbasis.json", "w"))
