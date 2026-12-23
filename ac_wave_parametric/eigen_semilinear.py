import json

import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from pod import *
from semilinear import DEFAULTS as SEMI, extrapolated, reference as semi_reference

# The eigenfunctions of eigenbasis.py for the semilinear equation d_t p + div v = g(p), g(p) = -kappa p^3 / (p_s^2 + p^2) (semilinear.py without bumps):
# d_t a_k = b_k, d_t b_k = -lambda_k a_k + (g(p), f_k), n = 2 K parameters (a, b). Implicit midpoint rule, fixed-point iteration for the midpoint value.
if __name__ == "__main__":
    c, a0, start = {**SEMI, "m": 0, "compact": True}, np.zeros((0, 1)), time.time()
    ref, exact = extrapolated(c, a0)
    d, exact = ref.domain, exact[0]
    lam, U = eigsh(d.K_II, k=480, M=sp.diags(d.mass[d.I]).tocsc(), sigma=0.0)
    F = np.zeros((480, len(d.mass)))
    F[:, d.I] = U.T
    print("nodes", len(d.mass), "reference and eigenfunctions %.0f s" % (time.time() - start), flush=True)
    g, size, out = (lambda p: -c["kappa"] * p ** 3 / (c["p_s"] ** 2 + p ** 2)), None, []
    x = d.x
    psi, p = np.array(ref.psi0(x)), np.array(ref.u0(x)[:, 0])
    psi[d.B] = p[d.B] = 0
    for N in (240, 960):
        same = semi_reference(c, N, a0)[1][0]
        for n in (200, 400, 500, 600, 800, 960):
            begin, K, tau = time.time(), n // 2, 1.2 / N
            f, l = F[:K], lam[:K]
            a, b, e = f @ (d.mass * psi), f @ (d.mass * p), [[], []]
            fm, q = (f * d.mass), None
            for k in range(1, N + 1):
                q = b if q is None else 1.5 * b - 0.5 * old  # extrapolated midpoint value
                old = b
                for _ in range(20):
                    new = (b - tau / 2 * l * a + tau / 2 * (fm @ g(q @ f))) / (1 + tau ** 2 / 4 * l)
                    change, q = np.abs(new - q).max(), new
                    if change < 1e-9:
                        break
                a, b = a + tau * q, 2 * q - b
                if k % (N // 6) == 0:
                    u, i = d.fields(a @ f, b @ f), len(e[0])
                    e[0].append(float(ref.norm(u - exact[i])))
                    e[1].append(float(ref.norm(u - same[i])))
            scale = float(ref.norm(np.array(ref.u0(x))))
            e = (np.array(e) / [[float(ref.norm(exact[i])) for i in range(6)]])  # relative to the solution at the same time
            out.append({"n": n, "N": N, "total": e[0].tolist(), "network": e[1].tolist(), "seconds": time.time() - begin})
            print("N %d n %d total %s | without time step %s | %.1f s" % (N, n, (100 * e[0]).round(2), (100 * e[1]).round(2), out[-1]["seconds"]), flush=True)
    json.dump(out, open("results/eigen_semilinear.json", "w"))
