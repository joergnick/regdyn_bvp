import json
import sys

from pod import *

# How far do the POD modes generalize? Midpoint rule with N = 480 for the reduced and for the full problem (the time step cancels in the error).
# "new": six pulses from the range of the training; the others leave it in one parameter: (distance, a_c, a_d, width of the pulse)
TESTS = {"distance 0.8": ((0.8, 0, 0), 0.1), "position +0.5": ((0.6, 0.5, 0), 0.1), "direction +0.5": ((0.6, 0, 0.5), 0.1), "direction +1.5": ((0.6, 0, 1.5), 0.1),
         "width 0.13": ((0.6, 0, 0), 0.13), "width 0.08": ((0.6, 0, 0), 0.08)}


def full(domain, mu, sigma, steps=480):
    s, u = pulse(mu, sigma)(domain.x)
    p, zero = u[:, 0].copy(), lambda x, t: np.zeros(x.shape[1])
    s[domain.B], p[domain.B] = 0, 0
    return np.array([[s, p]] + [[a.copy(), b.copy()] for _, a, b in domain.solve(zero, zero, 1.2, steps, steps // 6, s, p)])


def reduced_error(basis, y, n, steps=480):
    # y (7, 2, nodes): full solution at 0, T / 6, ..., T
    domain, a, b, A = basis[0], basis[1][:n], basis[2][:n], basis[3][:n, :n]
    y = y.astype(np.float64)
    q = (domain.K @ y[:, 0].T).T @ a.T + (y[:, 1] * domain.mass) @ b.T
    e = integrate(A, q[0], 1.2 / steps, steps)[::steps // 6]
    size = norm(domain, y[:1, 0], y[:1, 1])[0]
    return [norm(domain, k @ a - y[:, 0], k @ b - y[:, 1])[1:].max() / size for k in (e, q)]


if __name__ == "__main__":
    out, domain = [], reference(DEFAULTS, ())[0]
    cases = {f"new {i}": s[::10] for i, s in enumerate(data(6, 1)[2])}
    cases.update({k: full(domain, *v) for k, v in TESTS.items()})
    print("full solutions ready", flush=True)
    for sims in (48, 24, 12, 6):
        basis = modes(sims)
        for k, y in cases.items():
            r = {"sims": sims, "case": k, "error": {n: reduced_error(basis, y, n) for n in (50, 100, 150, 200, 300, 400)}}
            out.append(r)
            print("sims %d %-15s" % (sims, k), "  ".join("n %d: %.2f (%.2f)" % (n, 100 * e[0], 100 * e[1]) for n, e in r["error"].items()), flush=True)
    json.dump(out, open("results/pod_generalize.json", "w"))
