import json
import sys

from pod import *
from pod_generalize import TESTS, full, reduced_error

# POD modes for all pulses of width sigma = 0.1 in the domain, not only for those that run into the corner: every training solution starts from a
# random superposition of 40 pulses, starting points uniform in Omega with distance > 0.25 from Gamma, directions uniform, amplitudes N(0, 1).
# The equation is linear, so the snapshots are random samples of the space that all these solutions span (as in a randomized SVD).


def start_points(n, rng, R=1.2, omega=np.radians(270), gap=0.25):
    out = []
    while len(out) < n:
        x = rng.uniform(-R, R, 2)
        r, phi = np.hypot(*x), np.arctan2(x[1], x[0]) % (2 * np.pi)
        wall = [r * abs(np.sin(a)) if np.cos(a) > 0 else r for a in (phi, omega - phi)]
        if phi < omega and r < R - gap and min(wall) > gap:
            out.append((r, phi - omega / 2, rng.uniform(-np.pi, np.pi)))
    return out


def basis_of(y, n_max):
    domain = reference(DEFAULTS, ())[0]
    psi, p = y[:, 0].astype(np.float64), y[:, 1].astype(np.float64)
    G = psi @ (domain.K @ psi.T) + (p * domain.mass) @ p.T
    e, U = np.linalg.eigh((G + G.T) / 2)
    U = U[:, ::-1][:, :n_max] / np.sqrt(np.maximum(e[::-1][:n_max], 1e-14 * e[-1]))
    a, b = U.T @ psi, U.T @ p
    for _ in range(2):
        L = np.linalg.cholesky(a @ (domain.K @ a.T) + (b * domain.mass) @ b.T)
        a, b = np.linalg.solve(L, a), np.linalg.solve(L, b)
    C = a @ (domain.K @ b.T)
    return domain, a, b, C - C.T


def universal(sims=48, n_max=900, pulses=40, frames=60, steps=480):
    file = os.path.join(CACHE, f"universal_corner_{sims}_{n_max}_{pulses}_{frames}.npz")
    domain, rng = reference(DEFAULTS, ())[0], np.random.default_rng(5)
    if not os.path.exists(file):
        y, zero = [], lambda x, t: np.zeros(x.shape[1])
        for k in range(sims):
            s, p = np.zeros(len(domain.mass)), np.zeros(len(domain.mass))
            for mu in start_points(pulses, rng):
                a, (q, u) = rng.standard_normal(), pulse(mu)(domain.x)
                s, p = s + a * q, p + a * u[:, 0]
            s[domain.B], p[domain.B] = 0, 0
            y += [np.array([s, p], dtype=np.float32)] + [np.array([a, b], dtype=np.float32) for _, a, b in domain.solve(zero, zero, 1.2, steps, steps // frames, s, p)]
            if k % 8 == 7:
                print("training solution", k + 1, flush=True)
        _, a, b, A = basis_of(np.array(y), n_max)
        np.savez(file, psi=a, p=b, A=A)
    f = np.load(file)
    return domain, f["psi"], f["p"], f["A"]


if __name__ == "__main__":
    basis, rng, sizes = universal(), np.random.default_rng(77), (200, 300, 400, 500, 600, 700, 900)
    domain, out = basis[0], []
    cases = {"test case": ((0.6, 0, 0), 0.1), **TESTS, **{f"anywhere {i}": (mu, 0.1) for i, mu in enumerate(start_points(5, rng))}}
    for k, v in cases.items():
        y = full(domain, *v)
        r = {"case": k, "mu": list(map(float, v[0])), "width": v[1], "error": {n: reduced_error(basis, y, n) for n in sizes}}
        out.append(r)
        print("%-15s" % k, "  ".join("n %d: %.2f (%.2f)" % (n, 100 * e[0], 100 * e[1]) for n, e in r["error"].items()), flush=True)
    json.dump(out, open("results/universal.json", "w"))
