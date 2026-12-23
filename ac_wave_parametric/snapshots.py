import os
import sys
import time

import numpy as np

from corner_network import DEFAULTS, reference
from experiment import CACHE

# Solutions for other pulses than the test case: starting point c and direction d are varied, d = -(cos, sin)(omega / 2 + a_d),
# c = distance (cos, sin)(omega / 2 + a_c), with (distance, a_c, a_d) uniform in RANGE. The test case is (0.6, 0, 0); pulses closer to it
# than EXCLUDED (in units of the half widths of RANGE, Euclidean) are never used for training.
RANGE = np.array([[0.5, 0.7], [-0.25, 0.25], [-0.25, 0.25]])
EXCLUDED = 0.25


def parameters(n, seed):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        q = rng.uniform(-1, 1, 3)
        if np.linalg.norm(q) > EXCLUDED:
            out.append(RANGE.mean(1) + q * np.diff(RANGE)[:, 0] / 2)
    return np.array(out)


def pulse(mu, sigma=0.1, omega=np.radians(270)):
    # psi_0, p_0, v_0 as functions of x (2, M)
    direction = lambda a: np.array([np.cos(omega / 2 + a), np.sin(omega / 2 + a)])
    c, d = mu[0] * direction(mu[1]), -direction(mu[2])

    def f(x):
        y = np.asarray(x) - c[:, None]
        psi = sigma * np.exp(-np.sum(y ** 2, 0) / (2 * sigma ** 2))
        g = -y / sigma ** 2 * psi
        return psi, np.stack([-(d @ g), -g[0], -g[1]], axis=1)
    return f


def solve(domain, mu, steps=480, frames=60, T=1.2):
    # (frames + 1, 2, nodes): psi and p; v = -grad psi
    psi, u = pulse(mu)(domain.x)
    p, zero = u[:, 0].copy(), lambda x, t: np.zeros(x.shape[1])
    psi[domain.B], p[domain.B] = 0, 0
    return np.array([[psi, p]] + [[a.copy(), b.copy()] for _, a, b in domain.solve(zero, zero, T, steps, steps // frames, psi, p)])


def data(n, seed):
    file = os.path.join(CACHE, f"snapshots_corner_{n}_{seed}.npz")
    domain, mu = reference(DEFAULTS, ())[0], parameters(n, seed)
    if not os.path.exists(file):
        np.savez(file, mu=mu, y=np.array([solve(domain, m) for m in mu]).astype(np.float32))
    return domain, mu, np.load(file)["y"]


if __name__ == "__main__":
    start = time.time()
    domain, mu, y = data(int(sys.argv[1]), int(sys.argv[2]))
    print(y.shape, "%.0f s" % (time.time() - start))
