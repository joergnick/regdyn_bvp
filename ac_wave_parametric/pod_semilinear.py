import json
import sys

import jax
from jax import numpy as jnp

from pod import *
from semilinear import DEFAULTS as SEMI, SemilinearReference, extrapolated, reference as semi_reference
from snapshots import parameters

# POD modes (psi_i, p_i) of semilinear solutions for other pulses (parameters() of snapshots.py, the test case and its neighbourhood excluded), used for
# d_t p + div v = g(p) without bumps (semilinear.py). q in R^n evolves: d_t q = A q + sum over the nodes of mass g(p) p_i; midpoint rule, fixed-point iteration.


def compact_pulse(mu, x, sigma=0.1, omega=np.radians(270)):
    # as semilinear.initial_pulse with compact = True, for the starting point and direction mu
    e = lambda a: np.array([np.cos(omega / 2 + a), np.sin(omega / 2 + a)])
    center, d = mu[0] * e(mu[1]), -e(mu[2])

    def psi(y):
        s = jnp.sum((y - center) ** 2)
        return sigma * jnp.exp(-s / (2 * sigma ** 2)) * (1 - jnp.minimum(s / mu[0] ** 2, 1.0) ** 4) ** 2
    values, slope = jax.vmap(psi)(jnp.array(x.T)), jax.vmap(jax.grad(psi))(jnp.array(x.T))
    return np.array(values), -np.array(slope) @ d


if __name__ == "__main__":
    sims, start = int(sys.argv[1]), time.time()
    c, a0 = {**SEMI, "m": 0, "compact": True}, np.zeros((0, 1))
    train = SemilinearReference({**c, "frames": 60})
    d, file = train.domain, os.path.join(CACHE, f"snapshots_semilinear_{sims}.npy")
    # solve() of the reference returns (p, v); psi is needed as well, so it is recorded here through `fields`
    if not os.path.exists(file):
        y, keep = [], d.fields
        for k, mu in enumerate(parameters(sims, 0)):
            s, p = compact_pulse(mu, d.x)
            train.psi0, train.u0 = (lambda x, s=s: s), (lambda x, p=p: np.stack([p, p, p], 1))
            s0, p0 = s.copy(), p.copy()
            s0[d.B] = p0[d.B] = 0
            states = [np.array([s0, p0])]
            d.fields = lambda psi, p: (states.append(np.array([psi, p])), keep(psi, p))[1]
            train.solve(a0[:, 0], 240)
            y += states
            if k % 6 == 5:
                print("training solution", k + 1, "%.0f s" % (time.time() - start), flush=True)
        d.fields = keep
        np.save(file, np.array(y, dtype=np.float32))
    y = np.load(file)[::2].astype(np.float64)
    G = y[:, 0] @ (d.K @ y[:, 0].T) + (y[:, 1] * d.mass) @ y[:, 1].T
    e, U = np.linalg.eigh((G + G.T) / 2)
    U = U[:, ::-1][:, :400] / np.sqrt(e[::-1][:400])
    a, b = U.T @ y[:, 0], U.T @ y[:, 1]
    for _ in range(2):
        L = np.linalg.cholesky(a @ (d.K @ a.T) + (b * d.mass) @ b.T)
        a, b = np.linalg.solve(L, a), np.linalg.solve(L, b)
    C = a @ (d.K @ b.T)
    A = C - C.T
    ref, exact = extrapolated(c, a0)
    exact, x = exact[0], d.x
    psi, p = np.array(ref.psi0(x)), np.array(ref.u0(x)[:, 0])
    s, q = compact_pulse((c["distance"], 0.0, 0.0), x)
    assert np.abs(s - psi).max() < 1e-10 and np.abs(q - p).max() < 1e-8
    psi[d.B] = p[d.B] = 0
    g, out = (lambda p: -c["kappa"] * p ** 3 / (c["p_s"] ** 2 + p ** 2)), []
    for N in (240, 960):
        same = semi_reference(c, N, a0)[1][0]
        for n in (50, 100, 150, 200, 300, 400):
            begin, tau, f, h = time.time(), 1.2 / N, b[:n], a[:n]
            fm, S = f * d.mass, np.linalg.inv(np.eye(n) - tau / 2 * A[:n, :n])
            z, errors, old = h @ (d.K @ psi) + fm @ p, [[], []], None
            for k in range(1, N + 1):
                m = z if old is None else 1.5 * z - 0.5 * old
                old = z
                for _ in range(20):
                    new = S @ (z + tau / 2 * (fm @ g(m @ f)))
                    change, m = np.abs(new - m).max(), new
                    if change < 1e-9:
                        break
                z = 2 * m - z
                if k % (N // 6) == 0:
                    i = len(errors[0])
                    u = d.fields(z @ h, z @ f)
                    for j, r in enumerate((exact, same)):
                        errors[j].append(float(ref.norm(u - r[i]) / ref.norm(exact[i])))
            out.append({"sims": sims, "n": n, "N": N, "total": errors[0], "network": errors[1], "seconds": time.time() - begin})
            print("sims %d N %d n %d total %s | without time step %s | %.1f s" % (sims, N, n, (100 * np.array(errors[0])).round(2), (100 * np.array(errors[1])).round(2), out[-1]["seconds"]), flush=True)
    json.dump(out, open(f"results/pod_semilinear_{sims}.json", "w"))
