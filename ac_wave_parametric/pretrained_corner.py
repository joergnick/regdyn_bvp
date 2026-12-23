import fcntl
import json
import os
import sys
import time

import jax
from jax import numpy as jnp
import numpy as np
import scipy.linalg

from corner_network import DEFAULTS, SectorSampler, problem, reference
from experiment import memory_guard
from geometry import WaveSpeed
from integrator import MidpointWave
from pretrained import Pretrained, train
from snapshots import pulse, solve

# Time integration with a pretrained network (pretrained.py), of which only n parameters evolve. usage: python pretrained_corner.py results.jsonl '{"net": {...}, "alpha": 1}'
# mu: starting point and direction of the pulse; (0.6, 0, 0) is the test case of corner_convergence_gn5. No pulse of the training is within `EXCLUDED`.
RUN = dict(net={}, alpha=1, eps=1e-5, N=240, nodes=6.0, jacobians=2, iterations=5, mu=[0.6, 0.0, 0.0], seed=0)


def fit(network, q, u, sampler, steps=60):
    # Levenberg-Marquardt for |u(q) - u|_{L2(Omega)}, u(z) -> (M, 3); relative error on other nodes
    z, w = sampler.interior()
    sw, target, zero = jnp.sqrt(w), jnp.array(u(np.asarray(z))), jnp.zeros((z.shape[1], 2, 3))
    residual = lambda q: np.asarray((sw[:, None] * (network.values(q, z)[0] - target)).T).ravel()
    r, mu = residual(q), 1e-3
    for _ in range(steps):
        J = np.vstack([np.asarray(network.rows(q, z, sw[:, None] * jnp.eye(3)[o], zero)) for o in range(3)])
        G, g, old = J.T @ J, J.T @ r, r @ r
        for _ in range(12):
            new = q - np.linalg.solve(G + mu * np.eye(len(q)), g)
            s = residual(new)
            if s @ s < old:
                break
            mu *= 5
        else:
            break
        q, r, mu = new, s, mu / 5
        if s @ s > (1 - 1e-4) * old:
            break
    z, w = sampler.interior()
    e, t = np.asarray(network.values(q, z)[0]) - np.asarray(u(np.asarray(z))), np.asarray(u(np.asarray(z)))
    return q, float(np.sqrt(np.sum(np.asarray(w)[:, None] * e ** 2) / np.sum(np.asarray(w)[:, None] * t ** 2)))


def run(config):
    r = {**RUN, **config}
    c = {**DEFAULTS, "N": r["N"]}
    trained = train(r["net"])
    network, omega = Pretrained(trained), problem(c)[0]
    n = network.n_params
    q, fit_error = fit(network, network.start(0.0, r["mu"]), lambda z: pulse(r["mu"])(z)[1], SectorSampler(omega, c["R"], max(1500, 3 * n), 16, seed=1))
    sampler = SectorSampler(omega, c["R"], int(max(1500, r["nodes"] * n)), int(max(750, r["nodes"] * n / 2)), seed=r["seed"], graded=True)
    mi = MidpointWave(network, q, WaveSpeed(), sampler, r["eps"], r["iterations"], r["jacobians"], r["alpha"], 1.0, max_refresh=r["jacobians"])
    frames = np.array(mi.integrate(r["N"], c["T"], c["frames"], verbose=False))
    if r["mu"] == RUN["mu"]:
        domain, (exact, midpoint) = reference(c, (3840, r["N"]))
    else:
        domain = reference(c, ())[0]
        exact, midpoint = [[domain.fields(*y) for y in solve(domain, r["mu"], s, c["frames"])[1:]] for s in (1920, r["N"])]
    size = lambda u: float(np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass))
    values, m = [np.asarray(network.values(q, jnp.array(domain.x))[0]) for q in frames[1:]], size(exact[0])
    # best parameters for the exact solution (start: the network H of the training): what the parametrization could reach
    k = np.random.default_rng(0).choice(len(domain.mass), 6000, p=domain.mass / domain.mass.sum())

    class Nodes:
        interior = lambda self: (jnp.array(domain.x[:, k]), jnp.ones(len(k)) / len(k))
    best = [size(np.asarray(network.values(fit(network, network.start(t, r["mu"]), lambda z: e[k], Nodes())[0], jnp.array(domain.x))[0]) - e) / m
            for t, e in zip(np.arange(1, 7) * c["T"] / 6, exact)]
    out = {"config": config, "n": n, "fit": fit_error, "train_error": trained["train_error"], "train_seconds": trained["seconds"], "runtime": mi.runtime,
           "error": [size(u - e) / m for u, e in zip(values, exact)], "error_projection": [size(u - e) / m for u, e in zip(values, midpoint)], "best": best,
           "steps": {s: [float("%.4g" % h.get(s, np.nan)) for h in mi.history] for s in ("seconds", "gn", "rejected", "defect", "check")}}
    return out


if __name__ == "__main__":
    memory_guard()
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    for text in sys.argv[2:]:
        o = run(json.loads(text))
        with open(sys.argv[1], "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(o) + "\n")
        print(text, "n %d, training %.1e, fit %.1e | total %s | without time step %s | best %s | defect %.1e, %.2f s/step" % (
            o["n"], o["train_error"], o["fit"], pc(o["error"]), pc(o["error_projection"]), pc(o["best"]), np.nanmedian(o["steps"]["check"]), np.median(o["steps"]["seconds"])), flush=True)
