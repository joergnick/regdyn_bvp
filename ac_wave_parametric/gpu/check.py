import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]

import jax
from jax import numpy as jnp
import numpy as np

from corner_network import SectorSampler
from geometry import WaveSpeed
from integrator import MidpointWave
from integrator_gpu import MidpointWaveGPU
from network import Network

# Acceptance test: three steps from t = 0 and three from t = 0.6 (the pulse is at the corner, updates are rejected), L2(Gamma) and H1(Gamma), with the original solver (SciPy) on
# the CPU, stored in data/check.npz, and with integrator_gpu.py on this machine. The parameters are not unique, so (p, v) and the defects are compared.
# usage: python check.py [--cpu]        python check.py store (original solver, writes data/check.npz)
FILE, STEPS, TAU, EPS = os.path.join(HERE, "data", "check.npz"), 3, 0.01, 1e-5


def scheme(kind, params, alpha, **options):
    sampler = SectorSampler(np.radians(270), 1.2, 7000, 3500, seed=0, graded=True)
    return kind(Network(0, 32, 4, "sin"), params, WaveSpeed(), sampler, EPS, 10, 10, alpha, 1.0, max_rejections=20, max_refresh=10, **options)


def points():
    rng = np.random.default_rng(5)
    r, phi = 1.2 * np.sqrt(rng.random(4000)), np.radians(270) * rng.random(4000)
    return jnp.array([r * np.cos(phi), r * np.sin(phi)])


if __name__ == "__main__":
    store, d = "store" in sys.argv, dict(np.load(FILE))
    print("devices:", jax.devices(), flush=True)
    if not store and "--cpu" not in sys.argv:
        assert jax.default_backend() == "gpu", "no GPU"
    network, x, good = Network(0, 32, 4, "sin"), points(), True
    for start in ("0", "06"):
        for alpha in (0, 1):
            s, name = scheme(MidpointWave if store else MidpointWaveGPU, d["start" + start], alpha), f"{start}_{alpha}"
            infos, seconds = [], []
            for _ in range(STEPS):
                begin = time.time()
                if store:
                    s.integrate(1, TAU, 1, verbose=False)
                    infos.append(s.history[-1])
                else:
                    infos.append(s.advance(TAU)[0])
                seconds.append(time.time() - begin)
            u = np.asarray(network.values(jnp.asarray(s.params), x)[0])
            table = np.array([[i[k] for k in ("defect", "check", "gn", "rejected")] for i in infos])
            if store:
                d["u" + name], d["info" + name], d["seconds" + name] = u, table, np.array(seconds)
                print(name, table.tolist(), seconds, flush=True)
                continue
            e, old = np.linalg.norm(u - d["u" + name]) / np.linalg.norm(d["u" + name]), d["info" + name]
            change = np.max(np.abs(table[:, :2] / old[:, :2] - 1))
            ok = e < 1e-3 and change < 0.05
            good &= ok
            print("t = %s, %s: difference of (p, v) %.1e, of the defects %.1e, iterations %s (original %s), rejected %s (%s), seconds per step %.2f after compiling (first %.1f; original on 10 cores of a laptop: %.1f) %s" % (
                {"0": "0.0", "06": "0.6"}[start], ("L2", "H1")[alpha], e, change, table[:, 2].astype(int), old[:, 2].astype(int), table[:, 3].astype(int), old[:, 3].astype(int),
                np.mean(seconds[1:]), seconds[0], np.mean(d["seconds" + name]), "ok" if ok else "TOO LARGE"), flush=True)
    if store:
        np.savez(FILE, **d)
    else:
        print("memory:", {k: v for k, v in (jax.devices()[0].memory_stats() or {}).items() if k in ("peak_bytes_in_use", "bytes_limit")})
        print("acceptance test passed" if good else "ACCEPTANCE TEST FAILED")
        sys.exit(0 if good else 1)
