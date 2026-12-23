import hashlib
import json
import os
import pickle
import sys
import time

import jax
from jax import numpy as jnp
import numpy as np

from experiment import CACHE
from snapshots import RANGE, data

# Networks that are trained offline on solutions for other pulses (snapshots.py); in the time integration only n parameters q evolve.
#   "colora": hidden layers h -> tanh(W h + b + A (q_l * (B h)) + D q_l), one block q_l of r parameters per layer (Berman, Peherstorfer 2024),
#             first layer: h = (sin, cos)(2 pi F x) with F ~ N(0, sigma_b^2) random and frozen; the output layer is modulated as well
#   "linear": (p, v) = sum_i q_i g_i(x), g the outputs of a network with the same hidden layers (DeepONet: g is the trunk)
# offline: q = H(t, mu) with a small network H, and |u(q) - solution|^2 is minimized over all weights (Adam, single precision).

DEFAULTS_NET = dict(kind="colora", width=80, depth=4, rank=20, features=48, sigma_b=1.0, hyper=64, steps=20000, batch=16, points=768,
                    rate=3e-3, sims=48, seed=0)


def n_online(c):
    return c["rank"] * (c["depth"] + 1) if c["kind"] == "colora" else c["rank"]


def init(c):
    rng, w, r = np.random.default_rng(c["seed"]), c["width"], c["rank"]
    normal = lambda *s: rng.standard_normal(s)
    d_in, p = 2 * c["features"], {"layers": []}
    F = 2 * np.pi * c["sigma_b"] * normal(c["features"], 2)
    F[:4] /= 4  # some low frequencies
    for i in range(c["depth"] + 1):
        d_out = w if i < c["depth"] else (3 if c["kind"] == "colora" else 3 * r)
        layer = {"W": normal(d_out, d_in) / np.sqrt(d_in), "b": 0 * normal(d_out)}
        if c["kind"] == "colora":
            layer.update(A=normal(d_out, r) / np.sqrt(r), B=normal(r, d_in) / np.sqrt(d_in), D=normal(d_out, r) / np.sqrt(r))
        p["layers"].append(layer)
        d_in = w
    n, s = n_online(c), [5] + [c["hyper"]] * 3 + [n_online(c)]
    p["hyper"] = [{"W": normal(b, a) / np.sqrt(a), "b": 0.5 * normal(b)} for a, b in zip(s[:-1], s[1:])]
    return p, F


def forward(p, F, q, x, kind):
    # one point x (2,) -> (p, v)
    y = F @ x
    h, last = jnp.concatenate([jnp.sin(y), jnp.cos(y)]), len(p["layers"]) - 1
    if kind == "colora":
        q = q.reshape(last + 1, -1)
    for i, l in enumerate(p["layers"]):
        y = l["W"] @ h + l["b"]
        if kind == "colora":
            y = y + l["A"] @ (q[i] * (l["B"] @ h)) + l["D"] @ q[i]
        h = jnp.tanh(y) if i < last else y
    return h if kind == "colora" else h.reshape(3, -1) @ q


def forward_batch(p, h, q, kind):
    # the same for many points with the same q; h (M, 2 features) = (sin, cos)(F x)
    last = len(p["layers"]) - 1
    if kind == "colora":
        q = q.reshape(last + 1, -1)
    for i, l in enumerate(p["layers"]):
        y = h @ (l["W"] + (l["A"] * q[i]) @ l["B"]).T + l["b"] + l["D"] @ q[i] if kind == "colora" else h @ l["W"].T + l["b"]
        h = jnp.tanh(y) if i < last else y
    return h if kind == "colora" else h.reshape(len(h), 3, -1) @ q


def hyper(p, t, mu):
    # t in [0, 1.2]; also sin, cos of t would only help for periodic solutions
    s = (mu - jnp.array(RANGE.mean(1))) / jnp.array(np.diff(RANGE)[:, 0] / 2)
    h = jnp.concatenate([jnp.array([t / 0.6 - 1, jnp.tanh((t - 0.6) / 0.2)]), s])
    for i, l in enumerate(p["hyper"]):
        h = l["W"] @ h + l["b"]
        h = jnp.tanh(h) if i < len(p["hyper"]) - 1 else h
    return h


def name(c):
    return os.path.join(CACHE, "pretrained_" + hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10] + ".pkl")


def fields_of(domain, y):
    # (nodes, 3) values p, v
    return domain.fields(y[0].astype(float), y[1].astype(float))


def training_data(sims, n_nodes=12000):
    # a random subset of the nodes, half of it chosen with probability ~ area, half ~ area / r^(3/2) (corner), with weights
    file = os.path.join(CACHE, f"training_corner_{sims}_{n_nodes}.npz")
    if not os.path.exists(file):
        domain, mu, y = data(sims, 0)
        m, r = domain.mass / domain.mass.sum(), np.maximum(domain.r, 2e-3)
        g = m / r ** 1.5
        prob = 0.5 * m + 0.5 * g / g.sum()
        i = np.random.default_rng(0).choice(len(m), n_nodes, p=prob)
        u = np.array([[fields_of(domain, s)[i] for s in sim] for sim in y], dtype=np.float32)
        np.savez(file, x=domain.x[:, i], w=(m[i] / prob[i]), u=u, mu=mu)
    f = np.load(file)
    return f["x"].T, f["w"], f["u"], f["mu"]


def train(c, log=print):
    c = {**DEFAULTS_NET, **c}
    if os.path.exists(name(c)):
        return pickle.load(open(name(c), "rb"))
    f4 = lambda t: jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float32), t)
    x, w, u, mu = training_data(c["sims"])
    p, F = init(c)
    p, F, x, mu = f4(p), f4(F), f4(x), f4(mu)
    w = np.asarray(w, dtype=np.float32)
    scale, frames = float(np.sqrt(np.mean(np.sum(u[:, 0] ** 2, axis=2) * np.asarray(w)))), u.shape[1]
    times = jnp.linspace(0, 1.2, frames, dtype=jnp.float32)

    y = x @ F.T
    waves = np.asarray(jnp.concatenate([jnp.sin(y), jnp.cos(y)], axis=1))

    def loss(p, i, j, h, w, target):
        def one(a, b, h, w, target):
            out = forward_batch(p, h, hyper(p, times[b], mu[a]), c["kind"])
            return jnp.mean(w * jnp.sum((out - target) ** 2, axis=1))
        return jnp.mean(jax.vmap(one)(i, j, h, w, target))
    rng, tree = np.random.default_rng(c["seed"]), jax.tree_util.tree_map

    @jax.jit
    def update(p, m, v, k, *batch):
        l, g = jax.value_and_grad(loss)(p, *batch)
        rate = c["rate"] * jnp.minimum(k / 200, 0.5 * (1 + jnp.cos(jnp.pi * k / c["steps"])) + 1e-3)
        m = tree(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = tree(lambda v, g: 0.999 * v + 0.001 * g ** 2, v, g)
        p = tree(lambda p, m, v: p - rate * m / (1 - 0.9 ** k) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-8), p, m, v)
        return p, m, v, l
    m, v, start, mean = tree(jnp.zeros_like, p), tree(jnp.zeros_like, p), time.time(), 0.0
    for k in range(1, c["steps"] + 1):
        i, j = rng.integers(0, c["sims"], c["batch"]), rng.integers(0, frames, c["batch"])
        s = rng.integers(0, len(w), (c["batch"], c["points"]))
        target = u[i[:, None], j[:, None], s] / scale
        p, m, v, l = update(p, m, v, jnp.float32(k), i, j, waves[s], w[s], target)
        mean = mean + (l - mean) / min(k, 200)
        if k in (100, 1000) or k % 2500 == 0:
            log("  step %d relative error of the training %.2e, %.0f s" % (k, float(mean) ** 0.5, time.time() - start), flush=True)
    out = {"config": c, "params": tree(np.asarray, p), "F": np.asarray(F), "scale": scale, "train_error": float(mean) ** 0.5, "seconds": time.time() - start}
    pickle.dump(out, open(name(c), "wb"))
    return out


class Pretrained:
    # interface of network.Network for integrator.MidpointWave; the parameters are the n modulations q
    def __init__(self, trained):
        f8 = lambda t: jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float64), t)
        c, p, F, scale = trained["config"], f8(trained["params"]), f8(trained["F"]), trained["scale"]
        self.n_params, self.start = n_online(c), lambda t, mu: np.asarray(hyper(p, t, jnp.array(mu)))
        point = lambda q, x: scale * forward(p, F, q, x, c["kind"])

        def with_gradient(q, x):
            g = [jax.jvp(lambda s: point(q, s), (x,), (e,)) for e in jnp.eye(2)]
            return g[0][0], jnp.stack([g[0][1], g[1][1]])

        def row(q, x, a, b):
            def f(q):
                u, g = with_gradient(q, x)
                return jnp.sum(a * u) + jnp.sum(b * g)
            return jax.grad(f)(q)
        self._values = lambda q, z: jax.vmap(lambda x: with_gradient(q, x))(z.T)
        self._rows = lambda q, z, alpha, beta: jax.vmap(lambda x, a, b: row(q, x, a, b))(z.T, alpha, beta)
        self.values, self.rows = jax.jit(self._values), jax.jit(self._rows)


if __name__ == "__main__":
    c = json.loads(sys.argv[1])
    t = train(c)
    print(json.dumps(c), "n", n_online(t["config"]), "error of the training %.2e, %.0f s" % (t["train_error"], t["seconds"]), flush=True)
