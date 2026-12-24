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
from input_networks import frequencies
from snapshots import RANGE, parameters

# Pretrained network for the semilinear equation (CoLoRA, Berman and Peherstorfer 2024, arXiv 2402.14646): hidden layers
#     h -> tanh((W + A diag(q_l) B) h + b + D q_l),   input: Fourier features (i, j) / 3 and log-polar coordinates around the corner,
#     output (W + A diag(q_L) B) h + b + D q_L = (p, v).
# offline: all weights are trained on the solutions of pod_semilinear.py for 36 other pulses (the test case and its neighbourhood are excluded),
#          q = H(t, mu) with a small network H; loss |u - u_ref|^2 + weight^2 |d_t u - d_t u_ref|^2 (then d_t u is close to the tangent space).
# online:  q evolves (n = rank (depth + 1)), and with evolve = "output" also W, b of the output layer.
# p = 0 on Gamma is not built in: the network only knows it approximately, from the data.
# usage: python semilinear_pretrained.py '{"steps": 60000, ...}'
NET = dict(width=64, depth=4, rank=16, features=40, polar=True, hyper=64, steps=60000, batch=16, points=512, rate=2e-3, muon=0.02, weight=0.05, seed=0)
SIMS, FRAMES = 36, 61


def training_data(nodes=12000):
    # values (sims, frames, nodes, 3) on a random subset of the nodes (half ~ area, half ~ area / r^(3/2)), with weights
    file = os.path.join(CACHE, f"training_semilinear_{SIMS}_{nodes}.npz")
    if not os.path.exists(file):
        from semilinear import DEFAULTS, SemilinearReference
        d = SemilinearReference({**DEFAULTS, "m": 0, "compact": True}).domain
        y = np.load(os.path.join(CACHE, f"snapshots_semilinear_{SIMS}.npy"), mmap_mode="r")
        assert y.shape == (SIMS * FRAMES, 2, len(d.mass)), y.shape
        m, r = d.mass / d.mass.sum(), np.maximum(d.r, 2e-3)
        g = m / r ** 1.5
        prob = 0.5 * m + 0.5 * g / g.sum()
        i = np.random.default_rng(0).choice(len(m), nodes, p=prob)
        u = np.array([d.fields(s[0].astype(float), s[1].astype(float))[i] for s in y], dtype=np.float32).reshape(SIMS, FRAMES, nodes, 3)
        np.savez(file, x=d.x[:, i].T, w=m[i] / prob[i], u=u, mu=parameters(SIMS, 0))
    f = np.load(file)
    return f["x"], f["w"], f["u"], f["mu"]


def init(c):
    rng, w, r = np.random.default_rng(c["seed"]), c["width"], c["rank"]
    normal = lambda *s: rng.standard_normal(s)
    d_in, p = 2 * c["features"] + (3 if c["polar"] else 0), {"layers": []}
    for i in range(c["depth"] + 1):
        d_out = w if i < c["depth"] else 3
        p["layers"].append({"W": normal(d_out, d_in) / np.sqrt(d_in), "b": 0 * normal(d_out), "A": normal(d_out, r) / np.sqrt(r),
                            "B": normal(r, d_in) / np.sqrt(d_in), "D": normal(d_out, r) / np.sqrt(r)})
        d_in = w
    s = [5] + [c["hyper"]] * 3 + [r * (c["depth"] + 1)]
    p["hyper"] = [{"W": normal(b, a) / np.sqrt(a), "b": 0.5 * normal(b)} for a, b in zip(s[:-1], s[1:])]
    return p


def inputs(x, F, polar):
    # x (..., 2)
    y = x @ F.T
    h = [jnp.sin(y), jnp.cos(y)]
    if polar:
        r = jnp.sqrt(jnp.sum(x ** 2, axis=-1, keepdims=True) + 0.01 ** 2)
        h += [jnp.log(r), x / r]
    return jnp.concatenate(h, axis=-1)


def forward(layers, h, q):
    # h (M, inputs), the same q for all points
    q = q.reshape(len(layers), -1)
    for i, l in enumerate(layers):
        y = h @ (l["W"] + (l["A"] * q[i]) @ l["B"]).T + l["b"] + l["D"] @ q[i]
        h = jnp.tanh(y) if i < len(layers) - 1 else y
    return h


def forward_point(layers, h, q):
    # the same for one point h (inputs,): A (q * (B h)) without the matrix A diag(q) B, much cheaper for d / d q at every node
    q = q.reshape(len(layers), -1)
    for i, l in enumerate(layers):
        y = l["W"] @ h + l["A"] @ (q[i] * (l["B"] @ h)) + l["b"] + l["D"] @ q[i]
        h = jnp.tanh(y) if i < len(layers) - 1 else y
    return h


def hyper(layers, t, mu):
    s = (mu - jnp.array(RANGE.mean(1), dtype=mu.dtype)) / jnp.array(np.diff(RANGE)[:, 0] / 2, dtype=mu.dtype)
    h = jnp.concatenate([jnp.stack([t / 0.6 - 1, jnp.tanh((t - 0.6) / 0.2)]), s])
    for i, l in enumerate(layers):
        h = l["W"] @ h + l["b"]
        h = jnp.tanh(h) if i < len(layers) - 1 else h
    return h


def file_of(c):
    return os.path.join(CACHE, "semilinear_pretrained_" + hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10] + ".pkl")


def orthogonal(G):
    # approximation of U V^T for G = U S V^T by Newton-Schulz iterations (optimizer Muon), as manifold.py
    X = G.T if G.shape[0] > G.shape[1] else G
    X = X / (jnp.linalg.norm(X) + 1e-12)
    for _ in range(6):
        S = X @ X.T
        X = 3.4445 * X - 4.775 * S @ X + 2.0315 * S @ (S @ X)
    return X.T if G.shape[0] > G.shape[1] else X


def train(config, time_limit=None):
    c = {**NET, **config}
    if os.path.exists(file_of(c)):
        return pickle.load(open(file_of(c), "rb"))
    f4, tree = lambda t: jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float32), t), jax.tree_util.tree_map
    x, w, u, mu = training_data()
    F = f4(frequencies(c["features"], None, period=3.0))
    p, w, mu = f4(init(c)), np.asarray(w, dtype=np.float32), f4(mu)
    scale, dt = float(np.sqrt(np.mean(np.sum(u[:, 0] ** 2, axis=2) * w))), 1.2 / (FRAMES - 1)
    first = np.asarray(inputs(f4(x), F, c["polar"]))

    def loss(p, i, t, h, w, target, slope):
        def one(a, t, h, w, target, slope):
            f = lambda t: forward(p["layers"], h, hyper(p["hyper"], t, mu[a]))
            out, d = jax.jvp(f, (t,), (jnp.ones_like(t),)) if c["weight"] else (f(t), 0 * target)
            return jnp.mean(w * jnp.sum((out - target) ** 2, axis=1)), jnp.mean(w * jnp.sum((d - slope) ** 2, axis=1)) if c["weight"] else 0.0
        a, b = jax.vmap(one)(i, t, h, w, target, slope)
        return jnp.mean(a) + c["weight"] ** 2 * jnp.mean(b), jnp.stack([jnp.mean(a), jnp.mean(b)])

    @jax.jit
    def update(p, m, v, k, *batch):
        (_, l), g = jax.value_and_grad(loss, has_aux=True)(p, *batch)
        size = jnp.sqrt(sum(jnp.sum(q ** 2) for q in jax.tree_util.tree_leaves(g)))
        g = tree(lambda q: q * jnp.minimum(1.0, 1.0 / size), g)
        decay = jnp.minimum(k / 200, 0.5 * (1 + jnp.cos(jnp.pi * k / c["steps"])) + 1e-3)
        m = tree(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = tree(lambda v, g: 0.999 * v + 0.001 * g ** 2, v, g)
        new = tree(lambda p, m, v: p - c["rate"] * decay * m / (1 - 0.9 ** k) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-8), p, m, v)
        if c["muon"]:  # weight matrices: orthogonalized momentum
            for part, names in (("layers", "WAB"), ("hyper", "W")):
                for q, old, g_, m_ in zip(new[part], p[part], g[part], m[part]):
                    for n in names:
                        D = orthogonal(0.1 * g_[n] + 0.9 * m_[n])
                        q[n] = old[n] - c["muon"] * decay * D * float(np.sqrt(max(D.shape) / min(D.shape)))
        return new, m, v, l
    m, v, start, mean, rng = tree(jnp.zeros_like, p), tree(jnp.zeros_like, p), time.time(), np.zeros(2), np.random.default_rng(c["seed"])
    for k in range(1, c["steps"] + 1):
        i, j = rng.integers(0, SIMS, c["batch"]), rng.integers(1, FRAMES - 1, c["batch"])
        s = rng.integers(0, len(w), (c["batch"], c["points"]))
        if k % 8 == 0:  # the initial value is needed as well, without the time derivative
            j[:2] = 0
        at = lambda j: u[i[:, None], j[:, None], s] / scale
        target, slope = at(j), (at(j + 1) - at(np.maximum(j - 1, 0))) / (2 * dt)
        slope[j == 0] *= 2
        p, m, v, l = update(p, m, v, jnp.float32(k), i, jnp.array(j * dt, dtype=jnp.float32), first[s], w[s], target, slope)
        mean = mean + (np.asarray(l) - mean) / min(k, 200)
        if k in (100, 500, 1000) or k % 2500 == 0:
            print("  step %d relative error of the training: u %.2e, d_t u %.2e (absolute), %.0f s" % (k, mean[0] ** 0.5, mean[1] ** 0.5, time.time() - start), flush=True)
        if time_limit and time.time() - start > time_limit:
            return mean ** 0.5, k
    out = {"config": c, "params": tree(np.asarray, p), "F": np.asarray(F), "scale": scale, "train_error": (mean ** 0.5).tolist(), "seconds": time.time() - start}
    pickle.dump(out, open(file_of(c), "wb"))
    return out


class Pretrained:
    # interface of network.Network for the integrator
    def __init__(self, trained, evolve="output"):
        f8 = lambda t: jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float64), t)
        c, p, F, scale = trained["config"], f8(trained["params"]), f8(trained["F"]), trained["scale"]
        self.n_q, w = c["rank"] * (c["depth"] + 1), c["width"]
        self.n_params = self.n_q + (3 * w + 3 if evolve == "output" else 0)
        self.guess = lambda t, mu: np.concatenate([np.asarray(hyper(p["hyper"], jnp.array(t, dtype=jnp.float64), jnp.array(mu, dtype=jnp.float64))),
                                                   np.zeros(self.n_params - self.n_q)])

        def point(params, x):
            layers = p["layers"]
            if evolve == "output":  # changes of the output layer
                d, last = params[self.n_q:], layers[-1]
                layers = layers[:-1] + [{**last, "W": last["W"] + d[:3 * w].reshape(3, w), "b": last["b"] + d[3 * w:]}]
            return scale * forward_point(layers, inputs(x, F, c["polar"]), params[:self.n_q])

        def pair(q, x):
            return point(q, x), jax.jacfwd(lambda s: point(q, s))(x).T

        def functional(q, x, a, b):
            u, g = pair(q, x)
            return a @ u + jnp.sum(b * g)
        self._values = lambda q, z: jax.vmap(lambda x: pair(q, x), in_axes=1)(z[:2])
        self._rows = lambda q, z, alpha, beta: jax.vmap(jax.grad(functional), in_axes=(None, 1, 0, 0))(q, z[:2], alpha, beta)
        self.values, self.rows = jax.jit(self._values), jax.jit(self._rows)

    def fit(self, u0, speed, sampler, seed=0, psi0=None, iterations=70, **options):
        # Levenberg-Marquardt for the initial value, start: the network H at t = 0 for the test case, which is not in the training data
        from pretrained_corner import fit
        return fit(self, self.guess(0.0, [0.6, 0.0, 0.0]), lambda z: np.asarray(u0(jnp.array(z))), sampler, steps=iterations)


def load(evolve="output", **config):
    if not os.path.exists(file_of({**NET, **config})):
        raise RuntimeError("this network has not been trained yet")
    return Pretrained(train(config), evolve)


class Enriched:
    # pretrained network (q evolves) + free network N of semilinear_networks.py (all its weights evolve), n = n_q + n_N:
    #     u(x; q, theta) = u_pre(x; q) + N(x; theta) - N(x; theta_0),   the tangent space is the sum of those of both parts
    # start: "fit": theta_0 = the usual initial weights of N (they represent u_0, A u_0 and A^2 u_0), so at t = 0 the tangent space contains that of N
    #        alone; "zero": random hidden layers, output weights 0. Then q and theta are fitted together to the initial value
    def __init__(self, width, depth, seed=0, start="fit", steps=60000, **net):
        from semilinear_networks import Flexible
        self.pre, self.net, n = load("q", steps=steps), Flexible(width, depth, **net), None
        if start == "fit":
            from semilinear import DEFAULTS as PROBLEM, initial_pulse
            from semilinear_corner import DEFAULTS, build
            theta = build({**DEFAULTS, "kind": "flexible", "width": width, "depth": depth, "net": net, "seed": seed},
                          *initial_pulse({**PROBLEM, "m": 0, "compact": True, "sigma": 0.1}))[1]
        else:
            theta = self.net.init(seed)
            theta[self.net.offsets[-3]:] = 0
        n, self.n_params = self.pre.n_params, self.pre.n_params + self.net.n_params
        self.theta, fixed = np.array(theta), jnp.array(theta)

        def values(params, z):
            (u, g), (a, b), (c, d) = self.pre._values(params[:n], z), self.net._values(params[n:], z), self.net._values(fixed, z)
            return u + a - c, g + b - d
        self._values = values
        self._rows = lambda params, z, al, be: jnp.concatenate([self.pre._rows(params[:n], z, al, be), self.net._rows(params[n:], z, al, be)], axis=1)
        self.values, self.rows = jax.jit(self._values), jax.jit(self._rows)

    def fit(self, u0, speed, sampler, seed=0, psi0=None, iterations=70, **options):
        from pretrained_corner import fit
        target = lambda z: np.asarray(u0(jnp.array(z)))
        q, _ = self.pre.fit(u0, speed, sampler, seed, psi0, iterations)
        return fit(self, np.concatenate([q, self.theta]), target, sampler.resized(4, seed=2), steps=30)  # more nodes: u_0 - u_pre is rough


if __name__ == "__main__":
    c = json.loads(sys.argv[1])
    t = train(c)
    print(json.dumps(c), "training error u %.2e, d_t u %.2e, %.0f s" % (*t["train_error"], t["seconds"]), flush=True)
