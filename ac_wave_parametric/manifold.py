import fcntl
import hashlib
import json
import os
import pickle
import sys
import time

import jax
from jax import numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from experiment import CACHE
from pod import error, exact_solution, integrate, modes, norm
from snapshots import parameters, pulse

# Nonlinear parametrization with very few parameters: z = E^T q + N(q) in R^m are the coefficients of the first m = 300 POD modes (pod.py), q in R^n
# evolves, n = 5 ... 50; E (n x m) and the network N are trained on solutions for other pulses, which the POD model computes in 0.1 s each.
# Loss: |z - E^T E z - N(E z)|^2 + weight^2 |d/dt of the same|^2 with d_t z = A z, so that the tangent space contains d_t z.
# Time step: q_{n+1} = argmin |(z(q) - z_n) / tau - A (z(q) + z_n) / 2|^2 + eps^2 |q - q_n|^2 / tau^2 by Gauss-Newton: the defect of the midpoint
# rule in the energy norm of L2(Omega); p = 0 on Gamma holds for all modes.
NET = dict(n=16, m=300, width=256, depth=3, sims=1000, steps=20000, batch=2048, rate=2e-3, weight=0.03, seed=0)
TEST = [0.6, 0.0, 0.0]


def start_values(basis, mus, m):
    domain, a, b, _ = basis
    out = []
    for mu in mus:
        s, u = pulse(mu)(domain.x)
        p = u[:, 0].copy()
        s[domain.B], p[domain.B] = 0, 0
        out.append(a[:m] @ (domain.K @ s) + b[:m] @ (domain.mass * p))
    return np.array(out)


def trajectories(sims, m=300, steps=480, every=4, seed=100):
    # coefficients (sims, 121, m) for new random pulses (the test case and its neighbourhood are excluded, snapshots.py)
    file = os.path.join(CACHE, f"coefficients_corner_{sims}_{m}_{steps}_{every}_{seed}.npy")
    if not os.path.exists(file):
        basis = modes(48)
        A, q = basis[3][:m, :m], start_values(basis, parameters(sims, seed), m)
        tau, z, out = 1.2 / steps, q.T, [q]
        P = np.linalg.solve(np.eye(m) - tau / 2 * A, np.eye(m) + tau / 2 * A)
        for k in range(1, steps + 1):
            z = P @ z
            if k % every == 0:
                out.append(z.T)
        np.save(file, np.array(out).swapaxes(0, 1).astype(np.float32))
    return np.load(file)


def decode(p, q):
    h = q * p["scale"]
    for i, l in enumerate(p["layers"][:-1]):
        new = jnp.tanh(l["W"] @ h + l["b"])
        h = h + new if "skip" in p and i > 0 else new
    return p["E"].T @ q + p["layers"][-1]["W"] @ h + p["layers"][-1]["b"]


def train(config, log=print):
    c = {**NET, **config}
    file = os.path.join(CACHE, "manifold_" + hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10] + ".pkl")
    if os.path.exists(file):
        return pickle.load(open(file, "rb"))
    n, m, rng, tree = c["n"], c["m"], np.random.default_rng(c["seed"]), jax.tree_util.tree_map
    z = trajectories(c["sims"], m).reshape(-1, m)
    size = float(np.sqrt(np.mean(np.sum(z ** 2, axis=1))))
    z, A = z / size, jnp.array(modes(48)[3][:m, :m], dtype=jnp.float32)
    s = [n] + [c["width"]] * c["depth"] + [m]
    p = {"E": np.eye(n, m), "scale": 1 / np.maximum(z[:, :n].std(axis=0), 1e-3),
         "layers": [{"W": rng.standard_normal((b, a)) / np.sqrt(a), "b": 0.5 * rng.standard_normal(b)} for a, b in zip(s[:-1], s[1:])]}
    if c.get("skip"):  # hidden layers h -> h + tanh(W h + b); the entry only marks the kind of the network
        p["skip"] = np.zeros(1)
    p["layers"][-1]["W"] *= 0.1
    p["layers"][-1]["b"] *= 0
    p = tree(lambda a: jnp.array(a, dtype=jnp.float32), p)

    def loss(p, z):
        def one(z, dz):
            y, dy = jax.jvp(lambda z: decode(p, p["E"] @ z), (z,), (dz,))
            return jnp.sum((y - z) ** 2), jnp.sum((dy - dz) ** 2)
        a, b = jax.vmap(one)(z, z @ A.T)
        return jnp.mean(a) + c["weight"] ** 2 * jnp.mean(b), jnp.mean(a)

    def orthogonal(G):
        # approximation of U V^T for G = U S V^T by Newton-Schulz iterations (optimizer Muon, Jordan et al. 2024)
        X = G.T if G.shape[0] > G.shape[1] else G
        X = X / (jnp.linalg.norm(X) + 1e-12)
        for _ in range(6):
            X = 1.5 * X - 0.5 * (X @ X.T) @ X if c["muon"] == "cubic" else 3.4445 * X - 4.775 * (S := X @ X.T) @ X + 2.0315 * S @ (S @ X)
        return X.T if G.shape[0] > G.shape[1] else X

    @jax.jit
    def update(p, m, v, k, z):
        (_, l), g = jax.value_and_grad(loss, has_aux=True)(p, z)
        if c.get("clip"):  # limit for the Euclidean norm of the gradient; only for configurations with "clip"
            size = jnp.sqrt(sum(jnp.sum(q ** 2) for q in jax.tree_util.tree_leaves(g)))
            g = tree(lambda q: q * jnp.minimum(1.0, c["clip"] / size), g)
        rate = c["rate"] * jnp.minimum(k / 200, 0.5 * (1 + jnp.cos(jnp.pi * k / c["steps"])) + 1e-4)
        m = tree(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        v = tree(lambda v, g: 0.999 * v + 0.001 * g ** 2, v, g)
        if c.get("muon"):  # weight matrices: orthogonalized momentum, the step size "rate" is relative to the size of the matrix; the rest: Adam
            decay = rate / c["rate"]
            new = tree(lambda p, m, v: p - 1e-3 * decay * m / (1 - 0.9 ** k) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-9), p, m, v)
            for q, old, g_, m_ in zip(new["layers"], p["layers"], g["layers"], m["layers"]):
                D = orthogonal(0.1 * g_["W"] + 0.9 * m_["W"])
                q["W"] = old["W"] - rate * D * float(np.sqrt(max(D.shape) / min(D.shape)))
            return new, m, v, l
        return tree(lambda p, m, v: p - rate * m / (1 - 0.9 ** k) / (jnp.sqrt(v / (1 - 0.999 ** k)) + 1e-9), p, m, v), m, v, l
    a, b, start, mean = tree(jnp.zeros_like, p), tree(jnp.zeros_like, p), time.time(), 0.0
    for k in range(1, c["steps"] + 1):
        p, a, b, l = update(p, a, b, jnp.float32(k), z[rng.integers(0, len(z), c["batch"])])
        mean = mean + (l - mean) / min(k, 200)
        if k in (500, 2000) or k % 5000 == 0:
            log("  step %d, relative error of the training %.2e, %.0f s" % (k, float(mean) ** 0.5, time.time() - start), flush=True)
    out = {"config": c, "params": tree(np.asarray, p), "size": size, "train_error": float(mean) ** 0.5, "seconds": time.time() - start}
    pickle.dump(out, open(file, "wb"))
    return out


class Manifold:
    def __init__(self, trained):
        p = jax.tree_util.tree_map(lambda a: jnp.array(a, dtype=jnp.float64), trained["params"])
        self.n, self.m, size = trained["config"]["n"], trained["config"]["m"], trained["size"]
        self.z = jax.jit(lambda q: size * decode(p, q))
        self.J = jax.jit(jax.jacfwd(lambda q: size * decode(p, q)))
        self.encode = lambda z: np.asarray(p["E"]) @ z / size

    def least_squares(self, q, L, y, s=0.0, center=None, iterations=20, tol=1e-10):
        # argmin |L z(q) - y|^2 + s^2 |q - center|^2 (Gauss-Newton with Levenberg-Marquardt damping, L None: identity)
        apply = (lambda a: a) if L is None else (lambda a: L @ a)
        center = q if center is None else center
        cost = lambda q: (lambda r: r @ r + s ** 2 * np.sum((q - center) ** 2))(apply(np.asarray(self.z(q))) - y)
        F, mu, used = cost(q), 0.0, 0
        for _ in range(iterations):
            J, r, used = apply(np.asarray(self.J(q))), apply(np.asarray(self.z(q))) - y, used + 1
            G, g = J.T @ J, J.T @ r + s ** 2 * (q - center)
            for _ in range(15):
                new = q - np.linalg.solve(G + (s ** 2 + mu) * np.eye(self.n), g)
                F_new = cost(new)
                if F_new <= F:
                    break
                mu = max(5 * mu, 1e-8 * np.trace(G))
            else:
                break
            q, gain, F, mu = new, F - F_new, F_new, mu / 5
            if gain < 1e-4 * F + tol:
                break
        return q, np.sqrt(F), used


def simulate(manifold, A, z0, N, eps, T=1.2, iterations=5):
    m, tau = manifold.m, T / N
    L, R = np.eye(m) / tau - A / 2, np.eye(m) / tau + A / 2
    q, fit, _ = manifold.least_squares(manifold.encode(z0), None, z0)
    qs, used, defect = [q], [], []
    for _ in range(N):
        q, d, k = manifold.least_squares(q, L, R @ np.asarray(manifold.z(q)), eps / tau, iterations=iterations)
        qs.append(q), used.append(k), defect.append(d)
    return np.array(qs), fit, np.mean(used), np.median(defect)


def evaluate(trained, basis, mu, N, eps):
    # errors relative to |z|, against the POD model with m modes: same time step (without the time step part) and N = 3840 (total)
    M, m = Manifold(trained), trained["config"]["m"]
    A, z0, start = basis[3][:m, :m], start_values(basis, [mu], trained["config"]["m"])[0], time.time()
    qs, fit, used, defect = simulate(M, A, z0, N, eps)
    seconds = time.time() - start
    same, fine = integrate(A, z0, 1.2 / N, N)[N // 6::N // 6], integrate(A, z0, 1.2 / 3840, 3840)[640::640]
    z, size = np.array([np.asarray(M.z(q)) for q in qs[N // 6::N // 6]]), np.linalg.norm(z0)
    best = [np.linalg.norm(np.asarray(M.z(M.least_squares(M.encode(e), None, e)[0])) - e) for e in fine]
    rel = lambda a: (np.linalg.norm(a, axis=1) / size).tolist()
    return {"total": rel(z - fine), "network": rel(z - same), "best": (np.array(best) / size).tolist(), "fit": fit / size, "used": used, "defect": defect, "seconds": seconds}


if __name__ == "__main__":
    pc, FILE = (lambda v: " ".join("%.2f" % (100 * q) for q in v)), sys.argv[1]
    basis, others = modes(48), parameters(6, 1)
    for text in sys.argv[2:]:
        t = train(json.loads(text))
        for N, eps in ((240, 1e-6), (960, 1e-6)):
            r = {"config": json.loads(text), "N": N, "eps": eps, "train_error": t["train_error"], "test": evaluate(t, basis, TEST, N, eps)}
            if N == 240:
                r["others"] = [evaluate(t, basis, mu, N, eps) for mu in others]
            with open(FILE, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(json.dumps(r) + "\n")
            e = r["test"]
            print(text, "N %d training %.1e | total %s | without time step %s | best %s | %.1f s, %.1f iterations" % (N, t["train_error"], pc(e["total"]), pc(e["network"]), pc(e["best"]), e["seconds"], e["used"])
                  + (" | six other pulses, at T: %s" % pc([o["network"][-1] for o in r["others"]]) if "others" in r else ""), flush=True)
