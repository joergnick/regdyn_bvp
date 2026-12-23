import fcntl
import json
import sys
import time

from manifold import *
from corner_network import DEFAULTS, reference
from eigenbasis import eigenbasis

# A small network with one hidden layer that gets the fields of a pretrained, frozen manifold (manifold.py) as additional inputs:
#     (psi, p)(x) = V tanh(W y(x) + b) + c,   y(x) = (x_1, x_2, psi_M(q; x) / s_1, p_M(q; x) / s_2),   v = -grad psi,
# (both outputs scaled with s_1, s_2). q (n numbers) and W, b, V, c (7 width + 2 numbers) evolve; the weights of the manifold do not. The potentials are used as inputs, since
# single derivatives of v_M are not square integrable at the corner. psi_M = p_M = 0 on Gamma, but the network can violate p = 0: midpoint rule of the
# paper with the defect in Omega and the boundary defect in L2(Gamma) (alpha = 0) or H1(Gamma) (alpha = 1). Quadrature: `nodes` of the
# nodes of the spectral elements in Omega, drawn anew in every step (density: half uniform, half proportional to r^(-3/2), weights 1 / density), and all of their nodes on Gamma. Start: the network is fitted to the identity (psi_M, p_M) -> (psi, p) on Omega x [-1.2, 1.2]^2.
# usage: python shallow.py check | run results.jsonl '{"width": 16, "alpha": 1}' ...
MUON = {"width": 384, "steps": 20000, "batch": 1024, "sims": 3000, "muon": "quintic", "rate": 0.02}
OPTIONS = dict(n=8, width=16, alpha=1, N=240, eps=1e-4, seed=0, iterations=5, frozen="", nodes=4000, first="")  # frozen: "network" (only q evolves) or "q" (only the network); first "q": every step is
# solved for q alone first, and all parameters continue from there


class Shallow:
    def __init__(self, c):
        self.c, basis = c, modes(48)
        trained = train({"n": c["n"], **MUON})
        self.M, self.width = Manifold(trained), c["width"]
        self.domain, a, b, _ = basis
        d, m = self.domain, self.M.m
        a, b = a[:m], b[:m]
        cos, sin = np.cos(d.phi), np.sin(d.phi)

        # the modes are projected onto the first 480 Dirichlet eigenfunctions f_k of the Laplacian: Laplace f_k = -lambda_k f_k is exact, while
        # M^{-1} K applied to the modes only gives noise at the corner (single precision snapshots, tiny elements)
        _, lam, E = eigenbasis(480)

        def tables(f):  # f, d_1 f, d_2 f, Laplace f at all nodes (m, nodes)
            k = (f * d.mass) @ E.T
            f, lap = k @ E, -(k * lam) @ E
            fr, fp = (d.d_r @ f.T).T, (d.d_phi @ f.T).T
            return np.stack([f, cos * fr - sin * fp, sin * fr + cos * fp, lap])
        T = np.stack([tables(a), tables(b)])  # (2, 4, m, nodes)
        self.T, self.m = jnp.array(T.transpose(3, 0, 1, 2).reshape(-1, m)), m
        self.z0 = start_values(basis, [TEST], m)[0]
        self.q0 = self.M.least_squares(self.M.encode(self.z0), None, self.z0)[0]
        F = np.asarray(self.fields(self.q0))
        self.s = jnp.array([np.abs(F[:, 0, 0]).max(), np.abs(F[:, 1, 0]).max()])
        self.x = jnp.array(d.x.T)
        self.I, self.root = jnp.array(d.I), jnp.sqrt(jnp.array(d.mass[d.I]))
        # Gamma: nodes, arc length weights and tangents of the two walls and the arc
        r, h = d.r.reshape(d.shape), d.Q.T @ d.w
        X, S, w = d.x, d.sides, d.R * np.asarray(d.Wf).ravel()
        self.B = np.concatenate([S[0], S[1], d.arc])
        self.wb = jnp.sqrt(jnp.array(np.concatenate([h, h, w])))
        o = d.omega
        self.tangent = jnp.array(np.concatenate([np.tile([1.0, 0.0], (len(h), 1)), np.tile([np.cos(o), np.sin(o)], (len(h), 1)), np.stack([-np.sin(d.phi[d.arc]), np.cos(d.phi[d.arc])], 1)]))
        self.xb, self.n_theta = jnp.array(X[:, self.B].T), 7 * self.width + 2
        self._compile()

    def fields(self, q):  # (nodes, 2, 4)
        return (self.T @ self.M.z(q)).reshape(-1, 2, 4)

    def unpack(self, t):
        w = self.width
        return t[:4 * w].reshape(w, 4), t[4 * w:5 * w], t[5 * w:7 * w].reshape(2, w), t[7 * w:]

    def network(self, t, x, F):
        # values (.., 2), gradients (.., 2, 2) and Laplace of (psi, p); F (.., 2, 4) scaled fields of the manifold
        W, b, V, c = self.unpack(t)
        G = F / self.s[:, None]
        h = jnp.tanh(jnp.concatenate([x, G[..., 0]], -1) @ W.T + b)
        h1 = 1 - h ** 2
        D = [(W[:, i] + G[..., 1 + i] @ W[:, 2:].T) for i in (0, 1)]  # d_i of the argument
        L = -2 * h * h1 * (D[0] ** 2 + D[1] ** 2) + h1 * (G[..., 3] @ W[:, 2:].T)
        return (h @ V.T + c) * self.s, jnp.stack([(h1 * d) @ V.T * self.s for d in D], -1), L @ V.T * self.s

    def _compile(self):
        alpha, zero = self.c["alpha"], jnp.zeros((len(self.B), 2, 4))

        d = self.domain
        near = d.mass[d.I] * d.r[d.I] ** -1.5
        self.prob = 0.5 * d.mass[d.I] / d.mass[d.I].sum() + 0.5 * near / near.sum()
        self.rng = np.random.default_rng(self.c["seed"])

        def part(t, F, i, r):  # the quantities that enter the defect: in Omega p, v, div v, grad p; on Gamma p (and its tangential derivative)
            u, g, lap = self.network(t, self.x[self.I][i], F)
            ub, gb, _ = self.network(t, self.xb, zero)
            on = [self.wb * ub[:, 1]] + ([self.wb * jnp.sum(gb[:, 1] * self.tangent, 1)] if alpha else [])
            return jnp.concatenate([r * u[:, 1], -r * g[:, 0, 0], -r * g[:, 0, 1]] + on), jnp.concatenate([-r * lap[:, 0], r * g[:, 1, 0], r * g[:, 1, 1]] + [0 * o for o in on])
        self.TI = np.asarray(self.T).reshape(len(self.x), 8, self.m)[d.I]

        def parts(y, T, i, r):
            return part(y[:self.n_theta], (T @ self.M.z(y[self.n_theta:])).reshape(-1, 2, 4), i, r)

        def jacobian(y, T, i, r):
            t, q = y[:self.n_theta], y[self.n_theta:]
            F, dF = (T @ self.M.z(q)).reshape(-1, 2, 4), (T @ self.M.J(q)).reshape(-1, 2, 4, self.M.n)
            A = jax.jacfwd(lambda t: part(t, F, i, r))(t)
            B = jax.vmap(lambda d: jax.jvp(lambda F: part(t, F, i, r), (F,), (d,))[1], in_axes=3, out_axes=1)(dF)
            return [jnp.concatenate([a, b], 1) for a, b in zip(A, B)]
        parts, jacobian = jax.jit(parts), jax.jit(jacobian)
        self.parts, self.jacobian = lambda y: parts(y, *self.points), lambda y: jacobian(y, *self.points)
        self.sample()

    def sample(self):
        n = min(self.c["nodes"], len(self.prob))
        if n == len(self.prob):  # all nodes
            i, r = np.arange(n), np.asarray(self.root)
        else:  # systematic sampling in random order: independent of the element structure, each node at most ceil(n prob) times
            order = self.rng.permutation(len(self.prob))
            i = order[np.searchsorted(np.cumsum(self.prob[order]), (np.arange(n) + self.rng.random()) / n * (1 - 1e-12))]
            r = np.asarray(self.root)[i] / np.sqrt(n * self.prob[i])
        self.points = jnp.array(self.TI[i].reshape(-1, self.m)), jnp.array(i), jnp.array(r)

    def start(self):
        # network = identity on Omega x box: neurons 1, 2 nearly linear, the others random with output weights 0, then Gauss-Newton
        rng, w = np.random.default_rng(self.c["seed"]), self.width
        W, b, V = rng.standard_normal((w, 4)), rng.standard_normal(w), np.zeros((2, w))
        W[:2], b[:2] = 0.2 * np.eye(4)[2:], 0
        V[0, 0] = V[1, 1] = 5.0
        t, M = np.concatenate([W.ravel(), b, V.ravel(), np.zeros(2)]), 6000
        r, phi = self.domain.R * np.sqrt(rng.random(M)), self.domain.omega * rng.random(M)
        y = np.concatenate([np.stack([r * np.cos(phi), r * np.sin(phi)], 1), rng.uniform(-1.2, 1.2, (M, 2))], 1)

        @jax.jit
        def f(t):
            W, b, V, c = self.unpack(t)
            return ((jnp.tanh(y @ W.T + b) @ V.T + c - y[:, 2:]) / np.sqrt(M)).ravel()
        J, mu, r = jax.jit(jax.jacfwd(f)), 1e-4, np.asarray(f(t))
        for _ in range(200):
            A = np.asarray(J(t))
            new = t - np.linalg.solve(A.T @ A + mu * 1e-3 * np.eye(len(t)), A.T @ r + 1e-12 * t)
            rn = np.asarray(f(new))
            if rn @ rn < r @ r:
                t, r, mu = new, rn, mu / 3
            else:
                mu *= 4
        return np.concatenate([t, self.q0]), float(np.sqrt(r @ r))

    def step(self, y0, tau, eps, active):
        # argmin |(a(y) - a(y0)) / tau + (b(y) + b(y0)) / 2|^2 + eps^2 |y - y0|^2 / tau^2, Gauss-Newton with Levenberg-Marquardt damping
        self.sample()
        a0, b0 = self.parts(y0)
        const, s = np.asarray(-a0 / tau + b0 / 2), (eps / tau) ** 2
        res = lambda y: (lambda p: np.asarray(p[0] / tau + p[1] / 2) + const)(self.parts(y))
        y, r, used, rejected = y0, res(y0), 0, 0
        F, stages = r @ r, [(active, "mu")]
        if self.c["first"] == "q":
            stages = [(np.arange(self.n_theta, len(y0)), "mu_q")] + stages
        for active, name in stages:
            mu = getattr(self, name, 0.0)
            for _ in range(self.c["iterations"]):
                Ja, Jb = self.jacobian(y)
                J = np.asarray(Ja / tau + Jb / 2)[:, active]
                G, g, used = J.T @ J, J.T @ r + s * (y - y0)[active], used + 1
                for _ in range(15):
                    new = y.copy()
                    new[active] -= np.linalg.solve(G + (s + mu) * np.eye(len(G)), g)
                    rn = res(new)
                    Fn = rn @ rn + s * np.sum((new - y0) ** 2)
                    if Fn <= F:
                        break
                    mu, rejected = max(10 * mu, s), rejected + 1
                else:
                    break
                gain, y, r, F, mu = F - Fn, new, rn, Fn, mu / 10 if mu > s else 0.0
                if gain < 1e-3 * F:
                    break
            setattr(self, name, mu)
        return y, float(np.linalg.norm(r)), used, rejected

    def solution(self, y):  # (nodes, 3): p, v
        u, g, _ = self.network(jnp.array(y[:self.n_theta]), self.x, self.fields(y[self.n_theta:]))
        return np.asarray(jnp.stack([u[:, 1], -g[:, 0, 0], -g[:, 0, 1]], 1))


def simulate(config, results):
    c = {**OPTIONS, **config}
    s, begin, T = Shallow(c), time.time(), 1.2
    y, identity = s.start()
    s.mu, n, N = 0.0, len(y), c["N"]
    active = np.arange(s.n_theta, n) if c["frozen"] == "network" else np.arange(s.n_theta) if c["frozen"] == "q" else np.arange(n)
    print("  %d parameters evolve, identity up to %.1e, %.0f s" % (len(active), identity, time.time() - begin), flush=True)
    ys, info, begin = [y], [], time.time()
    for k in range(N):
        y, *i = s.step(y, T / N, c["eps"], active)
        ys.append(y), info.append(i)
        if (k + 1) % (N // 6) == 0:
            print("  step %d, %.0f s, defect %.2e, iterations %.1f, rejected %.1f" % (k + 1, time.time() - begin, *np.mean(info[-(N // 6):], 0)), flush=True)
    seconds, m = time.time() - begin, s.domain.mass
    exact, midpoint = reference(DEFAULTS, (3840, N))[1]
    size, u, near = lambda e: float(np.sqrt(np.sum(e ** 2, 1) @ m)), [s.solution(q) for q in ys[N // 6::N // 6]], (np.hypot(*s.domain.x) < 0.1)[:, None]
    top = size(exact[0])
    out = {"config": config, "n_params": len(active), "identity": identity, "seconds": seconds, "fit": size(s.solution(ys[0]) - s.domain.fields(*start_fields(s))) / top,
           "error": [size(a - b) / top for a, b in zip(u, exact)], "network": [size(a - b) / top for a, b in zip(u, midpoint)], "p": [size((a - b)[:, :1]) / top for a, b in zip(u, midpoint)],
           "v_corner": [size(((a - b) * near)[:, 1:]) / top for a, b in zip(u, midpoint)], "info": np.array(info).tolist(), "params": np.array(ys[::N // 6]).tolist()}
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    print("RESULT", json.dumps(config), "%d parameters, %.0f s, start %.2f %% | without time step %s | total %s | p %s | v at the corner %s" % (
        len(active), seconds, 100 * out["fit"], pc(out["network"]), pc(out["error"]), pc(out["p"]), pc(out["v_corner"])), flush=True)


def start_fields(s):
    psi, u = pulse(TEST)(s.domain.x)
    p = u[:, 0].copy()
    psi[s.domain.B], p[s.domain.B] = 0, 0
    return psi, p


def check():
    s = Shallow({**OPTIONS, "alpha": 1})
    y, identity = s.start()
    y = y + 0.05 * np.random.default_rng(0).standard_normal(len(y))
    A, B = s.jacobian(y)
    d, h = np.random.default_rng(1).standard_normal(len(y)), 1e-5
    for J, up, down in zip((A, B), s.parts(y + h * d), s.parts(y - h * d)):
        print("Jacobian against differences %.1e" % float(jnp.linalg.norm(J @ d - (up - down) / (2 * h)) / jnp.linalg.norm(J @ d)))
    # J^T J from sampled nodes against all nodes
    G = {}
    for n in (4000, 16000, 10 ** 9):
        s.c["nodes"] = n
        s.sample()
        J = np.asarray(s.jacobian(y)[0] / 0.01 + s.jacobian(y)[1] / 2)
        G[n] = J.T @ J
    e = np.diag(G[10 ** 9]).copy()
    e = np.where(e > 0, 1 / np.sqrt(np.maximum(e, 1e-300)), 0)  # the constant in psi has no influence
    print("sampled J^T J against all nodes:", {n: "%.1e" % np.abs(e[:, None] * (G[n] - G[10 ** 9]) * e).max() for n in (4000, 16000)})
    s.c["nodes"] = 4000
    s.sample()
    for name, f in (("jacobian", s.jacobian), ("residual", s.parts), ("sample", lambda y: s.sample())):
        f(y)
        t = time.time()
        for _ in range(3):
            jax.block_until_ready(f(y))
        print("%s %.3f s" % (name, (time.time() - t) / 3))
    # gradient of the outputs by the spectral elements, away from the corner
    u, g, lap = (np.asarray(q) for q in s.network(jnp.array(y[:s.n_theta]), s.x, s.fields(y[s.n_theta:])))
    dom, far = s.domain, np.hypot(*s.domain.x) > 0.2
    for o in (0, 1):
        v = -dom.fields(u[:, o], u[:, 1])[:, 1:]
        l = -(dom.K @ u[:, o]) / np.where(dom.mass > 0, dom.mass, 1)
        inside = far & np.isin(np.arange(len(far)), dom.I)
        print("output %d: gradient %.1e, Laplacian %.1e" % (o, np.abs(v - g[:, o])[far].max() / np.abs(g[:, o]).max(), np.linalg.norm((l - lap[:, o])[inside]) / np.linalg.norm(lap[inside, o])))
    print("length of Gamma: %.1e" % abs(float(jnp.sum(s.wb ** 2)) / (dom.R * (2 + dom.omega)) - 1))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        for text in sys.argv[3:]:
            try:
                simulate(json.loads(text), sys.argv[2])
            except Exception as e:
                print("FAILED", text, repr(e), flush=True)
        print("finished", flush=True)
