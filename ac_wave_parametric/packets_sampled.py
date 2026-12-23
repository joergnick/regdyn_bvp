import fcntl
import json
import sys
import time

from scipy.special import ndtr

from packets_fit import *
from corner_network import SectorSampler, reference as corner_reference, DEFAULTS as CORNER
from experiment import memory_guard
from geometry import WaveSpeed
from integrator import MidpointWave

# The narrow packets of packets_fit.py with sampled nodes instead of closed form integrals: problem, integrator and reference of corner_network.py (sector of
# radius 1.2 with the arc), new nodes in every time step. Half of the nodes are those of SectorSampler (uniform and concentrated at the corner), the other
# half is drawn from the packets at the beginning of the step: x ~ (1 / K) sum_k N(b_k, (STRETCH w_k)^2) restricted to Omega, and correspondingly on the two walls;
# all weights are 1 / (n density of the mixture). All nodes lie in Omega or on Gamma.
# usage: python packets_sampled.py check | run results.jsonl '{"w": 0.04, "h": 0.08, "N": 120, "eps": 1e-4, "alpha": 1}' ...
STRETCH, FLOOR = 1.3, 1e-3
SOLVER = dict(N=120, eps=1e-4, alpha=1, nodes=4.0, jacobians=5, gauss_steps=5, seed=0)


class PacketSampler:
    kind = "qmc"

    def __init__(self, n_interior, n_boundary, seed, state):
        self.n_keep, self.state, self.R = (n_interior, n_boundary), state, CORNER["R"]
        self.base = SectorSampler(np.radians(270), self.R, n_interior - n_interior // 2, n_boundary - n_boundary // 2, seed=seed, graded=True)
        self.rng = np.random.default_rng(1000 + seed)

    def resized(self, factor, seed=0):
        return PacketSampler(*[int(np.ceil(factor * n)) for n in self.n_keep], seed, self.state)

    def packets(self):
        q = np.asarray(self.state["params"]).reshape(-1, 22)
        return q[:, :2], np.maximum(STRETCH * np.exp(-q[:, 2:4]), FLOOR)

    def base_density(self, x):  # density of the nodes of SectorSampler(graded) in Omega
        r, omega = np.maximum(np.hypot(*x), 1e-12), np.radians(270)
        return 0.5 / (omega * self.R ** 2 / 2) + 0.5 / (2 * np.sqrt(self.R * r) * omega * r)

    def fractions(self, b, s):
        # integral over Omega of the density N(b_k, diag(s_k^2)) for every packet: Gauss points in x_1 (split at 0, where the range of x_2 changes)
        g, w = np.polynomial.legendre.leggauss(48)
        out = np.zeros(len(b))
        for left in (True, False):
            lo, hi = np.maximum(b[:, 0] - 8 * s[:, 0], -self.R if left else 0.0), np.minimum(b[:, 0] + 8 * s[:, 0], 0.0 if left else self.R)
            half = np.maximum(hi - lo, 0) / 2
            x = (lo + hi)[:, None] / 2 + half[:, None] * g
            y = np.sqrt(np.maximum(self.R ** 2 - x ** 2, 0))
            P = ndtr((y - b[:, 1:]) / s[:, 1:]) - ndtr(((-y if left else 0 * y) - b[:, 1:]) / s[:, 1:])
            out += half * ((np.exp(-0.5 * ((x - b[:, :1]) / s[:, :1]) ** 2) / (np.sqrt(2 * np.pi) * s[:, :1]) * P) @ w)
        return out

    def interior(self):
        b, s = self.packets()
        x0, n1 = np.asarray(self.base.interior()[0]), self.n_keep[0] // 2
        share = self.fractions(b, s)
        keep = share > 0.02  # packets that are almost completely outside of Omega: only the nodes of SectorSampler
        b, s, share = b[keep], s[keep], share[keep]
        inside = lambda x: (np.hypot(*x) < self.R) & ~((x[0] > 0) & (x[1] < 0))
        k = self.rng.permutation(np.arange(n1) % max(len(b), 1))
        x1, todo = np.zeros((2, n1)), np.arange(n1)
        while len(todo):  # points outside of Omega are drawn again from the same packet
            x1[:, todo] = (b[k[todo]] + s[k[todo]] * self.rng.standard_normal((len(todo), 2))).T
            todo = todo[~inside(x1[:, todo])]
        x = np.concatenate([x0, x1], axis=1)
        d = np.exp(-0.5 * (((x[0][:, None] - b[:, 0]) / s[:, 0]) ** 2 + ((x[1][:, None] - b[:, 1]) / s[:, 1]) ** 2)) @ (1 / (2 * np.pi * s[:, 0] * s[:, 1] * share)) / len(b)
        assert np.all(inside(x))
        return jnp.array(x), jnp.array(1 / (x0.shape[1] * self.base_density(x) + n1 * d))

    def boundary(self):
        b, s = self.packets()
        (x0, w0, t0), n1, R = (np.asarray(q) for q in self.base.boundary()), self.n_keep[1] // 2, self.R
        n0 = x0.shape[1]
        # position r along the walls {(r, 0)} and {(0, -r)}: components (centre m, width v), chosen in proportion to the values of the packet on the wall
        m, v = np.concatenate([b[:, 0], -b[:, 1]]), np.concatenate([s[:, 0], s[:, 1]])
        share = ndtr((R - m) / v) - ndtr(-m / v)
        near = (np.concatenate([np.exp(-0.5 * (b[:, 1] / s[:, 1]) ** 2), np.exp(-0.5 * (b[:, 0] / s[:, 0]) ** 2)]) + 1e-6) * (share > 0.02)
        if not near.sum() > 0:  # no packet reaches the walls: one wide component there
            near, m, v = np.ones(2 * len(b)), np.full(2 * len(b), R / 2), np.full(2 * len(b), R)
            share = ndtr((R - m) / v) - ndtr(-m / v)
        near, share = near / near.sum(), np.maximum(share, 0.02)
        k = np.searchsorted(np.cumsum(near), (np.arange(n1) + self.rng.random()) / n1 * (1 - 1e-12)).clip(0, len(near) - 1)
        r, todo = np.zeros(n1), np.arange(n1)
        while len(todo):
            r[todo] = m[k[todo]] + v[k[todo]] * self.rng.standard_normal(len(todo))
            todo = todo[(r[todo] <= 0) | (r[todo] >= R)]
        second = k >= len(b)
        x1 = np.where(second, [0 * r, -r], [r, 0 * r])
        t1 = np.where(second, np.array([[0.0], [-1.0]]), np.array([[1.0], [0.0]]))

        def density(r, second):  # of the packet part, on the walls
            e = near / (share * np.sqrt(2 * np.pi) * v) * np.exp(-0.5 * ((r[:, None] - m) / v) ** 2)
            return np.where(second, e[:, len(b):].sum(1), e[:, :len(b)].sum(1))
        wall = np.hypot(*x0) < R * (1 - 1e-12)
        d0 = np.where(wall, density(np.hypot(*x0), np.abs(x0[0]) < np.abs(x0[1])), 0.0)
        base1 = 0.5 / (R * (2 + np.radians(270))) + 0.5 / (4 * np.sqrt(R * r))
        return (jnp.array(np.concatenate([x0, x1], axis=1)), jnp.array(np.concatenate([1 / (1 / w0 + n1 * d0), 1 / (n0 * base1 + n1 * density(r, second))])),
                jnp.array(np.concatenate([t0, t1], axis=1)))


class Scheme(MidpointWave):
    # tells the sampler the packets at the beginning of the step
    def __init__(self, state, *args, **options):
        self.state = state
        super().__init__(*args, **options)

    def sample(self, tau=None):
        self.state["params"] = self.params
        return super().sample(tau)


def setup(net, params, c):
    state, n = {"params": params}, net.n_params
    sampler = PacketSampler(int(c["nodes"] * n), int(c["nodes"] * n / 2), c["seed"], state)
    return Scheme(state, net, params, WaveSpeed(), sampler, c["eps"], c["gauss_steps"], c["jacobians"], c["alpha"], 1.0, max_rejections=20, max_refresh=c["jacobians"])


def check():
    # integrals over Omega (with the arc) of polynomials and of a function concentrated on one packet, and lengths on Gamma; packets also across the arc
    rng = np.random.default_rng(5)
    q = np.zeros((40, 22))
    q[:, :2], q[:, 2:4] = rng.uniform(-1.25, 1.25, (40, 2)), -np.log(rng.uniform(0.005, 0.15, (40, 2)))
    sampler = PacketSampler(400000, 200000, 0, {"params": q})
    (x, w), (xb, wb, tb) = (tuple(np.asarray(a) for a in f()) for f in (sampler.interior, sampler.boundary))
    R, omega = sampler.R, np.radians(270)
    print("all nodes in Omega: %s, on Gamma: %s" % (bool(np.all((np.hypot(*x) < R) & ~((x[0] > 0) & (x[1] < 0)))), bool(np.all((np.abs(np.hypot(*xb) - R) < 1e-9) | (np.abs(xb).min(0) < 1e-12)))))
    for name, value, true in (("area", w.sum(), omega * R ** 2 / 2), ("|x|^2", w @ np.sum(x ** 2, 0), omega * R ** 4 / 4), ("x_1", w @ x[0], -R ** 3 / 3),
                              ("length", wb.sum(), R * (2 + omega)), ("|x|^2 on Gamma", wb @ np.sum(xb ** 2, 0), 2 * R ** 3 / 3 + omega * R ** 3)):
        print("  %-15s relative error %.1e" % (name, abs(value / true - 1)))
    q = np.zeros((40, 22))
    q[:, :2], q[:, 2:4] = np.array([-0.42, 0.42]) + rng.uniform(-0.1, 0.1, (40, 2)), -np.log(0.03)
    xb, wb, _ = (np.asarray(a) for a in PacketSampler(1000, 200000, 0, {"params": q}).boundary())
    print("  no packet at the walls: length %.1e, |x|^2 on Gamma %.1e" % (abs(wb.sum() / (R * (2 + omega)) - 1), abs(wb @ np.sum(xb ** 2, 0) / (2 * R ** 3 / 3 + omega * R ** 3) - 1)))
    # J^T J from the nodes against the closed form (packets that do not reach the arc), for packets that lie on both walls and at the corner
    rng = np.random.default_rng(3)
    K, tau = 12, 0.01
    q = np.zeros((K, 22))
    q[:, :2], q[:, 2:4], q[:, 4:] = rng.uniform(-0.25, 0.25, (K, 2)), -np.log(rng.uniform(0.01, 0.06, (K, 2))), rng.standard_normal((K, 18))
    net, p = Packets(K, "poly", axis=True), jnp.array(q.ravel())
    for alpha in (0, 1):
        exact = np.asarray(analytic.gram(p, tau, alpha))
        d = 1 / np.sqrt(np.diag(exact))
        for nodes in (4, 64, 512):
            s = setup(net, p, {**SOLVER, "alpha": alpha, "nodes": nodes})
            J = np.asarray(s._jacobian(p, *s.sample(tau), tau))
            print("alpha %d nodes %3d n: largest relative deviation of J^T J %.1e" % (alpha, nodes, np.abs(d[:, None] * (J.T @ J - exact) * d).max()), flush=True)


def simulate(config, results):
    c = {**OPTIONS, **FIT, **SOLVER, **config}
    net, params, fit = start(c)
    s = setup(net, params, c)
    frames, begin, T, part = [np.asarray(params)], time.time(), 1.2, c["N"] // 6
    while len(frames) <= 6 and np.all(np.isfinite(frames[-1])):
        frames.append(s.integrate(part, T / 6, 1, verbose=False)[-1])
        h, m = s.history[-part:], lambda k: np.mean([q.get(k, np.nan) for q in h])
        print("  step %d, %.0f s, defect %.2e, on other nodes %.2e, GN %.1f, rejected %.1f, smallest width %.1e" % (
            (len(frames) - 1) * part, time.time() - begin, m("defect"), m("check"), m("gn"), m("rejected"), np.exp(-frames[-1].reshape(net.K, -1)[:, 2:4].max())), flush=True)
    frames += [np.full_like(frames[0], np.nan)] * (7 - len(frames))
    domain, (exact, midpoint) = corner_reference({**CORNER, "across": c["across"]}, (3840, c["N"]))
    x = jnp.array(domain.x)
    size = lambda u: float(np.sqrt(np.sum(u ** 2, axis=1) @ domain.mass))
    u, n = [np.asarray(net.values(jnp.array(q), x)[0]) for q in frames[1:]], size(exact[0])
    out = {"config": config, "n_params": net.n_params, "fit_error": fit, "runtime": time.time() - begin, "error": [size(a - b) / n for a, b in zip(u, exact)],
           "network": [size(a - b) / n for a, b in zip(u, midpoint)], "steps": {k: [float(h.get(k, np.nan)) for h in s.history] for k in ("gn", "rejected", "defect", "check")},
           "params": [np.asarray(q).tolist() for q in frames]}
    with open(results, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(out) + "\n")
    pc = lambda v: " ".join("%.2f" % (100 * q) for q in v)
    print("RESULT", json.dumps(config), f"{net.n_params} parameters, {out['runtime']:.0f} s | without time step % {pc(out['network'])} | total {pc(out['error'])}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        sys.exit()
    memory_guard()
    for text in sys.argv[3:]:
        try:
            simulate(json.loads(text), sys.argv[2])
        except Exception as e:
            print("FAILED", text, repr(e), flush=True)
    print("finished", flush=True)
