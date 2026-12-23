import numpy as np
from scipy.stats import qmc
from jax import numpy as jnp

# Quadrature on Omega x A and Gamma x A, A = [-1, 1]^m with the uniform probability measure. Points are generated on the
# unit cube (s, r, a) in [0, 1]^(2 + m) (or (s, a) in [0, 1]^(1 + m) per part of Gamma) and mapped by the strip
# coordinates; the weights contain the metric h.
#   "gauss": composite Gauss-Legendre in s and r (panels aligned with the breaks), Gauss-Legendre in a (small m)
#   "qmc":   Sobol points with a random shift (mod 1) per call, i.e. a fresh unbiased rule in every time step; the cost
#            does not depend on m
#   "mc":    independent uniform points (for comparison)
#   "leverage": "qmc" with a pool of `pool` times as many points, from which the integrator selects n_interior and
#            n_boundary points by the leverage scores of the tangent space (MidpointWave.sample)


def gauss_legendre_panels(breaks, n_nodes, panel):
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    xs, ws = [], []
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        edges = np.linspace(lo, hi, int(np.ceil((hi - lo) / panel - 1e-9)) + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            xs.append((a + b) / 2 + (b - a) / 2 * nodes)
            ws.append((b - a) / 2 * weights)
    return np.concatenate(xs), np.concatenate(ws)


def tensor(rules):
    grids = np.meshgrid(*[r[0] for r in rules], indexing="ij")
    weights = np.ones(1)
    for _, w in rules:
        weights = np.multiply.outer(weights, w)
    return np.stack([g.ravel() for g in grids]), weights.ravel()


def sobol(d, rng):
    # the argument for the generator is called `seed` before SciPy 1.15 (BlueBEAR: older), with the same points
    try:
        return qmc.Sobol(d, scramble=True, rng=rng)
    except TypeError:
        return qmc.Sobol(d, scramble=True, seed=rng)


class Sampler:
    # interior(key) -> z = (x, a) (2 + m, M), weights (M,)
    # boundary(key) -> z (2 + m, M_b), weights (M_b,), unit tangents (2, M_b)
    def __init__(self, domain, m, kind="qmc", n_interior=4096, n_boundary=1024, n_nodes=10, panel=0.5, n_a=5, seed=0,
                 pool=2):
        self.domain, self.m, self.kind = domain, m, kind
        self.options = dict(n_nodes=n_nodes, panel=panel, n_a=n_a, seed=seed, pool=pool)
        self.rng = np.random.default_rng(seed)
        if kind == "gauss":
            gs = gauss_legendre_panels(domain.breaks, n_nodes, panel)
            gr = gauss_legendre_panels([-domain.w, domain.w], n_nodes, panel)
            ga = np.polynomial.legendre.leggauss(n_a)
            rules_a = [(ga[0], ga[1] / 2)] * m
            self.fixed_interior = tensor([gs, gr] + rules_a)
            self.fixed_sides = tensor([gs] + rules_a)
            self.fixed_ends = tensor([gr] + rules_a)
        else:
            self.n_keep = (n_interior, n_boundary)
            if kind == "leverage":
                n_interior, n_boundary = pool * n_interior, pool * n_boundary
            L, B = domain.length, 2 * domain.w
            # points on Gamma proportional to the length of the sides r = +-w and of the ends s = 0, L
            n_side = int(round(n_boundary * L / (2 * L + 2 * B)))
            n_end = max(n_boundary // 2 - n_side, 8)
            self.u_interior = self._sobol(2 + m, n_interior)
            self.u_sides = [self._sobol(1 + m, n_side) for _ in range(2)]
            self.u_ends = [self._sobol(1 + m, n_end) for _ in range(2)]

    def resized(self, factor, seed=None):
        # the same kind of rule with another number of nodes
        kind = "qmc" if self.kind == "leverage" else self.kind
        options = self.options if seed is None else {**self.options, "seed": seed}
        return Sampler(self.domain, self.m, kind, *[int(np.ceil(factor * n)) for n in self.n_keep], **options)

    def _sobol(self, d, n):
        return sobol(d, self.rng).random(2 ** int(np.ceil(np.log2(n))))[:n].T

    def _shift(self, u):
        if self.kind == "mc":
            return self.rng.random(u.shape)
        return (u + self.rng.random((u.shape[0], 1))) % 1.0

    def interior(self):
        d = self.domain
        if self.kind == "gauss":
            (s, r, *a), w = self.fixed_interior
            a = np.array(a).reshape(self.m, len(s))
        else:
            u = self._shift(self.u_interior)
            s, r, a = d.length * u[0], d.w * (2 * u[1] - 1), 2 * u[2:] - 1
            w = np.full(len(s), d.area / len(s))
        x, h, _, _ = d.map(jnp.array(s), jnp.array(r))
        return jnp.concatenate([x, jnp.array(a)]), jnp.array(w) * h

    def boundary(self):
        d = self.domain
        zs, ws, ts = [], [], []
        for i, sign in enumerate((-1, 1)):
            for part in ("side", "end"):
                if self.kind == "gauss":
                    (g, *a), w = self.fixed_sides if part == "side" else self.fixed_ends
                    a = np.array(a).reshape(self.m, len(g))
                else:
                    u = self._shift((self.u_sides if part == "side" else self.u_ends)[i])
                    a = 2 * u[1:] - 1
                    length = d.length if part == "side" else 2 * d.w
                    g = length * u[0] if part == "side" else d.w * (2 * u[0] - 1)
                    w = np.full(len(g), length / len(g))
                if part == "side":
                    x, h, e_s, _ = d.map(jnp.array(g), jnp.full(len(g), sign * d.w))
                    w, t = jnp.array(w) * h, e_s
                else:
                    x, _, _, t = d.map(jnp.full(len(g), 0.0 if sign < 0 else d.length), jnp.array(g))
                    w = jnp.array(w)
                zs.append(jnp.concatenate([x, jnp.array(a)]))
                ws.append(w)
                ts.append(t)
        return jnp.concatenate(zs, axis=1), jnp.concatenate(ws), jnp.concatenate(ts, axis=1)
