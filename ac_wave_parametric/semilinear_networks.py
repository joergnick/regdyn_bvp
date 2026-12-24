import jax
from jax import numpy as jnp
import numpy as np

from architectures import Auto
from input_networks import frequencies

# Parametrizations for the semilinear equation with one interface (as network.py, m = 0). None of them vanishes on Gamma: only the
# boundary term of the integrator imposes p = 0. All parameters evolve in time.
#   out = W f(x) + b, f = features of the last hidden layer
# first      first layer, s = activation: "linear" s(w.x + b), "quadratic" s(w.x + x.Q x + b) (curved wave fronts),
#            "distance" half of the neurons s(k sqrt(|x - y|^2 + 0.05^2) + b) (circular waves around evolving points y),
#            "gabor" s(w.x + b) exp(-(v.x + c)^2 / 2), "grid" fixed Fourier features (i, j) / period,
#            "basis" s(W B(x) + b), B = `features` local functions (tanh(s (x_i - l)) - tanh(t (x_i - r))) / 2 of each coordinate, l, r, s, t
#            evolve (basis-inspired networks, arXiv 2412.00636); at t = 0 the nodes are uniform (centers "random") or finer towards x_i = 0
# potential  outputs (p, psi) and v = -grad psi: v stays free of curl, as for the exact solution (d_t curl v = 0, also with g(p))
# separate   two networks, one for p and one for v (or psi);  parallel: sum of several networks, each can move with its own wave (shifted POD)
# gated      h_{i+1} = f U + (1 - f) V with two encodings U, V of x;  residual: h_{i+1} = h_i + s(W h_i + b), i >= 1
# ahead      times: the hidden layers of the initial value are fitted such that they also represent the semilinear wave in free space at
#            these times (free_space.py), as they do for A u_0 and A^2 u_0; the outputs for them are dropped
# Learned coordinates: the network gets T(x) instead of x, T evolves with the solution
# warp       "lens" T(x) = x + sum_k a_k (x - c_k) / sqrt(|x - c_k|^2 + d_k^2): stretched by 1 + a_k / d_k at c_k, a shift of length a_k far
#            away; "net" T(x) = x + A tanh(B x + b) with K neurons (T = identity at t = 0)
# polar      further inputs log sqrt(|x - c|^2 + d^2) and (x - c) / sqrt(|x - c|^2 + d^2) of the first layer for `polar` centres c
#            (their weights are 0 at t = 0): r^mu is a smooth function of log r, for every mu. d evolves; floor: d^2 + floor^2 instead of d^2;
#            lengths: initial values of d for every centre (default 0.01, for random centres 0.1)
# Enriched output layer: further features in f, with coefficients 0 at t = 0
# enrich     "gauss" exp(-|s|^2 / 2) (1, s_1, s_2), s = (x - c_k) / d_k;  "power" (|x - c_k|^2 + 0.01^2)^(mu_k / 2) (1, cos, sin, cos 2, sin 2)(angle)
#            exp(-(|x - c_k| / 0.4)^4) with evolving exponents mu_k (without the condition sin(mu omega) = 0, so not zero on Gamma);
#            "levels" K grids of 5 x 5 Gaussians with the spacings 0.2, 0.05, 0.0125, ... around c, c and the spacings evolve
# derivatives  h, d_1 h / 10 and d_2 h / 10 enter f: then A u = (-div v, -grad p) is in the tangent space
# centers    where the c_k start: "corner" (all at the corner, with different d_k) or "random" (uniform in |x| < 1.2: no knowledge of Omega)
# groups > 1 is only used for the fit of the initial value: further outputs of the same form

ACT = {"sin": jnp.sin, "tanh": jnp.tanh, "gauss": lambda x: jnp.exp(-x ** 2 / 2)}


class Flexible(Auto):
    def __init__(self, width=24, depth=4, first="linear", activation="sin", first_activation=None, potential=False, separate=False, gated=False,
                 residual=False, features=12, period=3.0, scale_x=4.0, ahead=(), parallel=1, warp=None, polar=0, enrich=None, K=4,
                 derivatives=False, centers="corner", floor=0.0, lengths=None, groups=1):
        self.options = {k: v for k, v in locals().items() if k not in ("self", "groups", "__class__")}
        self.ahead, self.floor, self.lengths = tuple(ahead), floor, lengths
        self.width, self.depth, self.first, self.potential, self.separate = width, depth, first, potential, separate
        self.gated, self.residual, self.groups, self.scale_x = gated, residual, groups, scale_x
        self.warp, self.polar, self.enrich, self.K, self.derivatives, self.centers = warp, polar, enrich, K, derivatives, centers
        self.act, self.act1 = ACT[activation], ACT[first_activation or activation]
        self.B = jnp.array(frequencies(features, None, period=period)) if first == "grid" else None
        w, wide = width, 1 / np.sqrt(width)
        if first == "basis":
            layer = [((w, 2 * features), 1.0), ((w,), 1.0), ((4, 2, features), 0.0)]
        elif first == "grid":
            layer = [((w, 2 * features), 1 / np.sqrt(features)), ((w,), 1.0)]
        else:
            layer = [((w, 2), scale_x), ((w,), 1.0)]
            layer += {"linear": [], "quadratic": [((w, 3), 0.5)], "gabor": [((w, 2), 1.0), ((w,), 0.5)], "distance": [((w // 2, 2), 0.5)]}[first]
        self.n_first = len(layer)
        self.i_polar = self.n_first
        if polar:
            layer, self.n_first = layer + [((w, 3 * polar), 0.0)], self.n_first + 1
        blocks = layer * (3 if gated else 1) + [((w, w), wide), ((w,), 1.0)] * (depth - 1)
        self.copies = parallel * (2 if separate else 1)
        self.hidden, self.per_copy = blocks * self.copies, len(blocks)
        # parameters of T, of the polar coordinates and of the further features: kept fixed in the fit of the initial value
        self.special = {None: [], "lens": [(K, 2), (K,), (K,)], "net": [(K, 2), (K,), (2, K)]}[warp]
        self.special = self.special + ([(polar, 2), (polar,)] if polar else []) + {None: [], "gauss": [(K, 2), (K,)], "power": [(K, 2), (K,)], "levels": [(1, 2), (K,)]}[enrich]
        self.n_enrich = {None: 0, "gauss": 3 * K, "power": 5 * K, "levels": 25 * K}[enrich]
        self.n_net = w * parallel * (3 if derivatives else 1)
        self.n_out = 2 if potential else 3
        self.shapes = [s for s, _ in self.hidden] + self.special + [(groups, self.n_out, self.n_net + self.n_enrich), (groups, self.n_out)]
        self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        self.n_params, self.d_out = int(self.offsets[-1]), 3 * groups
        self._finish()

    def _start(self, n, rng, scales):
        # centres and logarithms of the lengths
        if self.centers == "corner":
            return np.zeros((n, 2)), np.log(np.array(scales)[np.arange(n) % len(scales)])
        r, a = 1.2 * np.sqrt(rng.random(n)), 2 * np.pi * rng.random(n)
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1), np.full(n, np.log(0.1))

    def init(self, seed=0):
        rng, extra = np.random.default_rng(seed), np.random.default_rng(seed + 500)
        out, K = [scale * rng.standard_normal(s) for s, scale in self.hidden], self.K
        if self.first == "basis":  # intervals between neighbouring nodes, tanh as steep as the intervals are long
            n = self.options["features"]
            t = np.linspace(-1, 1, n + 1)
            t = 1.25 * (t if self.centers == "random" else 0.3 * t + 0.7 * t * np.abs(t))
            h = np.diff(t)
            for j in range(self.n_first - 1 - bool(self.polar), len(out), self.per_copy):
                out[j] = np.stack([np.tile(q, (2, 1)) for q in (t[:-1], t[1:], np.log(2 / h), np.log(2 / h))])
        head = rng.standard_normal(self.shapes[-2]) / np.sqrt(self.width)
        head[:, :, self.n_net:] = 0
        if self.warp == "lens":
            c, d = self._start(K, extra, 0.2 * 4.0 ** -np.arange(K))
            out += [c, np.full(K, 0.1 if self.centers == "corner" else 0.05), d]
        if self.warp == "net":
            out += [3 * extra.standard_normal((K, 2)), extra.standard_normal(K), np.zeros((2, K))]
        if self.polar:
            c, d = self._start(self.polar, extra, self.lengths or [0.01])
            out += [c, np.log(self.lengths) if self.lengths else d]
        if self.enrich == "gauss":
            out += list(self._start(K, extra, 0.3 * 2.0 ** -np.arange(K)))
        if self.enrich == "power":
            out += [self._start(K, extra, [1.0])[0], np.linspace(-0.5, 1.0, K) + (1.0 if self.potential else 0.0)]
        if self.enrich == "levels":
            c, d = self._start(1, extra, [1.0])[0], np.log(0.2 * 4.0 ** -np.arange(K))
            out += [c, d]
        return np.concatenate([b.ravel() for b in out + [head, np.zeros(self.shapes[-1])]])

    def free_in_fit(self):
        mask = [np.full(s, float(i < len(self.hidden) or i >= len(self.shapes) - 2)) for i, s in enumerate(self.shapes)]
        mask[-2][:, :, self.n_net:] = 0
        for j in range(len(self.hidden)):  # weights of the polar coordinates
            if self.polar and j % self.per_copy in [self.i_polar + q * self.n_first for q in range(3 if self.gated else 1)]:
                mask[j][:] = 0
        return np.concatenate([m.ravel() for m in mask])

    def _encode(self, p, y, polar):
        if self.first == "grid":
            a = self.B @ y
            a = p[0] @ jnp.concatenate([jnp.sin(a), jnp.cos(a)]) + p[1]
        elif self.first == "basis":
            left, right, k, m = p[2]
            a = p[0] @ ((jnp.tanh(jnp.exp(k) * (y[:, None] - left)) - jnp.tanh(jnp.exp(m) * (y[:, None] - right))) / 2).ravel() + p[1]
        else:
            a = p[0] @ y + p[1]
        if self.first == "quadratic":
            a = a + p[2] @ jnp.array([y[0] ** 2, y[0] * y[1], y[1] ** 2])
        if self.first == "distance":
            n = self.width // 2
            a = a.at[:n].set(p[0][:n, 0] * jnp.sqrt(jnp.sum((y - p[2]) ** 2, axis=1) + 0.05 ** 2) + p[1][:n])
        if self.polar:
            a = a + p[self.i_polar] @ polar
        h = self.act1(a)
        return h * jnp.exp(-(p[2] @ y + p[3]) ** 2 / 2) if self.first == "gabor" else h

    def _net(self, p, y, polar):
        k, h = self.n_first, self._encode(p, y, polar)
        if self.gated:
            U, V, k = self._encode(p[k:], y, polar), self._encode(p[2 * k:], y, polar), 3 * k
        for i in range(self.depth - 1):
            f = self.act(p[k + 2 * i] @ h + p[k + 2 * i + 1])
            h = f * U + (1 - f) * V if self.gated else h + f if self.residual else f
        return h

    def _features(self, p, q, x):
        # features of the copies of the network: list of vectors; q = parameters of T and of the polar coordinates
        y, polar = x, None
        if self.warp == "lens":
            d = x - q[0]
            y = x + (q[1] / jnp.sqrt(jnp.sum(d ** 2, axis=1) + jnp.exp(2 * q[2]))) @ d
        if self.warp == "net":
            y = x + q[2] @ jnp.tanh(q[0] @ x + q[1])
        if self.polar:
            k = 3 if self.warp else 0
            d = x - q[k]
            r = jnp.sqrt(jnp.sum(d ** 2, axis=1) + jnp.exp(2 * q[k + 1]) + self.floor ** 2)
            polar = jnp.concatenate([jnp.log(r), d[:, 0] / r, d[:, 1] / r])
        return jnp.stack([self._net(p[j * self.per_copy:(j + 1) * self.per_copy], y, polar) for j in range(self.copies)])

    def _further(self, q, x):
        if self.enrich == "levels":
            i = jnp.arange(-2, 3)
            s = (x - q[0][0]) * jnp.exp(-q[1])[:, None]  # (K, 2)
            g = jnp.exp(-(s[:, :, None] - i) ** 2 / 2)  # (K, 2, 5)
            return (g[:, 0, :, None] * g[:, 1, None, :]).ravel()
        d = x - q[0]
        if self.enrich == "gauss":
            s = d * jnp.exp(-q[1])[:, None]
            e = jnp.exp(-jnp.sum(s ** 2, axis=1) / 2)
            return jnp.concatenate([e, e * s[:, 0], e * s[:, 1]])
        r2 = jnp.sum(d ** 2, axis=1)
        r = jnp.sqrt(r2 + 0.01 ** 2)
        c, s, e = d[:, 0] / r, d[:, 1] / r, r ** q[1] * jnp.exp(-(r2 / 0.16) ** 2)
        return jnp.concatenate([e, e * c, e * s, e * (c * c - s * s), 2 * e * c * s])

    def _point(self, params, x):  # (groups, 2 or 3)
        p = [params[self.offsets[i]:self.offsets[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]
        W, b, n = p[-2], p[-1], len(self.hidden)
        q = p[n:-2]
        f = lambda z: self._features(p, q, z)  # (copies, width)
        h = f(x)
        if self.derivatives:
            g = jax.jacfwd(f)(x) / 10
            h = jnp.concatenate([h, g[:, :, 0], g[:, :, 1]], axis=1)
        more = [self._further(q[-2:], x)] if self.enrich else []
        if not self.separate:
            return W @ jnp.concatenate([h.ravel()] + more) + b
        m = self.copies // 2
        return jnp.concatenate([W[:, :1] @ jnp.concatenate([h[:m].ravel()] + more), W[:, 1:] @ jnp.concatenate([h[m:].ravel()] + more)], axis=1) + b

    def _pair(self, params, y):
        f = lambda q: self._point(params, q)
        u, g = f(y), jax.jacfwd(f)(y)  # g (groups, n_out, 2)
        if self.potential:
            H = jax.jacfwd(jax.jacfwd(lambda q: f(q)[:, 1]))(y)  # (groups, 2, 2)
            u = jnp.stack([u[:, 0], -g[:, 1, 0], -g[:, 1, 1]], axis=1)
            g = jnp.concatenate([g[:, :1], -H], axis=1)
        return u.ravel(), g.reshape(-1, 2).T

    def fit(self, u0, speed, sampler, seed=0, psi0=None, **options):
        # as integrator.fit_krylov: the hidden layers also represent A u_0 and A^2 u_0, the outputs for them are dropped
        from integrator import fit_initial_condition, krylov_targets
        z, _ = sampler.interior()
        targets, d_out = krylov_targets(u0, speed, z, 2)
        assert d_out == 9
        if self.ahead:
            from free_space import evaluate, solve
            c, first = solve(psi0, u0, self.ahead), targets
            targets = lambda x: jnp.concatenate([first(x), evaluate(c, x, 40)], axis=1)
        wide = Flexible(**self.options, groups=3 + len(self.ahead))
        free = wide.free_in_fit()
        if not np.all(free):
            rows, free = wide._rows, jnp.array(free)
            wide._rows = lambda *args: rows(*args) * free
        params, error = fit_initial_condition(wide, wide.init(seed), targets, sampler, **options)
        p = [params[wide.offsets[i]:wide.offsets[i + 1]].reshape(s) for i, s in enumerate(wide.shapes)]
        return np.concatenate([np.ravel(b) for b in p[:-2]] + [np.ravel(p[-2][:1]), np.ravel(p[-1][:1])]), error
