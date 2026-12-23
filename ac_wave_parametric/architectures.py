import jax
from jax import numpy as jnp
import numpy as np

# Alternatives to the fully connected networks of network.py, with the same interface (_values, _rows, values, rows, n_params):
#   Gated    gated network: h_{i+1} = f_i U + (1 - f_i) V, f_i = sin(W_i h_i + b_i), with two encodings U, V of the input
#   Packets  sum of K localized packets  A_k(x) exp(-|L_k (x - x_k)|^2 / 2)  with moving centres x_k and shapes L_k;
#            kind "poly": A_k = polynomial of degree 2 (6 coefficients per output),
#            kind "wave": A_k = a_k cos(q_k (x - x_k)) + b_k sin(q_k (x - x_k));
#            axis: L_k diagonal (all integrals over Omega and Gamma of the corner of 270 degrees in closed form, see
#            analytic.py), otherwise lower triangular
# No parametrization knows the domain. m = 0 only (no bumps).


class Auto:
    d_out, m = 3, 0

    def _finish(self):
        self.values, self.rows = jax.jit(self._values), jax.jit(self._rows)

    def _point(self, params, y):
        # y (2,) -> (3,)
        raise NotImplementedError

    def _pair(self, params, y):
        return self._point(params, y), jax.jacfwd(lambda q: self._point(params, q))(y).T  # (3,), (2, 3)

    def _values(self, params, z):
        return jax.vmap(lambda y: self._pair(params, y), in_axes=1)(z[:2])

    def _rows(self, params, z, alpha, beta):
        def functional(q, y, a, b):
            u, g = self._pair(q, y)
            return a @ u + jnp.sum(b * g)
        return jax.vmap(jax.grad(functional), in_axes=(None, 1, 0, 0))(params, z[:2], alpha, beta)


class Gated(Auto):
    def __init__(self, width, depth=4):
        self.width, self.depth, self.name = width, depth, f"gated_w{width}"
        self.shapes = [(width, 2), (width,)] * 3 + [(width, width), (width,)] * (depth - 1) + [(3, width), (3,)]
        self.offsets = np.cumsum([0] + [int(np.prod(s)) for s in self.shapes])
        self.n_params = int(self.offsets[-1])
        self._finish()

    def init(self, seed=0, scale_x=4.0, **_):
        blocks = []
        for i, (k, s) in enumerate(zip(jax.random.split(jax.random.PRNGKey(seed), len(self.shapes)), self.shapes)):
            b = jax.random.normal(k, s, dtype=jnp.float64)
            blocks.append(b * scale_x if i in (0, 2, 4) else b / np.sqrt(self.width) if len(s) == 2 else b)
        blocks[-1] = 0 * blocks[-1]
        return np.concatenate([np.ravel(b) for b in blocks])

    def _point(self, params, y):
        p = [params[self.offsets[i]:self.offsets[i + 1]].reshape(s) for i, s in enumerate(self.shapes)]
        U, V, h = (jnp.sin(p[2 * i] @ y + p[2 * i + 1]) for i in range(3))
        for i in range(3, 2 + self.depth):
            f = jnp.sin(p[2 * i] @ h + p[2 * i + 1])
            h = f * U + (1 - f) * V
        return p[-2] @ h + p[-1]


class Packets(Auto):
    # parameters per packet: centre (2), log of the diagonal of L (2), [L_21], [q (2)], coefficients (3, 6) or (3, 2)
    def __init__(self, K, kind="poly", axis=False):
        self.K, self.kind, self.axis = K, kind, axis
        self.n_shape, self.n_wave, self.n_c = 2 if axis else 3, 2 if kind == "wave" else 0, 2 if kind == "wave" else 6
        self.per = 2 + self.n_shape + self.n_wave + 3 * self.n_c
        self.n_params, self.name = K * self.per, f"{kind}_{'axis' if axis else 'full'}_K{K}"
        self._finish()

    def init(self, seed=0, centers=None, width=0.1, **_):
        # centers: (K, 2); width of the packets, wave numbers N(0, (1 / width)^2)
        rng = np.random.default_rng(seed)
        q = np.zeros((self.K, self.per))
        q[:, :2] = centers
        q[:, 2:4] = -np.log(width) + 0.3 * rng.standard_normal((self.K, 2))
        if self.n_wave:
            q[:, 2 + self.n_shape:4 + self.n_shape] = rng.standard_normal((self.K, 2)) / width
        q[:, -3 * self.n_c:] = 1e-2 * rng.standard_normal((self.K, 3 * self.n_c))
        return q.ravel()

    def _point(self, params, y):
        q = params.reshape(self.K, self.per)
        d = y - q[:, :2]
        L = jnp.exp(q[:, 2:4])
        s, t = L[:, 0] * d[:, 0], L[:, 1] * d[:, 1]
        if not self.axis:
            t = t + q[:, 4] * d[:, 0]
        if self.kind == "poly":
            basis = jnp.stack([jnp.ones_like(s), s, t, s * s, s * t, t * t], axis=1)
        else:
            phase = jnp.sum(q[:, 2 + self.n_shape:4 + self.n_shape] * d, axis=1)
            basis = jnp.stack([jnp.cos(phase), jnp.sin(phase)], axis=1)
        C = q[:, -3 * self.n_c:].reshape(self.K, 3, self.n_c)
        return jnp.einsum("k,koc,kc->o", jnp.exp(-(s * s + t * t) / 2), C, basis)
